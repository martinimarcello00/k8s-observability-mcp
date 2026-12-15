"""ART (Sun et al., ASE 2024, doi 10.1145/3691620.3695495), the external method closest to Orcrist: trained on healthy data
only, it detects the fault and names the service.

    PYTHONPATH=. python -m anomaly.models.art train hotel|social [--train base] [--version fixed|released]
    PYTHONPATH=. python -m anomaly.models.art compare hotel|social --fold dev|test [--version fixed released]

--fold test reads the test: run it once, on frozen rules (docs/plan.md 4.3). Our models are not run: their alarms and
rankings come from what evaluate.py wrote.

The method. From the last STEPS steps of every service a network predicts the next one: attention, a GRU over time, two
graph convolutions over the calls. The squared error of a service is its deviation; the deviation of the system is the sum
of the T_VALUE largest, channel by channel. The system alarms when its total is too high; the services rank by the
cosine between their deviation and the system's, averaged over the steps of the window.

This is our own code, written after reading the authors' (github.com/bbyldebb/ART, no licence): parameters, training and
ranking are theirs, not tuned. Two versions, because their code does not do what the paper says:
- released: as it runs. Attention compares the moments of a training batch instead of the channels, and the second graph
  layer keeps its random initial weights;
- fixed: attention over the channels, every layer trained, the best epoch kept (theirs keeps the last one).
What is ours in both:
- inputs: the channels of AC-TM (restarts stays a rule), each cell scaled by its healthy mean and deviation, the cells
  and the scale of the PCA with a floor of 0.1 in log1p units; a missing value is the healthy mean;
- the score of a step comes from its own past only, as a detector on line has no other step to read;
- SEEDS networks, their squared errors averaged, as Orcrist.

Alarm, system level: the protocol of evaluate.py on the total deviation (2 steps in a row above the largest healthy value
of train + val, or 1 step above SPIKE_K times it; "model"), plus its two rules, a service restarts or is absent ("rules",
the main variant). "authors" is their threshold instead: one step above the exponential tail of the healthy scores.
Methods in the tables: art ranks as the authors do; art+rules puts first the services that meet a rule, as ours do.

Written under OUT/baselines/<app>/: art/<training>-<version>.pt and .json, the networks and how they trained;
art_<fold>.csv, the rankings, one row per training, version, window, method and fault, windows as in baselines.py plus the
first alarm of ART itself; art_<fold>_detection.csv, one row per training, method, variant and run, ours next to it.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from anomaly import build
from anomaly.models import baselines, evaluate as ev, pca

VERSIONS = ("fixed", "released")
STEPS = 5  # the past steps the network reads: the next one is predicted
HIDDEN, GRAPH, HEADS, DROPOUT = 32, 64, 2, 0.3  # the authors' parameters (their D1), as the four lines below
BATCH, LR, EPOCHS = 4, 1e-3, 1000
PATIENCE, MIN_GAIN = 5, 1e-3  # training stops after 5 epochs in a row that do not lower the loss by this much
T_VALUE = 3  # the services whose deviations make the system's
TAIL, LEVEL = 0.1, 0.95  # their threshold: the tail above the LEVEL quantile, read at probability TAIL
SEEDS = (0, 1, 2, 3, 4)
SD_FLOOR = 0.1
VARIANTS = ("model", "rules", "authors")
MAIN = "rules"


class Net(nn.Module):
    def __init__(self, A, channels, released=False):
        """A [S, S]: 1 where the column's service calls the row's, and on the diagonal."""
        super().__init__()
        self.released, S = released, len(A)
        self.register_buffer("A", torch.as_tensor(A, dtype=torch.float32))
        even = S + S % 2  # two heads need an even number of services: an empty one is added
        self.attention = nn.TransformerEncoderLayer(even, HEADS, 2 * even, batch_first=True)
        self.gru = nn.GRU(channels, HIDDEN, bias=False, batch_first=True)
        self.g1, self.g2, self.out = nn.Linear(HIDDEN, GRAPH), nn.Linear(GRAPH, HIDDEN), nn.Linear(HIDDEN, channels)
        for g in (self.g1, self.g2):
            nn.init.xavier_uniform_(g.weight)
            nn.init.zeros_(g.bias)
        if released:
            self.g2.requires_grad_(False)

    def attend(self, h, together):
        """h [B, STEPS, channels, services]. fixed: the channels of a step attend to each other. released: the steps of a
        channel do, those of every window of the batch when together, of their own window otherwise."""
        B, T, C, S = h.shape
        if not self.released:
            return self.attention(h.reshape(B * T, C, S)).view(B, T, C, S)
        if together:
            return self.attention(h.reshape(B * T, C, S).transpose(0, 1)).transpose(0, 1).reshape(B, T, C, S)
        return self.attention(h.transpose(1, 2).reshape(B * C, T, S)).view(B, C, T, S).transpose(1, 2)

    def forward(self, x, together=None):
        """x [B, STEPS, S, channels] -> the step after them [B, S, channels]."""
        B, T, S, C = x.shape
        h = F.leaky_relu(self.attend(F.pad(x.transpose(2, 3), (0, S % 2)), self.training if together is None else together))
        h = h[..., :S].permute(0, 3, 1, 2).reshape(B * S, T, C)
        h = F.leaky_relu(self.gru(h)[1][-1]).view(B, S, HIDDEN)
        for g in (self.g1, self.g2):
            h = F.dropout(F.leaky_relu(g(self.A @ h)), DROPOUT, self.training)
        return F.leaky_relu(self.out(h))


def train_net(Z, windows, A, released, seed, epochs=EPOCHS):
    """One network on the windows [N, STEPS + 1] (row numbers of Z [T, S, channels]). -> (its weights, how it trained)"""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    Z, windows = torch.as_tensor(Z, dtype=torch.float32), torch.as_tensor(windows)
    net = Net(A, Z.shape[2], released)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=LR)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=5)
    prev, bad, best, curve, start = math.inf, 0, None, [], time.time()
    for _ in range(epochs):
        losses = []
        for i in torch.randperm(len(windows)).split(BATCH):
            opt.zero_grad()
            loss = F.mse_loss(net(Z[windows[i, :-1]]), Z[windows[i, -1]])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        curve.append(float(np.mean(losses)))
        if not math.isfinite(curve[-1]):
            raise FloatingPointError(f"the loss is not finite, seed {seed}")
        if prev - curve[-1] < MIN_GAIN:
            bad += 1
            if bad == PATIENCE:
                break
        else:
            prev, bad, best = curve[-1], 0, copy.deepcopy(net.state_dict())
        plateau.step(curve[-1])
    return (net.state_dict() if released else best), {"SEED": seed, "epochs": len(curve), "best_epoch": int(np.argmin(curve)) + 1,
                                                      "loss": [round(c, 5) for c in curve], "seconds": round(time.time() - start)}


def graph(app, services):
    """The calls and the uses of the datagraph, each service with itself."""
    edges = build.datagraph_edges(ev.REPO / "service-graph" / {a.split()[0].lower(): g for a, g in build.DATAGRAPH.items()}[app])
    A = np.eye(len(services))
    for caller, _, callee in edges:
        A[services.index(callee), services.index(caller)] = 1
    return A


class ART:
    """The trained networks of one app, with the interface evaluate.score_runs asks of a model."""
    features = pca.PCATraces.features

    def __init__(self, f):
        self.f, self.mu, self.scale, self.cells = f, f["mu"].numpy(), f["scale"].numpy(), f["cells"].numpy()
        self.nets = []
        for state in f["nets"]:
            self.nets.append(Net(state["A"], len(self.features), f["version"] == "released"))
            self.nets[-1].load_state_dict(state)
            self.nets[-1].eval()

    def score(self, X):
        """One run [T, S, channels] -> (squared error of each cell, 0 in the first STEPS steps; expected value)."""
        Z = torch.as_tensor(scaled(X, self.mu, self.scale, self.cells), dtype=torch.float32)
        w = windows(np.ones(len(Z), bool))
        r2, expected = np.zeros(X.shape), np.full(X.shape, np.nan)
        with torch.no_grad():
            P = [torch.cat([net(Z[i[:, :-1]]) for i in torch.as_tensor(w).split(128)]).numpy() for net in self.nets]
        r2[STEPS:] = np.mean([(p - Z[STEPS:].numpy()) ** 2 for p in P], 0)
        expected[STEPS:] = np.mean(P, 0) * self.scale + self.mu
        return r2, expected


def scaled(X, mu, scale, cells):
    Z = (X - mu) / scale
    return np.where(cells & np.isfinite(Z), Z, 0)


def windows(on):
    """[N, STEPS + 1]: the rows of every STEPS + 1 consecutive steps, all of them in on."""
    w = np.arange(len(on))[:, None] + np.arange(STEPS + 1)
    w = w[w[:, -1] < len(on)]
    return w[on[w].all(1)]


def path(app, training, version, out):
    return Path(out, "baselines", app, "art", f"{training}-{version}.pt")


def train(app, data, out, training="base", version="fixed", epochs=EPOCHS):
    """Train the networks on the train sessions and save them: only healthy sessions are used, and no choice is made."""
    runs = ev.load(app, data, test=False, train=training)
    tr, A = [r for r in runs if r.role == "train"], graph(app, runs[0].services)
    cols = ev.columns(ART, tr)
    p = pca.PCATraces(SD_FLOOR=SD_FLOOR).fit([r.X[r.on][:, :, cols] for r in tr])  # only its scale and its cells are read
    cells = np.array([np.zeros(len(cols), bool) if m is None else m.cols for m in p.services])
    start = np.cumsum([0] + [len(r.t) for r in tr])
    Z = np.concatenate([scaled(r.X[:, :, cols], p.mu, p.scale, cells) for r in tr])
    w = np.concatenate([windows(r.on) + k for r, k in zip(tr, start)])
    with ProcessPoolExecutor(len(SEEDS), mp_context=get_context("spawn")) as pool:
        nets = [pool.submit(train_net, Z, w, A, version == "released", s, epochs) for s in SEEDS]
        states, how = zip(*(n.result() for n in nets))
    d = path(app, training, version, out)
    d.parent.mkdir(parents=True, exist_ok=True)
    t = lambda a: torch.as_tensor(np.asarray(a))
    torch.save({"version": version, "services": runs[0].services, "nets": list(states), "mu": t(p.mu), "scale": t(p.scale),
                "cells": t(cells)}, d)
    d.with_suffix(".json").write_text(json.dumps({
        "app": app, "training set": training, "version": version, "features": ART.features, "data": str(data),
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code": ev.git_state(),
        "train": [r.id for r in tr], "windows": len(w), "cells": int(cells.sum()), "networks": how}, indent=1))
    return how, len(w), d


def system(r2):
    """[T, S, channels] -> [T, channels]: the deviations of the T_VALUE services that deviate most, summed."""
    top = np.argsort(-r2.sum(2), 1, kind="stable")[:, :T_VALUE]
    return np.take_along_axis(r2, top[:, :, None], 1).sum(1)


def similarity(r2):
    """[S]: the cosine of each service's deviation with the mean deviation of the system over the window r2 [W, S,
    channels], averaged over its steps."""
    s = system(r2).mean(0)
    norm = np.linalg.norm(r2, axis=2) * np.linalg.norm(s)
    return (r2 @ s / np.where(norm > 0, norm, 1)).mean(0)


def tail_threshold(v):
    """The authors' threshold (SPOT, Siffer et al., KDD 2017, with q TAIL and level LEVEL) on the healthy scores v. Their
    code fits a generalized Pareto tail, and a slip in its likelihood makes the exponential win whenever the mean excess
    is above 1/e: here always. As TAIL is above 1 - LEVEL, it lies below the LEVEL quantile."""
    t = np.sort(v)[int(LEVEL * len(v))]
    peaks = v[v > t] - t
    return float(t - peaks.mean() * math.log(len(v) * TAIL / len(peaks)))


def set_alarms(runs, healthy):
    """The total deviation of the system (r.total) and its alarms r.alarm[variant] [T], on runs scored by evaluate."""
    for r in runs:
        r.sys1 = system(r.r2).sum(1, keepdims=True)
        r.sys = ev.persist(r.sys1)
    thr, thr1 = ev.healthy_max(healthy, "sys"), ev.healthy_max(healthy, "sys1")
    cut = tail_threshold(np.concatenate([r.sys1[r.on, 0] for r in healthy]))
    for r in runs:
        model = np.maximum(r.sys / thr, r.sys1 / (ev.SPIKE_K * thr1))[:, 0] > 1
        r.alarm = {"model": model, "rules": model | (r.restart | r.absent).any(1), "authors": r.sys1[:, 0] > cut}
    return {"threshold": float(thr[0]), "threshold 1 step": float(thr1[0]), "authors' threshold": cut}


def first_alarm(r, alarm):
    """The first fault step in alarm, or None: a system already in alarm at the injection has found the fault."""
    hit = np.flatnonzero(alarm & r.fault)
    return int(hit[0]) if len(hit) else None


def detection_row(r, alarm, first):
    """What an alarm [T] does on one run; first, the step where it finds the fault, or None."""
    tp, fn, fp, tn = ev.counts(alarm, r.fault, r.healthy)
    return {"run": r.id, "source": r.source, "scenario": r.scenario, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "found": int(first is not None) if r.fault.any() else None,
            "minutes": None if first is None else round((r.t[first] - r.t_inject) / 60, 1)}


def ours_alarm(alarms, r):
    """[T]: the steps of run r with a service of ours in alarm, from the episodes of alarms.csv."""
    out = np.zeros(len(r.t), bool)
    for a in alarms[alarms.run == r.id].itertuples():
        out |= (r.t >= a.start) & (r.t < a.start + 60 * a.minutes)
    return out


def compare(app, data, fold, versions=VERSIONS, out=ev.REPO / "results", results=ev.REPO / "results"):
    """-> (rankings, detection, thresholds): one row per training, version, window, method and fault; one per training,
    method, variant and run. ART is read from out, our models from results."""
    ranks, found, thresholds = [], [], []
    for training, folder in baselines.TRAININGS.items():
        runs = ev.load(app, data, test=fold == "test", train=training)
        judged, healthy = [r for r in runs if r.fold == fold], [r for r in runs if r.role in ("train", "val")]
        ours = {m: baselines.ours(Path(results, folder, f"{m}-B0", app)) for m in baselines.OURS}
        for m in baselines.OURS:
            alarms = pd.read_csv(Path(results, folder, f"{m}-B0", app, "alarms.csv"))
            for r in judged:
                t = ours[m][1].get(r.id, (None,))[0]
                found.append({"training": training, "method": m, "variant": MAIN, **detection_row(
                    r, ours_alarm(alarms, r), None if t is None else int(np.searchsorted(r.t, t)))})
        for version in versions:
            f = torch.load(path(app, training, version, out), map_location="cpu", weights_only=True)
            assert f["services"] == runs[0].services, f"{app}: ART was trained on other services"
            ev.score_runs(ART(f), runs)
            thresholds.append({"training": training, "version": version, **set_alarms(runs, healthy)})
            for r in judged:
                found += [{"training": training, "method": f"art {version}", "variant": v,
                           **detection_row(r, r.alarm[v], first_alarm(r, r.alarm[v]))} for v in VARIANTS]
                if not r.fault.any() or not r.targets:
                    continue
                targets, own = {r.services[i] for i in r.targets}, first_alarm(r, r.alarm[MAIN])
                at = {"injection": r.fault, **{f"alarm of {m}": ours[m][1][r.id][0] for m in baselines.OURS if r.id in ours[m][1]}}
                if own is not None:
                    at["alarm of art"] = r.t[own]
                for window, w in at.items():
                    if window != "injection":
                        k = int(np.searchsorted(r.t, w))
                        w = slice(k, k + ev.RANK_STEPS)
                    s = similarity(r.r2[w])
                    for method, ruled in (("art", np.zeros(len(s), bool)), ("art+rules", (r.restart | r.absent)[w].any(0))):
                        names = [r.services[i] for i in ev.rank(s, ruled)]
                        ranks.append({"training": training, "version": version, "window": window, "method": method, "run": r.id,
                                      "scenario": r.scenario, "targets": " ".join(sorted(targets)), "top 5": " ".join(names[:5]),
                                      **{f"top@{n}": int(bool(targets & set(names[:n]))) for n in ev.TOP}})
    return pd.DataFrame(ranks), pd.DataFrame(found), pd.DataFrame(thresholds)


def detection_summary(df):
    """Per training, method and variant: the confusion matrix per inference, as in evaluate.py, and the faults found."""
    rows = []
    for key, g in df.groupby(["training", "method", "variant"], sort=False):
        c = [int(g[k].sum()) for k in ("TP", "FN", "FP", "TN")]
        p, rc = ev.precision_recall(*c)
        row = dict(zip(("training", "method", "variant"), key)) | {"precision": round(p, 3), "recall": round(rc, 3), "F1": round(ev.fbeta(p, rc, 1), 3)}
        for s in ev.SOURCES:
            h = g[g.source == s]
            row[f"healthy in alarm % {s}"] = round(100 * h.FP.sum() / (h.FP + h.TN).sum(), 1) if len(h) else np.nan
        rows.append(row | {"faults found %": round(100 * g.found.mean(), 1), "minutes to alarm, median": g.minutes.median()})
    return pd.DataFrame(rows)


def ranking_summary(df):
    g = df.groupby(["training", "version", "window", "method"], sort=False)
    return g[[f"top@{n}" for n in ev.TOP]].mean().mul(100).round(1).add_suffix(" %").assign(faults=g.size()).reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("train", "compare"))
    ap.add_argument("app", choices=("hotel", "social"))
    ap.add_argument("--fold", choices=("dev", "test"), default="dev")
    ap.add_argument("--version", choices=VERSIONS, nargs="+", default=["fixed"])
    ap.add_argument("--train", choices=baselines.TRAININGS, default="base", help="training set, for train only: compare reads both")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="fewer only to try the code")
    ap.add_argument("--data", default=build.DATASET / "built")
    ap.add_argument("--out", default=ev.REPO / "results")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # these networks are as fast on a CPU core, and Adam would open the GPU in every process
    if a.what == "train":
        for version in a.version:
            how, n, d = train(a.app, a.data, a.out, a.train, version, a.epochs)
            print(f"ART {version}, {a.app}, {a.train}: {n} windows, epochs {[h['epochs'] for h in how]}, last loss "
                  f"{[h['loss'][-1] for h in how]}, {max(h['seconds'] for h in how)} s, written to {d}")
    else:
        pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
        d = Path(a.out, "baselines", a.app)
        ranks, found, thresholds = compare(a.app, a.data, a.fold, a.version, a.out)
        tables = {"": ranks, "_summary": ranking_summary(ranks), "_detection": found, "_detection_summary": detection_summary(found),
                  "_thresholds": thresholds}
        for name, df in tables.items():
            df.to_csv(d / f"art_{a.fold}{name}.csv", index=False)
            if len(df) < 100:
                print(f"{a.app}, {a.fold}{name}\n{df.to_string(index=False)}\n")
        print(f"written to {d}/art_{a.fold}*.csv")
