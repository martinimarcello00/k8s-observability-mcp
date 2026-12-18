"""Evaluate a model on one app of the built dataset with the protocol below, and write down what it did.

    PYTHONPATH=. python -m anomaly.models.evaluate pca|orcrist-AA|... hotel [--data <build.DATASET>/built] [--out results]
        [--train base]

It reads the test: run it once, on frozen models. It does not train Orcrist: it loads the network and the thresholds
written by anomaly/models/train.py; the PCA is refitted in seconds with the parameters of its tuning.

The protocol is the same for every model: only fitting and scoring belong to the model. A model in MODELS provides
- features: the features it reads (names, a subset of inputs.B0 and, for a model with traces, inputs.TRACE);
- fit(X, val, services): X and val are lists of [T, S, F] arrays from inputs.prepare on those features, healthy loaded
  steps only, of the train and val sessions (val may stop the training; it also sets the threshold, below); services
  names the S axis;
- score(X) -> (r2, expected): for one run [T, S, F], each feature's share of the step's score (the score is their sum
  over F) and the value the model expects for it, in prepare units (NaN where it has none);
- params (its settings) and card(services) (what it learned, per service);
- optionally spread(X) -> (sd, kl): the deviation the model expects around `expected` [T, S, F] (the normal range is
  expected +- 2 sd) and a state score [T, S] (how unusual the step's latent state is), kept apart from the alarm score.

Protocol
- Roles from the labels: a clean session carries its split (train, val, test, test-unseen); of the train sessions, only
  those of the training set (TRAIN_GROUPS, base by default) are loaded; a run of the fault folders
  is noop (No fault) or a fault (fault-dev, fault-test). Folds: dev = the dev faults, used only to tune choices; test =
  the test faults, noop runs and clean test and test-unseen sessions, used only to report. Fit on train.
- Warm-up: the first WARMUP_S seconds after the load starts (the collector's settle) are left out of fitting, threshold
  and evaluation, in every run. In operation the detector starts WARMUP_S after a deploy. In fault runs the injection
  comes right at the end of the warm-up, so no fault inference is left out.
- Slow host (V6, anomaly/hostcheck.py): the steps the builder marks `suspect` are left out of fitting, threshold and
  evaluation like the warm-up. Only steps before an injection can be suspect, so no fault inference is left out.
- Score of a service at a step: the model's score, persistent over 2 steps (the smaller of t and t-1). Threshold per
  service: the largest score over the loaded steps of train + val after the warm-up, plus TIE. An idle service scores the
  same constant at every step, so its threshold is that constant: without TIE a rounding error alone is an alarm for ever.
- Spike: a single step whose own score (not persistent) is above SPIKE_K times its own threshold (the largest single-step
  score over the same steps, plus TIE) alarms at once, without waiting for the second step. Degree of a service at a
  step: the larger of score / threshold and single-step score / (SPIKE_K x single-step threshold); above 1 it is in
  alarm. As the control charts that pair a run rule for small shifts with a limit for large ones (Western Electric
  rules, NIST/SEMATECH e-Handbook of Statistical Methods 6.3.2; Lucas 1982, J. Quality Technology 14(2)): 2 steps keep
  the brief healthy blips out, a large jump is not held back (a memory stress, read as change per step, is one jump).
- Rules, the same for every model, because what they read never happens in healthy training data:
  restart, a service that restarts; absence, a sample group of a service (container or network) that exists in training
  is missing after fill_misses, so from its second missing step. Variants: model, model+restart, model+restart+absence.
- One inference per 30 s step: the system is in alarm when a service has a degree above 1 or meets a rule of the variant.
- Ground truth per inference. A fault run is faulty from its injection to its end: the collector observes 900 s, then
  exports and deletes the cluster without removing the fault. Healthy are the loaded steps after the warm-up of noop
  runs and of the clean test and test-unseen sessions. train and val are never scored as healthy: the threshold has
  seen them. The dev fold has no healthy inference of its own, so its precision and F1 are left empty.
- Detection per inference and fold: confusion matrix, precision, recall, F1 (the main score), F0.5 and F2; the share of
  healthy inferences in alarm per source; the recall per scenario.
- Per fault: found when an alarm of some service starts after the injection; minutes to that first alarm. Localization
  is read RANK_STEPS steps into the alarm (the alarm step and the next one, 30 s later): the services ranked, those
  meeting a rule at any of these steps first, then by their largest degree over them. A fault often shows on the right
  service only one step after the alarm, when a neighbour or the noise leads at the first. top@k: an accepted target of
  the scenario (any of them) is in the first k; a fault not found is a miss.

Written to OUT/<model>-B0/<app>/, overwritten at each run (git keeps the history):
- config.json: model and parameters, data, code commit, protocol, the role of every run;
- model.json: what the model learned per service, with its thresholds;
- summary.csv: one row per fold and variant, detection per inference and per fault, localization;
- scenarios.csv (per scenario) and faults.csv (per fault run, with the top 5 at the first alarm);
- alarms.csv: one row per alarm episode (a service in alarm for consecutive steps, last variant), with the features
  behind its peak, observed and expected, and whether it began during a fault. Its unix times and services are the keys
  of the MCP tools (get_metrics_range, get_traces, get_logs) and of anomaly/traces.py, to go from an alarm to the raw data.
- localization.jsonl: one line per step where the alarm of some service begins (last variant), when an operator or the
  MAS would be called (t), with the ranking read RANK_STEPS steps into it (t_ranked); the first one after an injection
  is where top@k is measured. The services ranked, each at the step of the window where its degree peaks: its degree
  (above), rules, and for those in alarm since when (the start of their alarm episode) and the features that make it anomalous (share, direction, observed, expected,
  normal range when the model has spread) and its state (state score / its healthy maximum: above 1, a state never seen
  in train + val). The payload of the future MCP tool (docs/mcp_anomaly_tool_plan.md).
"""
import argparse
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd

from anomaly import build, inputs
from anomaly.models import orcrist, pca


def make_orcrist(version, **hp):
    """Orcrist at one version, with parameters hp over its defaults; with SEEDS, the ensemble of those seeds. torch is imported here, when an Orcrist model is
    asked for: the PCA, its notebook and its tests run without it."""
    from anomaly.models.orcrist.model import Ensemble, Orcrist
    return (Ensemble if "SEEDS" in hp else Orcrist)(version, **hp)


MODELS = {"pca": pca.PCA, "pca-TM": pca.PCATraces, **{f"orcrist-{v}": partial(make_orcrist, v) for v in orcrist.VERSIONS}}
REPO = Path(__file__).resolve().parents[2]
WARMUP_S = 300  # the collector's settle_s: seconds under load before the injection
SOURCES = ("test", "test-unseen", "noop")  # where the healthy inferences come from
TOP = (1, 3, 5)
TIE = 1e-3  # a score alarms when it is above the healthy maximum by more than this share: below it is rounding
SPIKE_K = 5  # a single step this many times above its healthy maximum alarms at once (Spike above); None: 2 steps only
VARIANTS = ("model", "model+restart", "model+restart+absence")
RANK_STEPS = 2  # the ranking is read this many steps into an alarm, each service by its largest degree over them; 1: at the alarm step
# The clean train sessions in groups, by collection. A training set names groups: "base", "base+load240", or
# "base+load240[36,38]" for only those sessions of a group. A train session in no group stops the loading, so a new
# session never enters a training unasked. base: the train of the first test read, load up to 160 req/s; load240:
# experiment 2 (docs/plan.md F5b), load up to 240.
TRAIN_GROUPS = {"hotel": {"base": [*range(1, 7), *range(13, 22)], "load240": [*range(34, 40)]},
                "social": {"base": [*range(1, 7), *range(13, 20)], "load240": [*range(32, 38)]}}


def train_reps(app, train):
    """The session numbers of a training set (TRAIN_GROUPS)."""
    reps = set()
    for part in train.split("+"):
        group, _, only = part.partition("[")
        members = TRAIN_GROUPS[app][group]
        pick = {int(r) for r in only.rstrip("]").split(",")} if only else set(members)
        if not pick <= set(members):
            raise ValueError(f"{part}: sessions {sorted(pick - set(members))} are not in {group}")
        reps |= pick
    return reps


def absent(x, features, exists):
    """[T, S]: a sample group of the service that exists in training is missing after fill_misses."""
    return ~inputs.fill_misses(x, features, exists)[1].all(2)


def loaded(z, L):
    """The steps of a run (npz z, labels L) that count: loaded, past the warm-up, host not slow (V6; a build without the
    check: none)."""
    suspect = z["suspect"] if "suspect" in z else np.zeros(len(z["t"]), bool)
    return (z["rate"] >= 0) & (z["t"] > L["t_workload"] + WARMUP_S) & ~suspect


def load(app, data, store_delta=None, test=True, train="base"):
    """The runs of app under data/app, inputs prepared: X is inputs.B0 and, when anomaly/trace_channels.py was run on the
    build, inputs.TRACE after it. test False: only the runs a choice may see, the clean train and val sessions and the dev
    faults; the test is not even read. store_delta: the store lags (inputs.STORE_DELTA[app] by default). train: the
    training set (TRAIN_GROUPS), the only train sessions loaded."""
    store_delta = inputs.STORE_DELTA[app] if store_delta is None else store_delta
    keep, grouped = train_reps(app, train), {r for g in TRAIN_GROUPS[app].values() for r in g}
    raw = []
    for p in sorted(Path(data, app).glob("*/*.npz")):
        z, L = np.load(p), json.loads(p.with_suffix(".json").read_text())
        folder = p.parent.name
        role = L["split"] if folder == "clean" else "noop" if L["fault_type"] == "No fault" else f"fault-{folder}"
        if role == "train" and L["rep"] not in grouped:
            raise ValueError(f"{L['id']}: a train session in no group of TRAIN_GROUPS, add it to one")
        if role == "train" and L["rep"] not in keep or not test and role not in ("train", "val", "fault-dev"):
            continue
        tr = p.parent / "traces" / p.name
        raw.append((z["x"], z, L, folder, role, np.load(tr) if tr.exists() else None))
    missing = [r[2]["id"] for r in raw if r[5] is None]
    if 0 < len(missing) < len(raw):
        raise FileNotFoundError(f"{app}: {len(missing)} runs without trace channels ({missing[:3]}...): run anomaly.trace_channels")
    F = [str(f) for f in raw[0][1]["features"]]
    exists = np.any([~np.isnan(x).all(0) for x, _, _, _, role, _ in raw if role == "train"], 0)  # cells training has
    runs = []
    for x, z, L, folder, role, tr in raw:
        t = z["t"]
        S = [str(s) for s in z["services"]]
        on = loaded(z, L)
        ti = None if folder == "clean" else L["t_inject"]
        fault = t > ti if role.startswith("fault") else np.zeros(len(t), bool)
        names = [n for n in (L.get("accepted_targets") or [L.get("target")]) if n]
        lag = inputs.lags(S, store_delta=store_delta)
        X = inputs.prepare(x, F, exists=exists, lag=lag)
        if tr is not None:
            X = np.concatenate([X, inputs.prepare_traces(tr["x_trace"], [str(f) for f in tr["features_trace"]])], 2)
            lag = np.concatenate([lag, np.zeros((len(S), len(inputs.TRACE)), int)], 1)
        runs.append(SimpleNamespace(
            id=L["id"], role=role, fold="dev" if role == "fault-dev" else None if role in ("train", "val") else "test",
            t=t, on=on, services=S, t_inject=ti, fault=fault, source=role,
            healthy=np.zeros(len(t), bool) if role in ("train", "val") else on & ~fault,
            X=X, lag=lag, absent=absent(x, F, exists),
            targets=[i for i, s in enumerate(S) if any(s in (n, f"{n}-service") for n in names)],
            scenario="clean" if folder == "clean" else
            L["id"].split("/")[-1].split("__")[0].split("_hotel")[0].split("_social")[0]))
    return runs


def persist(e):
    """A score holds at t when it held at t-1 too: the smaller of the two, along axis 0 (0 at the first step)."""
    return np.minimum(e, np.concatenate([np.zeros_like(e[:1]), e[:-1]]))


def starts(a):
    """Where an alarm begins along axis 0: in alarm at t and not at t-1."""
    return a & ~np.concatenate([np.zeros_like(a[:1]), a[:-1]])


def episodes(a):
    """[(start, stop)] of the runs of True in a 1-D bool array, stop excluded."""
    d = np.diff(np.r_[0, a.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def rank(score, ruled):
    """Service indices, those meeting a rule first, then by score, largest first."""
    return np.lexsort((-score, -ruled.astype(int)))


def ranked_at(r, v, k):
    """The services ranked for an alarm of variant v that begins at step k: over the RANK_STEPS steps from k (fewer at
    the end of the run), those meeting a rule at any of them first, then by their largest degree."""
    w = slice(k, k + RANK_STEPS)
    return rank(r.norm[w].max(0), r.rule[v][w].any(0))


def counts(alarm, fault, healthy):
    """Confusion matrix of inferences (tp, fn, fp, tn): fault inferences in alarm or not, healthy ones in alarm or not."""
    return int((alarm & fault).sum()), int((~alarm & fault).sum()), int((alarm & healthy).sum()), int((~alarm & healthy).sum())


def precision_recall(tp, fn, fp, tn):
    """Precision is undefined (NaN) without healthy inferences: with none, every alarm would look right."""
    return (tp / max(tp + fp, 1) if fp + tn else np.nan), tp / max(tp + fn, 1)


def fbeta(p, r, beta):
    return (1 + beta**2) * p * r / (beta**2 * p + r) if p + r else 0.0


def explain(features, X, r2, expected, t, i, lag, top=3):
    """The features that make the score of service i at step t, largest first: [(feature, share, observed, expected)],
    values in inputs.unit (lag [S, F]: the cells read as a change, from inputs.lags)."""
    c = r2[t, i]
    order = [j for j in np.argsort(-c)[:top] if c[j] > 0]
    return [(features[j], float(c[j] / c.sum()), float(inputs.to_units(X[t, i, j], features[j], lag[i, j])),
             float(inputs.to_units(expected[t, i, j], features[j], lag[i, j]))) for j in order]


def tags(r, k, i):
    """The rules service i meets at step k (an index or a slice: at any of the steps)."""
    return "".join(f" {name}" for name, hit in (("restart", r.restart[k, i]), ("absent", r.absent[k, i])) if np.any(hit))


def fault_row(r):
    row = {"run": r.id, "fold": r.fold, "scenario": r.scenario, "targets": " ".join(r.services[i] for i in r.targets)}
    for v in VARIANTS:
        first = starts(r.alarm[v]).any(1) & r.fault
        found, k = bool(first.any()), int(first.argmax())
        order = ranked_at(r, v, k) if found else np.array([], int)
        row[f"{v} found"] = int(found)
        row[f"{v} minutes"] = round((r.t[k] - r.t_inject) / 60, 1) if found else np.nan
        row[f"{v} recall"] = round(float(r.alarm[v].any(1)[r.fault].mean()), 3)
        for n in TOP:
            row[f"{v} top@{n}"] = int(found and bool(set(order[:n].tolist()) & set(r.targets)))
        if v == VARIANTS[-1]:
            w = slice(k, k + RANK_STEPS)
            row["top 5 at the first alarm"] = "; ".join(f"{r.services[i]} {r.norm[w, i].max():.1f}{tags(r, w, i)}"
                                                       for i in order[:5])
    return row


def summary_row(runs, faults, fold, v):
    tp, fn, fp, tn = np.sum([counts(r.alarm[v].any(1), r.fault, r.healthy) for r in runs], 0)
    p, rc = precision_recall(tp, fn, fp, tn)
    row = {"fold": fold, "variant": v, "fault inferences": tp + fn, "healthy inferences": fp + tn, "TP": tp, "FN": fn,
           "FP": fp, "TN": tn, "precision": round(p, 3), "recall": round(rc, 3), "F1": round(fbeta(p, rc, 1), 3),
           "F0.5": round(fbeta(p, rc, .5), 3), "F2": round(fbeta(p, rc, 2), 3)}
    for s in SOURCES:
        h = [r for r in runs if r.source == s]
        n = sum(int(r.healthy.sum()) for r in h)
        row[f"healthy in alarm % {s}"] = round(100 * sum(int((r.alarm[v].any(1) & r.healthy).sum()) for r in h) / n, 1) if n else np.nan
    row["faults found %"] = round(100 * faults[f"{v} found"].mean(), 1)
    row["minutes to alarm, median"] = faults[f"{v} minutes"].median()
    for n in TOP:
        row[f"top@{n} %"] = round(100 * faults[f"{v} top@{n}"].mean(), 1)
    return row


def alarm_rows(r, features):
    rows, v = [], VARIANTS[-1]
    for i, s in enumerate(r.services):
        for a, b in episodes(r.alarm[v][:, i] & (r.on | r.fault)):
            p = a + int(np.argmax(r.norm[a:b, i]))
            rows.append({
                "run": r.id, "role": r.role, "scenario": r.scenario, "service": s, "is_target": int(i in r.targets),
                "during_fault": int(r.fault[a]), "start": int(r.t[a]),
                "start_utc": datetime.fromtimestamp(r.t[a], timezone.utc).isoformat(timespec="seconds"),
                "minutes_from_injection": round((r.t[a] - r.t_inject) / 60, 1) if r.t_inject else None,
                "minutes": (b - a) * 0.5, "peak": round(float(r.norm[p, i]), 2), "restart": int(r.restart[a:b, i].any()),
                "absent": int(r.absent[a:b, i].any()),
                "features at peak": "; ".join(f"{f} {sh:.0%} ({o:.4g} vs {e:.4g} {inputs.unit(f, r.lagP[i, features.index(f)])})"
                                              for f, sh, o, e in explain(features, r.P, r.r2, r.expected, p, i, r.lagP))})
    return rows


def healthy_max(runs, key):
    """[S]: per service, the largest value of r.<key> over the loaded steps of the runs, plus TIE; inf where it is never
    above 0 (a service that never scored cannot alarm). A run with no loaded step (all of it on a busy host) is passed."""
    m = np.max([getattr(r, key)[r.on].max(0) for r in runs if r.on.any()], 0)
    return np.where(m > 0, m * (1 + TIE), np.inf)


def g4(v):
    return float(f"{v:.4g}")


def why(r, k, i, features):
    """The features that make service i anomalous at step k, as explain, with the direction and, when the model has
    spread, the normal range (expected +- 2 sd), in inputs.UNITS."""
    out = []
    for f, share, o, e in explain(features, r.P, r.r2, r.expected, k, i, r.lagP):
        j = features.index(f)
        w = r.lagP[i, j]
        level = (lambda v: v) if w else (lambda v: max(v, 0.0))  # a level, unlike a change per step, is never negative
        row = {"feature": f, "share": round(share, 3), "direction": "up" if o > e else "down",
               "observed": g4(o), "expected": g4(level(e)), "unit": inputs.unit(f, w)}
        if r.sd is not None:
            lo, hi = (inputs.to_units(r.expected[k, i, j] + n * r.sd[k, i, j], f, w) for n in (-2, 2))
            row["normal"] = [g4(level(lo)), g4(level(hi))]
        out.append(row)
    return out


def ranking(r, a, features, top=5):
    """The first `top` services over the RANK_STEPS steps from step a (last variant), each at the step of the window where
    its degree peaks."""
    v, services, w = VARIANTS[-1], [], slice(a, a + RANK_STEPS)
    for n, i in enumerate(ranked_at(r, v, a)[:top], 1):
        p = a + int(r.norm[w, i].argmax())
        rules = tags(r, w, i).split()
        on = r.alarm[v][:, i]
        alarm = bool(on[w].any())
        row = {"service": r.services[i], "rank": n, "degree": round(float(r.norm[p, i]), 2), "in_alarm": alarm,
               "rules": rules}
        if alarm:  # since: the first step of the alarm episode the window falls in
            s = a + int(on[w].argmax())
            while s > 0 and on[s - 1]:
                s -= 1
            row["since"] = float(r.t[s])
        if r.state is not None:
            row["state"] = round(float(r.state[p, i]), 2)
        row["features"] = why(r, p, i, features) if alarm and "absent" not in rules else []
        services.append(row)
    return services


def localization_rows(r, features, top=5):
    """One row per step where the alarm of some service begins (last variant): the localization at that step."""
    v, rows = VARIANTS[-1], []
    new = starts(r.alarm[v]) & (r.on | r.fault)[:, None]
    for a in np.where(new.any(1))[0]:
        rows.append({"run": r.id, "role": r.role, "fold": r.fold, "scenario": r.scenario,
                     "targets": [r.services[i] for i in r.targets], "t": int(r.t[a]),
                     "t_utc": datetime.fromtimestamp(r.t[a], timezone.utc).isoformat(timespec="seconds"),
                     "t_ranked": int(r.t[min(a + RANK_STEPS, len(r.t)) - 1]),
                     "minutes_from_injection": round((r.t[a] - r.t_inject) / 60, 1) if r.t_inject else None,
                     "during_fault": bool(r.fault[a]), "new": [r.services[i] for i in np.where(new[a])[0]],
                     "services": ranking(r, a, features, top)})
    return rows


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "anomaly", ":!anomaly/notebooks"],
                           cwd=REPO, capture_output=True, text=True).stdout.strip()  # the code only, not results/
    return {"commit": head, "uncommitted_changes": bool(dirty)}


def columns(model, runs):
    """Where the features of the model are in X."""
    cols = [(inputs.B0 + inputs.TRACE).index(f) for f in model.features]
    if max(cols) >= runs[0].X.shape[2]:
        raise ValueError("the model reads trace features and the build has none: run anomaly.trace_channels")
    return cols


def fit(model, train, val):
    """Fit a model on the loaded steps of the train runs; val may stop its training."""
    cols = columns(model, train)
    return model.fit([r.X[r.on][:, :, cols] for r in train], [r.X[r.on][:, :, cols] for r in val], train[0].services)


def score_runs(model, runs):
    """Score each run with a fitted model: per-feature shares (r2) and expected values, the single-step and the
    persistent score, the restart rule and, when the model has spread, the deviation and the (raw) state score."""
    cols, R = columns(model, runs), inputs.B0.index("restarts")
    for r in runs:
        r.P, r.lagP = r.X[:, :, cols], r.lag[:, cols]
        r.r2, r.expected = model.score(r.P)
        r.score1 = r.r2.sum(2)
        r.score, r.restart = persist(r.score1), np.nan_to_num(r.X[:, :, R]) > 0
        r.sd, r.state = model.spread(r.P) if hasattr(model, "spread") else (None, None)


def set_alarms(runs, thr, thr1, k=SPIKE_K):
    """Degree (the larger of score / thr [S] and single-step score / (k x thr1 [S]); k None: score / thr only), the rules
    and the alarms of each variant."""
    for r in runs:
        r.norm = r.score / thr if k is None else np.maximum(r.score / thr, r.score1 / (k * thr1))
        r.rule = {"model": np.zeros_like(r.restart), "model+restart": r.restart, "model+restart+absence": r.restart | r.absent}
        r.alarm = {v: (r.norm > 1) | r.rule[v] for v in VARIANTS}


def tuned(name, app, out=REPO / "results"):
    """The parameters the tuning of the model chose (anomaly/models/cv.py tune). Training and evaluation read them from
    the default out, wherever they write: the tuning is one (b7c5e72)."""
    p = Path(out, "tuning", f"{name}-B0", app, "choice.json")
    if not p.exists():
        raise FileNotFoundError(f"{p}: tune the model first (python -m anomaly.models.cv tune {name} {app})")
    return json.loads(p.read_text())["hp"]


def compute(name, app, data, out=REPO / "results", train="base"):
    """Everything evaluate writes, kept in memory: the runs (with scores, rules and alarms), the model, the thresholds
    and the tables. The notebooks draw from it, so their figures follow the same protocol. It reads the test."""
    runs = load(app, data, train=train)
    by = lambda *roles: [r for r in runs if r.role in roles]
    if name.startswith("orcrist"):
        from anomaly.models.orcrist.model import load as load_net
        p = Path(out, f"{name}-B0", app, "model.pt")
        if not p.exists():
            raise FileNotFoundError(f"{p}: train the model first (python -m anomaly.models.train {name} {app})")
        trained_on = json.loads(p.with_name("train.json").read_text())["train"]
        assert trained_on == [r.id for r in by("train")], f"{p} was trained on other sessions than the training set {train}"
        model, services, thr = load_net(p)
        assert services == runs[0].services, f"{p} was trained on other services"
        assert thr is not None and thr.ndim == 2, f"{p} has no single-step thresholds: train it again"
        thr, thr1 = thr
        score_runs(model, runs)
    else:
        model = MODELS[name](**tuned(name, app))
        fit(model, by("train"), by("val"))
        score_runs(model, runs)
        thr, thr1 = healthy_max(by("train", "val"), "score"), healthy_max(by("train", "val"), "score1")
    set_alarms(runs, thr, thr1)

    faults = pd.DataFrame([fault_row(r) for r in by("fault-dev", "fault-test") if r.targets])
    summary = pd.DataFrame([summary_row([r for r in runs if r.fold == fold], faults[faults["fold"] == fold], fold, v)
                            for fold in ("test", "dev") for v in VARIANTS]).set_index(["fold", "variant"])
    g = faults.groupby(["fold", "scenario"])
    minutes = [f"{v} minutes" for v in VARIANTS]
    shares = [c for c in faults if c.startswith("model") and c not in minutes]
    scen = pd.concat([g.size().rename("runs"), (g[shares].mean() * 100).round().astype(int), g[minutes].median()], axis=1)
    alarms = pd.DataFrame([row for r in runs if r.fold for row in alarm_rows(r, model.features)])
    if runs[0].state is not None:
        for r in runs:
            r.state = persist(r.state)
        state_max = healthy_max(by("train", "val"), "state")
        for r in runs:
            r.state = r.state / state_max
    localization = [row for r in runs if r.fold for row in localization_rows(r, model.features)]
    card = model.card(runs[0].services)
    for i, s in enumerate(runs[0].services):
        if card[s]:
            card[s]["threshold"], card[s]["threshold 1 step"] = float(thr[i]), float(thr1[i])
    return SimpleNamespace(runs=runs, model=model, thr=thr, thr1=thr1, faults=faults, summary=summary, scenarios=scen,
                           alarms=alarms, localization=localization, card=card)


def evaluate(name, app, data, out, train="base"):
    res = compute(name, app, data, out, train)
    runs, model = res.runs, res.model
    by = lambda *roles: [r for r in runs if r.role in roles]
    d = Path(out, f"{name}-B0", app)
    d.mkdir(parents=True, exist_ok=True)
    config = {"app": app, "model": name, "params": model.params, "features": model.features, "data": str(data),
              "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code": git_state(),
              "protocol": {
                  "folds": "dev = dev faults, only to tune choices; test = test faults, noop runs, clean test and "
                           "test-unseen sessions, only to report",
                  "warm-up": f"the first {WARMUP_S} s after the load starts are left out of fitting, threshold and evaluation",
                  "inference": "one per 30 s step; the system is in alarm when any service is",
                  "score": "the model's score, persistent over 2 steps (min of t and t-1)",
                  "threshold": f"per service, max score over the loaded steps of train + val after the warm-up, plus {TIE:.1%}",
                  "spike": "none: 2 steps only" if SPIKE_K is None else
                           f"a single step above {SPIKE_K} x its own threshold (max single-step score over the same "
                           "steps, plus the same share) alarms at once; degree = the larger of score / threshold and "
                           f"single-step score / ({SPIKE_K} x its threshold)",
                  "rules": "restart: a service that restarts; absence: a sample group present in training is missing "
                           "after fill_misses; a service meeting a rule is in alarm and ranks first",
                  "ground truth": "fault runs are faulty from the injection to their end; healthy: loaded steps after "
                                  "the warm-up of noop runs and clean test and test-unseen sessions",
                  "found": "an alarm of some service starts after the injection",
                  "localization": f"services ranked over the first {RANK_STEPS} steps of the first alarm (a rule met "
                                  "at any of them first, then the largest degree over them); top@k hits when an "
                                  "accepted target is in the first k; a fault not found is a miss"},
              "training set": train,
              "runs": {role: [r.id for r in by(role)] for role in sorted({r.role for r in runs})}}
    (d / "config.json").write_text(json.dumps(config, indent=1))
    (d / "model.json").write_text(json.dumps(res.card, indent=1))
    res.summary.to_csv(d / "summary.csv")
    res.scenarios.to_csv(d / "scenarios.csv")
    res.faults.to_csv(d / "faults.csv", index=False)
    res.alarms.to_csv(d / "alarms.csv", index=False)
    (d / "localization.jsonl").write_text("".join(json.dumps(row) + "\n" for row in res.localization))
    return res.summary, res.scenarios, d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("app", choices=("hotel", "social"))
    ap.add_argument("--data", default=build.DATASET / "built")
    ap.add_argument("--out", default=REPO / "results")
    ap.add_argument("--train", default="base", help="training set: groups of TRAIN_GROUPS, e.g. base+load240[36,38]")
    a = ap.parse_args()
    summary, scen, d = evaluate(a.model, a.app, a.data, a.out, a.train)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(f"{a.app}, {a.model}\n{summary.T}\n\nper scenario (% runs; recall = % of fault inferences in alarm; minutes = median)\n{scen}")
    print(f"written to {d}")
