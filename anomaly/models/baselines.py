"""Two external baselines on the localization of the faults, next to our models at the same instant.

    PYTHONPATH=. python -m anomaly.models.baselines hotel|social [--fold dev|test]

They only rank services, so they are compared on top@k and not on F1. --fold test reads the test: run it once, on frozen
rules. Our models are not run: their rankings come from what evaluate.py wrote (alarms.csv, localization.jsonl).

- simplerca: the general rule of Fang et al., FSE 2026 (arXiv 2510.04711, 3.1.2): every service collects alerts, the one
  with most is the root cause. An alert is a step of the window where a channel exceeds its healthy mean + 3 sd, a P95
  latency exceeds 3 times its healthy mean, or the log lines with error, fail or exception exceed their healthy mean
  + 3 sd. The authors' scripts use other rules, with constants set by hand for each dataset; these are the paper's. The
  paper gives neither the threshold of the logs nor how to break ties: ours are the 3 sd and the largest z-score.
- baro: the scorer of BARO (Pham et al., FSE 2024; RCAEval/e2e/baro.py without a dataset name, so no column is dropped):
  each channel scaled by its healthy median and interquartile range (1 when the range is 0), the score is the largest
  value in the window, a service takes its best channel. Missing samples as in RCAEval: the last value, then 0.

Both see increases only: a service that disappears raises nothing. Both read the channels of AC-TM (inputs.B0 + TRACE)
as levels in inputs.UNITS (BARO depends on the units where a range is 0); simplerca also reads the logs, which Orcrist
does not. Healthy: the loaded steps after the warm-up of the sessions our model was trained on. The minutes before an
injection, which the authors of BARO use, are the warm-up here.

Windows, the same for every method in a comparison:
- injection: all the steps after the injection;
- alarm of M: the first RANK_STEPS steps of the first alarm of our model M, on the faults M finds.
Over the first one, a service of ours ranks by the peak of its alarms, those meeting a rule first; a service never in
alarm has no rank, so our top@3 and top@5 can only be underestimated.

Written to OUT/baselines/<app>/: <fold>.csv, one row per training, window, method and fault, with the top 5, and
<fold>_summary.csv.
"""
import argparse
import json
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd

from anomaly import build, inputs
from anomaly.models import evaluate as ev

CHANNELS = inputs.B0 + inputs.TRACE
P95 = np.array([c.endswith("p95_ms") for c in CHANNELS] + [False])  # the last column is the log errors
ERRORS = re.compile("error|fail|exception", re.IGNORECASE)
OURS = ("orcrist-AC-TM", "orcrist-AC-TM-PoE", "pca-TM")
TRAININGS = {"base": "", "base+load240": "load240/k6-ABC"}  # training set -> where its results are, under results/


def raw(data, app, r):
    """[T, S, len(CHANNELS)] of a run: the levels in UNITS, NaN where there is no sample."""
    p = Path(data, app, f"{r.id}.npz")
    z, tr = np.load(p), np.load(p.parent / "traces" / p.name)
    F, FT = [str(f) for f in z["features"]], [str(f) for f in tr["features_trace"]]
    x = np.concatenate([z["x"][:, :, [F.index(f) for f in inputs.B0]],
                        tr["x_trace"][:, :, [FT.index(f) for f in inputs.TRACE]]], 2)
    return x.astype(float) * [inputs.UNITS[f][0] for f in CHANNELS]


def log_errors(data, app, r):
    """[T, S]: the log lines of each service with an error word, in each step (t - step, t]."""
    log = pd.read_csv(Path(data, app, f"{r.id}.logs.csv.gz"), usecols=["t", "service", "message"], dtype={"message": str},
                      keep_default_na=False)
    log = log[log.message.str.contains(ERRORS) & log.service.isin(r.services)]
    k = np.searchsorted(r.t, log.t)
    ok = (k < len(r.t)) & (r.t[np.minimum(k, len(r.t) - 1)] - log.t < r.t[1] - r.t[0])
    out = np.zeros((len(r.t), len(r.services)))
    np.add.at(out, (k[ok], [r.services.index(s) for s in log.service[ok]]), 1)
    return out


def carry(x):
    """Missing samples as RCAEval gives them to BARO: the last value seen, 0 before the first."""
    x = x.copy()
    for k in range(1, len(x)):
        x[k] = np.where(np.isnan(x[k]), x[k - 1], x[k])
    return np.nan_to_num(x)


def simplerca(x, H):
    """Service indices, most alerts first. x [W, S, C + 1] the window and H [N, S, C + 1] the healthy steps, the log
    errors as last column."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns: channels a service does not have
        mu, sd = np.nanmean(H, 0), np.nanstd(H, 0)
        alerts = (x > np.where(P95, 3 * mu, mu + 3 * sd) * (1 + ev.TIE)).sum((0, 2))
        z = np.nan_to_num((x - mu) / np.where(sd > 0, sd, 1), nan=-np.inf).max((0, 2))
    return np.lexsort((-z, -alerts))


def baro(x, H):
    """Service indices, largest robust score first. x [W, S, C] and H [N, S, C], both through carry."""
    q1, med, q3 = np.percentile(H, [25, 50, 75], axis=0)
    iqr = q3 - q1
    return np.argsort(-((x - med) / np.where(iqr > 10 * np.finfo(float).eps, iqr, 1)).max((0, 2)), kind="stable")


def ours(d):
    """What a model wrote in d, per fault run: the services in alarm ranked over the whole fault {run: [service]}, and
    the first alarm after the injection {run: (its time, [top 5 services])}."""
    a = pd.read_csv(d / "alarms.csv")
    a = a[a.during_fault == 1].assign(rule=lambda a: a.restart | a.absent)
    a = a.groupby(["run", "service"])[["rule", "peak"]].max().sort_values(["rule", "peak"], ascending=False, kind="stable")
    whole = {run: g.index.get_level_values("service").tolist() for run, g in a.groupby("run", sort=False)}
    first = {}
    for line in (d / "localization.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["during_fault"]:
            first.setdefault(row["run"], (row["t"], [s["service"] for s in row["services"]]))
    return whole, first


def compare(app, data, fold, results=ev.REPO / "results"):
    """One row per training, window, method and fault."""
    rows = []
    for train, folder in TRAININGS.items():
        runs = ev.load(app, data, test=fold == "test", train=train)
        healthy = [r for r in runs if r.role == "train"]
        H = np.concatenate([np.dstack([raw(data, app, r), log_errors(data, app, r)])[r.on] for r in healthy])
        Hb = np.concatenate([carry(raw(data, app, r))[r.on] for r in healthy])
        model = {m: ours(Path(results, folder, f"{m}-B0", app)) for m in OURS}
        for r in runs:
            if r.role != f"fault-{fold}" or not r.targets:
                continue
            x, errors = raw(data, app, r), log_errors(data, app, r)
            xs, xb, targets = np.dstack([x, errors]), carry(x), {r.services[i] for i in r.targets}

            def add(window, ranked):
                for method, names in ranked.items():
                    rows.append({"training": train, "window": window, "method": method, "run": r.id, "scenario": r.scenario,
                                 "targets": " ".join(sorted(targets)), "top 5": " ".join(names[:5]),
                                 **{f"top@{n}": int(bool(targets & set(names[:n]))) for n in ev.TOP}})

            def external(w):
                return {"simplerca": [r.services[i] for i in simplerca(xs[w], H)],
                        "baro": [r.services[i] for i in baro(xb[w], Hb)]}

            add("injection", {**external(r.fault), **{m: model[m][0].get(r.id, []) for m in OURS}})
            for m in OURS:
                if r.id in model[m][1]:
                    t, names = model[m][1][r.id]
                    k = int(np.searchsorted(r.t, t))
                    add(f"alarm of {m}", {**external(slice(k, k + ev.RANK_STEPS)), m: names})
    return pd.DataFrame(rows)


def summarize(df):
    g = df.groupby(["training", "window", "method"], sort=False)
    return g[[f"top@{n}" for n in ev.TOP]].mean().mul(100).round(1).add_suffix(" %").assign(faults=g.size())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("app", choices=("hotel", "social"))
    ap.add_argument("--fold", choices=("dev", "test"), default="dev")
    ap.add_argument("--data", default=build.DATASET / "built")
    ap.add_argument("--out", default=ev.REPO / "results")
    a = ap.parse_args()
    df = compare(a.app, a.data, a.fold)
    d = Path(a.out, "baselines", a.app)
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{a.fold}.csv", index=False)
    s = summarize(df)
    s.to_csv(d / f"{a.fold}_summary.csv")
    print(f"{a.app}, {a.fold}\n{s.to_string()}\nwritten to {d}")
