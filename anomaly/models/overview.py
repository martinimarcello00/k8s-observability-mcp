"""All results in one place: results/README.md, tables to read, and results/overview.csv, one row per test read of a
model on an app.

    PYTHONPATH=. python -m anomaly.models.overview

Test reads: the first one (results/<model>-B0/<app>/) and experiment 2, one per training set
(results/load240/<set>/<model>-B0/<app>/, written by load240.py); test fold, variant model + restart + absence. The
healthy steps in alarm on the sessions loaded at 30-240 req/s (split test-unseen) are also split in three stretches:
at 160 req/s or less before the first step above 160, at 160 or less after it, above 160. F1 cut: F1 counting, in those
sessions, only the steps before the first one above 160 (the envelope cut of the first read, declared afterwards).
Cross-validation: what the tuning chose (results/tuning/<model>-B0/<app>/choice.json). It only reads: run it again after
every evaluation.
"""
from functools import cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from anomaly.models import evaluate as ev

RES = ev.REPO / "results"
STRETCHES = ("before 240", "after 240", "at 240")
ORDER = {m: i for i, m in enumerate(ev.MODELS)}


@cache
def steps(data, app, run):
    """Time, rate and the steps that count of a run, as evaluate.load sees them."""
    z = np.load(Path(data, app, run + ".npz"))
    return z["t"], z["rate"], ev.loaded(z, json.loads(Path(data, app, run + ".json").read_text()))


def stretches(d, cfg):
    """Healthy steps of the 30-240 sessions per stretch: [in alarm, steps]."""
    app, alarms, c = cfg["app"], pd.read_csv(d / "alarms.csv"), {s: [0, 0] for s in STRETCHES}
    for run in cfg["runs"].get("test-unseen", []):
        t, rate, on = steps(cfg["data"], app, run)
        al = np.zeros(len(t), bool)
        for e in alarms[alarms.run == run].itertuples():
            k = np.searchsorted(t, e.start)
            al[k:k + round(e.minutes * 2)] = True
        i, first = np.arange(len(t)), np.argmax(rate > 160) if (rate > 160).any() else len(t)
        for s, m in zip(STRETCHES, (on & (rate <= 160) & (i < first), on & (rate <= 160) & (i > first), on & (rate > 160))):
            c[s][0] += int((al & m).sum())
            c[s][1] += int(m.sum())
    return c


def read_row(d):
    cfg = json.loads((d / "config.json").read_text())
    app, spec = cfg["app"], cfg.get("training set", "base")  # the first read predates training sets: base
    s = pd.read_csv(d / "summary.csv", index_col=[0, 1]).loc[("test", ev.VARIANTS[-1])]
    c = stretches(d, cfg)
    alarm, n = sum(v[0] for v in c.values()), sum(v[1] for v in c.values())
    assert abs(100 * alarm / max(n, 1) - s["healthy in alarm % test-unseen"]) < .06, f"{d}: stretches do not add up"
    fp, tn = s["FP"] - alarm + c[STRETCHES[0]][0], s["TN"] - (n - alarm) + c[STRETCHES[0]][1] - c[STRETCHES[0]][0]
    new, orders = sorted(ev.train_reps(app, spec) - set(ev.TRAIN_GROUPS[app]["base"])), d.parent.parent.name[3:]  # k2-AB
    return {"app": app, "trained on": f"base + {len(new)} new ({', '.join(orders)})" if new else "base",
            "model": cfg["model"].removeprefix("orcrist-"), "new sessions": len(new),
            "minutes at 240": sum(int((on & (rate == 240)).sum()) for _, rate, on in
                                  (steps(cfg["data"], app, r) for r in cfg["runs"]["train"])) / 2,
            "F1": s["F1"], "F1 cut": round(ev.fbeta(*ev.precision_recall(s["TP"], s["FN"], fp, tn), 1), 3),
            "top@1 %": s["top@1 %"], "top@3 %": s["top@3 %"], "alarm % test": s["healthy in alarm % test"],
            "alarm % 30-240": s["healthy in alarm % test-unseen"],
            **{f"alarm % {k}": round(100 * a / max(m, 1), 1) for k, (a, m) in c.items()},
            "alarm % noop": s["healthy in alarm % noop"], "training set": spec, "sessions": " ".join(map(str, new)),
            "code": cfg["code"]["commit"][:7] + ("+" * cfg["code"]["uncommitted_changes"]), "written": cfg["written_utc"]}


def reads():
    dirs = [d for d in sorted(RES.glob("*-B0/*")) + sorted(RES.glob("load240/*/*-B0/*")) if (d / "summary.csv").exists()]
    df = pd.DataFrame([read_row(d) for d in dirs])
    return df.assign(_m=df.model.map(lambda m: ORDER.get(m, ORDER.get(f"orcrist-{m}")))) \
        .sort_values(["app", "_m", "new sessions", "trained on"]).drop(columns="_m").reset_index(drop=True)


def tuning():
    rows = []
    for p in sorted(RES.glob("tuning/*-B0/*/choice.json")):
        c = json.loads(p.read_text())
        f, out = c["figures"]["chosen"], c["figures"].get("chosen, scenario left out", {})
        rows.append({"app": c["app"], "model": c["model"].removeprefix("orcrist-"), "F1": f["F1"],
                     "F1, scenario left out": out.get("F1"), "alarm %": f["healthy in alarm %"], "top@1 %": f["top@1 %"],
                     "top@3 %": f["top@3 %"]})
    df = pd.DataFrame(rows)
    return df.assign(_m=df.model.map(lambda m: ORDER.get(m, ORDER.get(f"orcrist-{m}")))).sort_values(["app", "_m"]) \
        .drop(columns="_m").round({"F1": 3, "F1, scenario left out": 3, "alarm %": 1, "top@1 %": 1, "top@3 %": 1})


def table(df):
    cells = lambda r: "| " + " | ".join("" if pd.isna(v) else f"{v:g}" if isinstance(v, float) else str(v) for v in r) + " |"
    return "\n".join([cells(df.columns), "|" + "---|" * len(df.columns), *map(cells, df.itertuples(index=False))])


def main():
    r, t = reads(), tuning()
    r.to_csv(RES / "overview.csv", index=False)
    show = ["trained on", "model", "F1", "F1 cut", "top@1 %", "top@3 %", "alarm % test", "alarm % 30-240",
            *(f"alarm % {s}" for s in STRETCHES), "alarm % noop"]
    text = ["# Results", "",
            "Written by `python -m anomaly.models.overview` from the files of this folder: do not edit by hand. The test "
            "reads are also in `overview.csv`, with the sessions of each training, its minutes at 240 req/s, the code "
            "commit (+: uncommitted changes) and the time.",
            "", "## Test reads", "",
            "Test fold, variant model + restart + absence. *base*: the train sessions of the first test read, load up to "
            "160 req/s. *base + N new (X)*: experiment 2, base plus the first N new sessions (load up to 240) in order X, "
            "fixed before their collection; orders that give the same sessions share a row. "
            "*alarm %*: healthy steps in alarm, on the clean test sessions, on the sessions loaded at 30-240 req/s, on "
            "these split in three stretches (at 160 or less before the first step above 160, at 160 or less after it, "
            "above 160), on the noop runs. *F1 cut*: F1 counting, in the 30-240 sessions, only the steps before the first "
            "one above 160.", ""]
    for app, g in r.groupby("app"):
        text += [f"### {app}", "", table(g[show]), ""]
    text += ["## Cross-validation of the tuning", "",
             "What the tuning chose, on the train and val sessions and the dev faults; the test is not read.", ""]
    for app, g in t.groupby("app"):
        text += [f"### {app}", "", table(g.drop(columns="app")), ""]
    (RES / "README.md").write_text("\n".join(text))
    print(f"{len(r)} test reads, {len(t)} tunings: {RES / 'README.md'}, {RES / 'overview.csv'}")


if __name__ == "__main__":
    main()
