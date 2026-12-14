"""Experiment 2: train and evaluate the models with the new sessions loaded up to 240 req/s, along a learning curve.

    PYTHONPATH=. python -m anomaly.models.load240 hotel [--dry]

Each training set is the base train plus the first k new sessions (evaluate.TRAIN_GROUPS load240) of an order fixed
before the collection; orders that give the same sessions share one set, named after all of them (k2-AB). With k = 1, 2
and 4 only orcrist-AC-TM and pca-TM, with k = 6 all ten models; k = 6 runs first. Every step is the train.py or
evaluate.py command, written to results/load240/<set>/<model>-B0/<app>/. A step already done there is skipped, so a
stopped run starts again where it was. The results are read with python -m anomaly.models.overview.
"""
import argparse
import subprocess
import sys

from anomaly.models import evaluate as ev

ORDERS = {"hotel": {"A": [34, 35, 36, 37, 38, 39], "B": [39, 36, 34, 37, 35, 38], "C": [36, 38, 39, 35, 37, 34]},
          "social": {"A": [32, 33, 34, 35, 36, 37], "B": [33, 32, 37, 35, 34, 36], "C": [37, 34, 36, 35, 32, 33]}}
CURVE = ("orcrist-AC-TM", "pca-TM")
OUT = ev.REPO / "results" / "load240"


def training_sets(app):
    """Set name -> (training set, models), largest k first."""
    sets = {}
    for k in (6, 4, 2, 1):
        for name, order in ORDERS[app].items():
            sets.setdefault(tuple(sorted(order[:k])), [k, ""])[1] += name
    return {f"k{k}-{names}": (f"base+load240[{','.join(map(str, s))}]", list(ev.MODELS) if k == 6 else list(CURVE))
            for s, (k, names) in sets.items()}


def commands(app):
    """The commands still to run, in order."""
    for name, (spec, models) in training_sets(app).items():
        for m in models:
            d = OUT / name / f"{m}-B0" / app
            steps = (["train"] if m.startswith("orcrist") and not (d / "train.json").exists() else []) + \
                    (["evaluate"] if not (d / "localization.jsonl").exists() else [])  # the last file evaluate writes
            for s in steps:
                yield [sys.executable, "-m", f"anomaly.models.{s}", m, app, "--out", str(OUT / name), "--train", spec]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("app", choices=ORDERS)
    ap.add_argument("--dry", action="store_true", help="print the commands still to run")
    a = ap.parse_args()
    todo = list(commands(a.app))
    for i, cmd in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {' '.join(cmd[2:])}", flush=True)
        if not a.dry:
            subprocess.run(cmd, check=True, cwd=ev.REPO)
