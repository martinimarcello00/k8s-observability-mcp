"""Train the final network of a model on one app and save it, without reading the test.

    PYTHONPATH=. python -m anomaly.models.train orcrist-AC-TM hotel [--data <build.DATASET>/built] [--out results] [--train base]

The parameters are those its tuning chose (results/tuning/<model>-B0/<app>/choice.json, whatever OUT). As in the protocol
of evaluate.py, the weights come from the train sessions of the training set (evaluate.TRAIN_GROUPS, base by default), the
val sessions stop the training, and the thresholds of each service are its largest persistent score and its largest
single-step score (the spike rule) over both. Only those sessions and the dev faults are loaded.

Written to OUT/<model>-B0/<app>/: model.pt (weights of every seed, scaling, features and cells, services, thresholds
[2, S]: persistent and single step, parameters), which evaluate.py loads; train.json (data, code, sessions, how each
network trained).
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from anomaly import build
from anomaly.models import evaluate as ev


def train(name, app, data, out, train="base"):
    runs, hp = ev.load(app, data, test=False, train=train), ev.tuned(name, app)
    tr, val = ([r for r in runs if r.role == role] for role in ("train", "val"))
    model = ev.MODELS[name](**hp)
    ev.fit(model, tr, val)
    ev.score_runs(model, tr + val)
    thr, thr1 = ev.healthy_max(tr + val, "score"), ev.healthy_max(tr + val, "score1")
    d = Path(out, f"{name}-B0", app)
    d.mkdir(parents=True, exist_ok=True)
    model.save(d / "model.pt", runs[0].services, np.stack([thr, thr1]))
    keys = ("SEED", "epochs", "best_epoch", "train_loss", "val_loss", "active_dims", "seconds")
    (d / "train.json").write_text(json.dumps({
        "model": name, "app": app, "hp": hp, "features": model.features, "data": str(data),
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code": ev.git_state(),
        "training set": train, "train": [r.id for r in tr], "val": [r.id for r in val], "steps": sum(int(r.on.sum()) for r in tr + val),
        "networks": [{k: m.params[k] for k in keys} for m in getattr(model, "nets", [model])],
        "thresholds": dict(zip(runs[0].services, map(float, thr))),
        "thresholds 1 step": dict(zip(runs[0].services, map(float, thr1)))}, indent=1))
    return model, thr, d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=[m for m in ev.MODELS if m.startswith("orcrist")])
    ap.add_argument("app", choices=("hotel", "social"))
    ap.add_argument("--data", default=build.DATASET / "built")
    ap.add_argument("--out", default=ev.REPO / "results")
    ap.add_argument("--train", default="base", help="training set: groups of evaluate.TRAIN_GROUPS, e.g. base+load240[36,38]")
    a = ap.parse_args()
    model, thr, d = train(a.model, a.app, a.data, a.out, a.train)
    print(f"{a.model}, {a.app}: {model.params['parameters']} weights, {model.params['seconds']:.0f} s, written to {d}")
