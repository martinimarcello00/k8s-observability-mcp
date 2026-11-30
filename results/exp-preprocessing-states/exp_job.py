"""One experiment job: CV of a model on one app with one preprocessing variant, for each hp set. Writes a pickle per hp.
PYTHONPATH=. python results/exp-preprocessing-states/exp_job.py <model> <app> <variant> <outdir> [seed]
Variants: B0; S<w>: T<w> for the stores only; T<w>: threads as its change over w steps; TX: threads out of the model (column NaN, dropped by MIN_FINITE)."""
import pickle, sys, time
from pathlib import Path
import numpy as np
from anomaly import build, inputs
from anomaly.models import cv, evaluate as ev

name, app, variant, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv) > 5 else None
V = cv.VARIANT
delta = {**inputs.DELTA, "threads": int(variant[1:])} if variant[:1] == "T" and variant[1:].isdigit() else inputs.DELTA
runs = ev.load(app, build.DATASET / "built", delta=delta)
STORES = ("mongodb", "redis", "memcached")
if variant[:1] == "S":  # threads as its change over w steps for the stores only, the level for the other services
    th = inputs.B0.index("threads")
    alt = {r.id: r for r in ev.load(app, build.DATASET / "built", delta={**inputs.DELTA, "threads": int(variant[1:])})}
    for r in runs:
        store = [i for i, s in enumerate(r.services) if any(k in s for k in STORES)]
        r.X[:, store, th] = alt[r.id].X[:, store, th]
if variant == "TX":
    for r in runs:
        r.X[:, :, inputs.B0.index("threads")] = np.nan
GRID = {"hotel": {"VAR": 0.99, "SD_FLOOR": 0.05}, "social": {"VAR": 0.99, "SD_FLOOR": 0.2}}
hps = {"default": {}, "grid": GRID[app]} if name == "pca" else {"default": {"SEED": seed}}
for tag, hp in hps.items():
    t0 = time.time()
    res = cv.cross_validate(name, runs, hp)
    sess, drivers = {}, {}
    for f in res.folds:
        m = f.model
        for r in f.held:
            a = r.alarm[V] & r.on[:, None]
            sess[r.id.split("__")[-1]] = (int(a.any(1).sum()), int(r.on.sum()), f.i)
            if name == "pca":
                for k, i in zip(*np.nonzero(a)):
                    z = (r.P[k, i] - m.mu[i]) / m.scale[i]
                    d = m.features[int(np.nanargmax(np.abs(z)))] if np.isfinite(z).any() else "rule"
                    drivers[d] = drivers.get(d, 0) + 1
    key = f"{name}_{app}_{variant}_{tag}" + (f"_s{seed}" if seed is not None else "")
    pickle.dump({"name": name, "app": app, "variant": variant, "hp": tag, "seed": seed, "pooled": res.pooled, "table": res.table,
                 "faults": res.faults, "sessions": sess, "drivers": drivers}, open(out / f"{key}.pkl", "wb"))
    p = res.pooled.loc[V]
    print(f"{key}: F1 {p['F1']:.3f} FA {p['healthy in alarm %']:.2f} found {p['faults found %']:.1f} top@3 {p['top@3 %']:.1f} "
          f"({time.time() - t0:.0f} s)", flush=True)
