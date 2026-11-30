"""PCA grid VAR x SD_FLOOR for one app and preprocessing variant; pooled metrics per config, chosen by cv.choose's rule.
PYTHONPATH=. python results/exp-preprocessing-states/grid_job.py <app> <variant> <outdir>"""
import itertools, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from anomaly import build, inputs
from anomaly.models import cv, evaluate as ev

app, variant, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
V = cv.VARIANT
STORES = ("mongodb", "redis", "memcached")
lag = int(variant[1:]) if variant[1:].isdigit() else None
runs = ev.load(app, build.DATASET / "built", delta={**inputs.DELTA, "threads": lag} if variant[:1] == "T" else inputs.DELTA)
if variant[:1] == "S":
    th = inputs.B0.index("threads")
    alt = {r.id: r for r in ev.load(app, build.DATASET / "built", delta={**inputs.DELTA, "threads": lag})}
    for r in runs:
        store = [i for i, s in enumerate(r.services) if any(k in s for k in STORES)]
        r.X[:, store, th] = alt[r.id].X[:, store, th]
rows, keep = [], {}
for var, fl in itertools.product((0.9, 0.95, 0.97, 0.99, 0.995), (0.0, 0.05, 0.1, 0.2, 0.3)):
    res = cv.cross_validate("pca", runs, {"VAR": var, "SD_FLOOR": fl})
    p = res.pooled.loc[V]
    sess = {}
    for f in res.folds:
        for r in f.held:
            sess[r.id.split("__")[-1]] = int((r.alarm[V].any(1) & r.on).sum())
    rows.append({"VAR": var, "SD_FLOOR": fl, **{k: float(p[k]) for k in ("F1", "precision", "recall", "healthy in alarm %",
                 "faults found %", "top@1 %", "top@3 %", "top@5 %", "minutes to alarm, median", "top@3 % sd", "healthy in alarm % sd")}})
    keep[var, fl] = {"faults": res.faults, "sessions": sess}
df = pd.DataFrame(rows)
F1, T3 = df["F1"].to_numpy(), df["top@3 %"].to_numpy()
df["pareto"] = [not any((F1[j] >= F1[i]) & (T3[j] >= T3[i]) & ((F1[j] > F1[i]) | (T3[j] > T3[i])) for j in range(len(df))) for i in range(len(df))]
ch = cv.choose(df)
df["chosen"] = (df.VAR == ch.VAR) & (df.SD_FLOOR == ch.SD_FLOOR)
pickle.dump({"app": app, "variant": variant, "grid": df, "chosen": keep[ch.VAR, ch.SD_FLOOR], "default": keep[0.95, 0.0]},
            open(out / f"{app}_{variant}.pkl", "wb"))
print(f"{app} {variant}: chosen VAR {ch.VAR} SD_FLOOR {ch.SD_FLOOR}: F1 {ch.F1:.3f} FA {ch['healthy in alarm %']:.2f} "
      f"found {ch['faults found %']:.1f} top@3 {ch['top@3 %']:.1f} | best F1 {df.F1.max():.3f}, best top@3 {df['top@3 %'].max():.1f}", flush=True)
