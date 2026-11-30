"""Step 0: what drives the false alarms of the PCA in CV (held-out healthy sessions) and the first alarms of dev faults.
Driver = the feature with the largest |z| of the alarmed service at the step; residual = where the SPE lands. No test data."""
import sys
from collections import Counter
import numpy as np
from anomaly import build
from anomaly.models import cv, evaluate as ev

V = ev.VARIANTS[-1]
app = sys.argv[1]
runs = ev.load(app, build.DATASET / "built")
res = cv.cross_validate("pca", runs)
print(f"===== {app}: pooled FA {res.pooled.loc[V, 'healthy in alarm %']:.1f}%  F1 {res.pooled.loc[V, 'F1']:.3f}  top@3 {res.pooled.loc[V, 'top@3 %']:.1f}")
drivers = Counter()
for f in res.folds:
    m = f.model; F = list(m.features)
    trz = {}
    for r in f.held:
        a = r.alarm[V] & r.on[:, None]
        n = int(a.any(1).sum())
        if not n:
            continue
        per = Counter()
        for k, i in zip(*np.nonzero(a)):
            z = (r.P[k, i] - m.mu[i]) / m.scale[i]
            if not np.isfinite(z).any():
                per[(r.services[i], "rule")] += 1
                continue
            d = F[int(np.nanargmax(np.abs(z)))]
            per[(r.services[i], d)] += 1
            drivers[d] += 1
        top = ", ".join(f"{s}:{d} {c}" for (s, d), c in per.most_common(3))
        print(f"  fold {f.i} {r.id.split('__')[-1]:4s} {n:3d}/{int(r.on.sum())} steps  [{top}]")
print("  drivers over all (service, step) false alarms:", dict(drivers.most_common()))
# dev faults: what drives the first alarm of the target, and does the target's threads move after the injection?
first = Counter(); moved = 0; nf = 0
for f in res.folds[:1]:
    m = f.model; F = list(m.features); jt = F.index("threads")
    for r in f.dev:
        if not r.targets:
            continue
        nf += 1
        pre = r.on & ~r.fault
        for i in r.targets:
            x = r.P[:, i, jt]
            if np.nanmax(np.abs(x[r.fault] - np.nanmedian(x[pre] if pre.any() else x[r.on][:1]))) > 0.2:
                moved += 1
                break
        st = ev.starts(r.alarm[V]) & r.fault[:, None]
        if st.any():
            k = int(np.argmax(st.any(1))); i = int(np.argmax(st[k]))
            z = (r.P[k, i] - m.mu[i]) / m.scale[i]
            first[F[int(np.nanargmax(np.abs(z)))] if np.isfinite(z).any() else "rule"] += 1
print(f"  dev (fold 0 model): {nf} faults; target threads moved (log1p > 0.2) in {moved}; driver of the first alarm: {dict(first.most_common())}")
