"""Figure data: Social CV session r7 (train/val, not test), user-timeline-mongodb threads and the alarms of B0 and S10."""
import json, sys
import numpy as np
from anomaly import build, inputs
from anomaly.models import cv, evaluate as ev
V = cv.VARIANT; th = inputs.B0.index("threads"); STORES = ("mongodb", "redis", "memcached")
out = {}
for v in ("B0", "S10"):
    runs = ev.load("social", build.DATASET / "built")
    if v == "S10":
        alt = {r.id: r for r in ev.load("social", build.DATASET / "built", delta={**inputs.DELTA, "threads": 10})}
        for r in runs:
            st = [i for i, s in enumerate(r.services) if any(k in s for k in STORES)]
            r.X[:, st, th] = alt[r.id].X[:, st, th]
    res = cv.cross_validate("pca", runs, {"VAR": 0.995, "SD_FLOOR": 0.2})
    for f in res.folds:
        for r in f.held:
            if r.id.endswith("__r7"):
                i = r.services.index("user-timeline-mongodb")
                m = r.on
                t = (r.t[m] - r.t[m][0]) / 60
                out["minute"] = np.round(t, 2).tolist()
                out["threads"] = np.round(np.expm1(runs[[q.id for q in runs].index(r.id)].X[m, i, th]) if v == "B0" else 0, 1).tolist() if v == "B0" else out["threads"]
                out[f"alarm {v}"] = (r.alarm[V].any(1)[m]).astype(int).tolist()
                out[f"alarm svc {v}"] = (r.alarm[V][m, i]).astype(int).tolist()
                out[f"norm {v}"] = np.round(r.norm[m, i], 2).tolist()
                if v == "S10":
                    out["change10"] = np.round(inputs.to_units(r.X[m, i, th], "threads"), 1).tolist()
json.dump(out, open(sys.argv[1], "w"))
print({k: (sum(v) if k.startswith("alarm") else len(v)) for k, v in out.items()})
print("threads levels:", sorted(set(out["threads"])))
