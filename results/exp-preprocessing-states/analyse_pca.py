"""Numbers for the report from the PCA grids (no test data). Writes exp/pca_numbers.json."""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from anomaly import build, inputs
from anomaly.models import cv, evaluate as ev

D = Path(sys.argv[1]); V = cv.VARIANT
VARIANTS = ["B0", "T10", "S1", "S5", "S10"]
STORES = ("mongodb", "redis", "memcached")
out = {"grid": {}, "chosen": {}, "joint": {}, "sessions": {}, "faults": {}, "drivers": {}, "threads_healthy": {}, "threads_dev": {}}
for app in ("hotel", "social"):
    G = {v: pickle.load(open(D / "grid" / f"{app}_{v}.pkl", "rb")) for v in VARIANTS}
    out["grid"][app] = {v: G[v]["grid"].round(4).to_dict("records") for v in VARIANTS}
    out["chosen"][app] = {v: G[v]["grid"][G[v]["grid"].chosen].iloc[0].to_dict() for v in VARIANTS}
    allg = pd.concat([G[v]["grid"].assign(variant=v) for v in VARIANTS], ignore_index=True)
    F1, T3 = allg["F1"].to_numpy(), allg["top@3 %"].to_numpy()
    allg["pareto"] = [not any((F1[j] >= F1[i]) & (T3[j] >= T3[i]) & ((F1[j] > F1[i]) | (T3[j] > T3[i])) for j in range(len(allg))) for i in range(len(allg))]
    out["joint"][app] = cv.choose(allg).to_dict()
    out["sessions"][app] = {v: G[v]["chosen"]["sessions"] for v in VARIANTS}
    fa = {v: G[v]["chosen"]["faults"].groupby("run")[[f"{V} found", f"{V} top@3"]].mean() for v in VARIANTS}
    sc = G["B0"]["chosen"]["faults"].groupby("run")["scenario"].first()
    ch = fa["B0"].join(fa["S10"], rsuffix=" S10")
    ch = ch[(ch.iloc[:, 0] != ch.iloc[:, 2]) | (ch.iloc[:, 1] != ch.iloc[:, 3])]
    out["faults"][app] = [{"run": r.split("/")[-1], "scenario": sc[r], "found B0": a, "top@3 B0": b, "found S10": c, "top@3 S10": d}
                          for r, (a, b, c, d) in ch.iterrows()]
    # drivers of the false alarms at the chosen configs, B0 and S10
    runs = {}
    th = inputs.B0.index("threads")
    for v in ("B0", "S10"):
        rr = ev.load(app, build.DATASET / "built")
        if v == "S10":
            alt = {r.id: r for r in ev.load(app, build.DATASET / "built", delta={**inputs.DELTA, "threads": 10})}
            for r in rr:
                st = [i for i, s in enumerate(r.services) if any(k in s for k in STORES)]
                r.X[:, st, th] = alt[r.id].X[:, st, th]
        c = out["chosen"][app][v]
        res = cv.cross_validate("pca", rr, {"VAR": c["VAR"], "SD_FLOOR": c["SD_FLOOR"]})
        drv = {}
        for f in res.folds:
            m = f.model
            for r in f.held:
                a = r.alarm[V] & r.on[:, None]
                for k, i in zip(*np.nonzero(a)):
                    z = (r.P[k, i] - m.mu[i]) / m.scale[i]
                    d = m.features[int(np.nanargmax(np.abs(z)))] if np.isfinite(z).any() else "rule"
                    drv[d] = drv.get(d, 0) + 1
        out["drivers"].setdefault(app, {})[v] = drv
        if v == "B0":
            runs = rr
    # threads in healthy train+val sessions per service; dev targets' direction
    healthy = [r for r in runs if r.role in ("train", "val")]
    rows = []
    for i, s in enumerate(healthy[0].services):
        rng = []
        for r in healthy:
            x = np.round(np.expm1(r.X[r.on, i, th])); x = x[np.isfinite(x)]
            if len(x): rng.append(x.max() - x.min())
        rows.append({"service": s, "store": any(k in s for k in STORES), "sessions with a change %": 100 * float(np.mean(np.array(rng) >= 2)),
                     "median range": float(np.median(rng))})
    out["threads_healthy"][app] = rows
    up = down = same = 0
    for r in runs:
        if r.role != "fault-dev" or not r.targets: continue
        x = np.expm1(r.X[:, :, th]); k0 = int(np.argmax(r.fault)); i = r.targets[0]
        p0 = np.nanmedian(x[max(k0 - 4, 0):k0, i])
        if not np.isfinite(p0): continue
        hi, lo = np.nanmax(x[r.fault, i]), np.nanmin(x[r.fault, i])
        up += hi > p0 + .5; down += lo < p0 - .5; same += (hi <= p0 + .5) and (lo >= p0 - .5)
    out["threads_dev"][app] = {"up": int(up), "down": int(down), "unchanged": int(same)}
(D / "pca_numbers.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
for app in out["joint"]:
    j = out["joint"][app]
    print(app, "joint choice:", j["variant"], j["VAR"], j["SD_FLOOR"], "F1 %.3f FA %.2f found %.1f top@3 %.1f" % (j["F1"], j["healthy in alarm %"], j["faults found %"], j["top@3 %"]))
    print("   drivers", out["drivers"][app])
    print("   sessions B0 vs S10:", {s: f"{out['sessions'][app]['B0'][s]}->{out['sessions'][app]['S10'][s]}" for s in out["sessions"][app]["B0"] if out['sessions'][app]['B0'][s] or out['sessions'][app]['S10'][s]})
    print("   faults that change B0 -> S10:", [(f["run"][:40], f["found B0"], f["found S10"], f["top@3 B0"], f["top@3 S10"]) for f in out["faults"][app]])
    print("   dev threads:", out["threads_dev"][app])
