"""V6, the host check: was the machine itself slow during a run?

From 27/11 the hypervisor slowed the VM down for whole sessions: every service spent 1.5-1.8 times its usual CPU for the
same traffic, with little steal and no iowait to show it. The check measures that cost directly:
- per service, the CPU it is expected to spend for its traffic, from a regression fitted on the clean train sessions
  with a normal host (log cpu_user ~ log rx_packets + load mix), kept fixed in hostcheck.json;
- per step, the median over the services of observed / expected: one service that works harder (a fault) does not
  move it, all of them together (the host) do;
- its mean over 10 minutes. A step is suspect when that mean is above SLOW times the normal cost of the VM
  configuration the run was collected on (CONFIGS).
Only the loaded steps count; in a fault run only those before the injection. Steal and iowait are reported too.

A step is suspect also when more than BUSY of the machine's CPU is in use: the application takes 1-2 of the 32 cores, so
something else is running. It does not always cost more CPU per request, but it delays every service (Social r13, 24/11:
models trained on the VM during the session took all the cores for 39 minutes, p95 of every call 2-3 times longer).

A run with more than RETRY_MIN suspect minutes is collected again (policy B); with fewer, its suspect steps are only
left out of the evaluation (policy A).

    python -m anomaly.hostcheck fit                    the coefficients, from FIT, into hostcheck.json
    python -m anomaly.hostcheck <attempt_dir> [--mark] the check of one attempt, as json; --mark writes it into its
                                                       meta.json, and makes the attempt invalid past RETRY_MIN

The builder runs the check again on every run it builds (policy A): `suspect` [T] goes into the npz, the dict into the
json as V6_host, and evaluate leaves the suspect steps out of fitting, thresholds and evaluation.
"""
import gzip
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from anomaly import build

REF = Path(__file__).with_name("hostcheck.json")
GRAPH = Path(__file__).resolve().parents[1] / "service-graph"
W = 20  # 10 minutes of 30 s steps
SLOW = 1.3  # suspect: the 10-minute cost above SLOW x the normal cost of the configuration
BUSY = 0.5  # suspect: more than this share of the machine's CPU in use
RETRY_MIN = 15  # more suspect minutes than this: the run is collected again
# The VM configurations, from the time they started, and the cost a run is compared with. 30/11 09:02 UTC the VM moved
# from a generic QEMU CPU to the host's Xeon Gold 6418H: it costs 0.71-0.75 when the host is quiet and about 1.0 when it
# is busy (Hotel r19, 30/11). Both are compared with the train (1.0), not with the quiet Xeon: a run at 1.0 is like the
# train sessions it joins; the slowdowns that differ from them are those of 27-30/11 (1.5-1.8).
CONFIGS = [("qemu", 0.0, 1.0), ("xeon-6418h", datetime.fromisoformat("2026-11-30T09:02:00+00:00").timestamp(), 1.0)]
# The fit: the clean train sessions of the first configuration with a normal host (V6 measure of 30/11)
FIT = {"hotel": [1, 2, 3, 4, 5, 6, 13, 14, 15, 16, 17, 18], "social": [1, 2, 3, 4, 5, 13, 14, 15, 16, 17, 18, 19]}
STEM = {"hotel": "noop_hotel_res", "social": "noop_social_network"}


def config(t):
    return [c for c in CONFIGS if c[1] <= t][-1]


def steps(z, lab):
    """[T] bool, the steps the check reads: loaded, past the first 5 minutes; in a fault run, before the injection."""
    if lab.get("fault_type") not in (None, "No fault") and lab["kind"] != "clean":
        return (z["rate"] > 0) & (z["t"] <= lab["t_inject"])
    return (z["rate"] > 0) & (z["t"] > (lab["t_workload"] or z["t"][0]) + 300)


def design(z, s, i):
    """Regression rows of service i on steps s: (A, y, rows), rows where both cpu_user and rx_packets are positive."""
    f = list(z["features"])
    c, p = z["x"][:, i, f.index("cpu_user")].astype(float), z["x"][:, i, f.index("rx_packets")].astype(float)
    g = s & (c > 0) & (p > 0)
    A = np.c_[np.ones(g.sum()), np.stack([(z["mix"][g] == m).astype(float) for m in (1, 2, 3)], 1), np.log(p[g])]
    return A, np.log(c[g]), g


def fit(runs):
    """Coefficients [S, 5] from a list of (z, lab); a column that never varies (a mix never used) stays 0."""
    S = len(runs[0][0]["services"])
    coef = np.zeros((S, 5))
    for i in range(S):
        A, y = zip(*[design(z, steps(z, lab), i)[:2] for z, lab in runs])
        A, y = np.concatenate(A), np.concatenate(y)
        if len(y) < 10:
            continue  # never busy in training: not read
        keep = A.std(0) > 0
        keep[0] = True
        coef[i, keep] = np.linalg.lstsq(A[:, keep], y, rcond=None)[0]
    return coef


def cost(z, lab, coef):
    """(index [T], mean over 10 minutes [T]): median over the services of observed / expected CPU; NaN off the steps read."""
    s = steps(z, lab)
    R = np.full((len(z["t"]), len(coef)), np.nan)
    for i in np.flatnonzero(np.abs(coef).sum(1) > 0):  # a service with no rows in the fit (never busy) is not read
        A, y, g = design(z, s, i)
        R[g, i] = np.exp(y - A @ coef[i])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a step with no service read: NaN
        idx = np.nanmedian(R, 1)
    mean = pd.Series(idx).rolling(W, min_periods=min(W, max(4, int(s.sum())))).mean().to_numpy()
    return idx, mean


def check(attempt_dir, ref=None):
    """The check of one attempt: a dict, its `suspect` [T] bool mask aside."""
    attempt_dir = Path(attempt_dir)
    return check_built(*build.build_run(attempt_dir, GRAPH), attempt_dir, ref)


def check_built(z, lab, attempt_dir, ref=None):
    """check() on a run already built (z, lab of build.build_run); attempt_dir is read for steal and iowait only."""
    app = "hotel" if "hotel" in lab["app_scenario"].lower() else "social"
    ref = ref or json.loads(REF.read_text())
    if list(z["services"]) != ref[app]["services"]:
        raise ValueError(f"services differ from the fit's: {list(z['services'])}")
    idx, mean = cost(z, lab, np.array(ref[app]["coef"]))
    name, _, base = config(z["t"][0])
    suspect = mean > SLOW * base
    shares, busy = {}, np.zeros(len(z["t"]), bool)
    path = attempt_dir / "prometheus" / "extra_node_cpu.json.gz"
    if path.exists():
        series = json.load(gzip.open(path, "rt"))
        for mode in ("steal", "iowait"):
            shares[mode] = float(np.nanmean(build.host_iowait(series, z["t"], 30, mode)))
        busy = (build.host_iowait(series, z["t"], 30, "idle") < 1 - BUSY) & steps(z, lab)
        suspect |= busy
    minutes = float(suspect.sum() * 0.5)
    out = {"config": name, "baseline": base, "threshold": round(SLOW * base, 3),
           "cost_median": round(float(np.nanmedian(idx)), 3) if np.isfinite(idx).any() else None,
           "cost10_max": round(float(np.nanmax(mean)), 3) if np.isfinite(mean).any() else None,
           "busy_min": float(busy.sum() * 0.5), "suspect_min": minutes, "steps_read": int(steps(z, lab).sum()), "slow": minutes > RETRY_MIN,
           **{f"{m}_pct": round(100 * v, 2) for m, v in shares.items()}}
    return out, suspect


def mark(attempt_dir, out):
    """Write the check into the attempt's meta.json; a slow host makes a valid attempt invalid, with the reason."""
    p = Path(attempt_dir) / "meta.json"
    meta = json.loads(p.read_text())
    meta["V6_host"] = out
    if out["slow"] and meta["status"] == "valid":
        meta["status"] = "invalid"
        meta["reason"] = f"V6: host slow or busy for {out['suspect_min']:g} min (10-minute cost above {out['threshold']}, or CPU over {BUSY:.0%} in use)"
    p.write_text(json.dumps(meta, indent=2))


def main(argv):
    if argv[0] == "fit":
        ref = {}
        for app, reps in FIT.items():
            runs = [build.build_run(build.last_valid_attempt(build.DATASET / "raw" / app / "clean" / f"{STEM[app]}__r{r}"), GRAPH)
                    for r in reps]
            ref[app] = {"services": list(runs[0][0]["services"]), "coef": fit(runs).round(6).tolist(),
                        "runs": [f"r{r}" for r in reps]}
        REF.write_text(json.dumps(ref, indent=1) + "\n")
        return
    out, _ = check(argv[0])
    if "--mark" in argv:
        mark(argv[0], out)
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
