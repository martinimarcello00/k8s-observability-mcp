# Run from the repo root: PYTHONPATH=. python tests/test_baselines.py  (no cluster, no data needed)
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd

from anomaly.models import baselines as b

rng = np.random.default_rng(0)
C = len(b.CHANNELS)
cpu, p95, rst = (b.CHANNELS.index(c) for c in ("cpu_user", "self_p95_ms", "restarts"))

# --- healthy: 3 services at 10 +- 1 in every channel, no restarts, no error in the logs (last column)
H = 10 + rng.normal(size=(500, 3, C + 1))
H[:, :, [rst, C]] = 0
x = np.full((4, 3, C + 1), 10.0)
x[:, :, [rst, C]] = 0

# --- simplerca: alerts are counted per step and channel, so 3 small ones beat a single huge one
y = x.copy()
y[:3, 2, cpu] = 14
y[0, 1, cpu] = 1000
assert list(b.simplerca(y, H)) == [2, 1, 0]
# a P95 latency alarms above 3 times its healthy mean, not above 3 sd; log errors at the first one when healthy has none
y = x.copy()
y[:, 0, p95] = 25
y[:2, 1, p95] = 35
y[:3, 2, C] = 1
assert list(b.simplerca(y, H)[:2]) == [2, 1]
# the same number of alerts: the larger z-score first; a decrease or a missing service raises nothing
y = x.copy()
y[0, 0, cpu], y[0, 1, cpu] = 20, 30
y[:, 2] = np.nan
assert list(b.simplerca(y, H)) == [1, 0, 2]

# --- baro: the largest (value - median) / IQR of any channel, in any step
Hb, xb = H[:, :, :C], x[:, :, :C]
y = xb.copy()
y[:3, 2, cpu] = 14
y[0, 1, cpu] = 1000
assert list(b.baro(y, Hb)) == [1, 2, 0]
# a range of 0 scales by 1: one restart scores 1 here, below a channel 4 above a range of about 1.35
y = xb.copy()
y[0, 0, rst], y[0, 1, cpu] = 1, 14
assert list(b.baro(y, Hb)[:2]) == [1, 0]

# --- carry: the last value seen, 0 before the first
assert b.carry(np.array([[np.nan], [2.0], [np.nan], [np.nan]])).ravel().tolist() == [0, 2, 2, 2]

with tempfile.TemporaryDirectory() as tmp:
    # --- log_errors: a line belongs to the step that ends after it; before the grid, after it or of another node: out
    Path(tmp, "hotel", "dev").mkdir(parents=True)
    pd.DataFrame([(60, "a", "ERROR x"), (61, "a", "request failed"), (89, "a", "fine"), (90, "b", "Exception"), (91, "b", "error"),
                  (30, "a", "error"), (121, "a", "error"), (70, "other", "error")],
                 columns=["t", "service", "message"]).to_csv(Path(tmp, "hotel", "dev", "r.logs.csv.gz"), index=False)
    r = SimpleNamespace(id="dev/r", t=np.array([60, 90, 120]), services=["a", "b"])
    assert b.log_errors(tmp, "hotel", r).tolist() == [[1, 0], [1, 1], [0, 1]]

    # --- ours: over the whole fault a service takes its largest peak, those meeting a rule first; the first alarm is
    # the first line during the fault
    d = Path(tmp)
    pd.DataFrame([("r", "a", 1, 5.0, 0, 0), ("r", "a", 1, 9.0, 0, 0), ("r", "b", 1, 7.0, 0, 0), ("r", "c", 1, 0.4, 0, 1),
                  ("r", "e", 0, 99.0, 0, 0)],
                 columns=["run", "service", "during_fault", "peak", "restart", "absent"]).to_csv(d / "alarms.csv", index=False)
    (d / "localization.jsonl").write_text("\n".join(json.dumps(
        {"run": "r", "t": t, "during_fault": f, "services": [{"service": s}]}) for t, f, s in ((10, False, "e"), (40, True, "b"), (70, True, "a"))))
    whole, first = b.ours(d)
    assert whole == {"r": ["c", "a", "b"]} and first == {"r": (40, ["b"])}

print("baselines: ok")
