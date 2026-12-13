# Run from the repo root: PYTHONPATH=. python tests/test_explain.py  (no cluster, no data needed)
from types import SimpleNamespace

import numpy as np
import pandas as pd

from anomaly import explain

# --- edge_series: 30 calls per step from frontend to search (search's span 2 ms shorter than the call) and to a cache,
# in the last two steps; the traces cover the first one too (a lone span at 0 s), without calls
grid = np.array([30.0, 60.0, 90.0])
rows = [dict(trace=f"x{t}", span="x", parent="", start_us=int(t * 1e6), duration_us=10, service="frontend", kind="server", callee="", datastore=False)
        for t in (0.0, 95.0)]
for k, t0 in enumerate((30.0, 60.0)):
    for n in range(30):
        tr, us = f"t{k}-{n}", int((t0 + 1 + n * 0.5) * 1e6)
        rows += [dict(trace=tr, span="c", parent="r", start_us=us, duration_us=5000, service="frontend", kind="client", callee="search", datastore=False),
                 dict(trace=tr, span="s", parent="c", start_us=us + 1000, duration_us=3000, service="search", kind="server", callee="", datastore=False),
                 dict(trace=tr, span="m", parent="r", start_us=us, duration_us=400, service="frontend", kind="client", callee="memcached-x", datastore=True)]
spans = pd.DataFrame(rows)
e = explain.edge_series(spans, grid, 30, 1.0, min_spans=20)
calls, p50 = e[("frontend", "search")]
assert np.allclose(calls, [0, 1, 1]), calls                    # 30 calls in 30 s; none in the first step
assert np.isnan(p50[0]) and np.allclose(p50[1:], 2.0), p50     # 5 ms by the caller - 3 ms by the callee
assert np.allclose(e[("frontend", "memcached-x")][1][1:], 0.4)  # a cache: the whole call
assert np.isnan(explain.edge_series(spans, grid, 30, 1.0, min_spans=31)[("frontend", "search")][1]).all()
assert np.isnan(explain.edge_series(spans, grid, 30, 1.0, gaps=(60.0,))[("frontend", "search")][0][1])  # a trace gap

# --- edge_degree: above 1 when the delay passes the normal high or the calls fall under the normal low
d = explain.edge_degree(np.array([10.0, 10.0, 0.0]), np.array([1.0, 300.0, np.nan]), [2.0, 5.0])
assert np.allclose(d, [0.5, 99, 99]), d  # 300 / 2 = 150 and 5 / 0 are capped at 99
assert np.allclose(explain.edge_degree(np.array([10.0]), np.array([4.0]), [2.0, None]), [2.0])
assert np.isnan(explain.edge_degree(np.array([10.0]), np.array([4.0]), None)).all()

# --- outcome: the classes from the ranking at the first alarm
def run(alarm_at):  # 3 services, target 0; alarm_at {service: first step}, degree 2 from there, 0.1 before
    T = 6
    norm = np.full((T, 3), 0.1)
    for i, k in alarm_at.items():
        norm[k:, i] = 2.0 + i  # a later service has a larger degree
    a = norm > 1
    z = np.zeros((T, 3), bool)
    return SimpleNamespace(t=np.arange(T) * 30.0, t_inject=45.0, fault=np.arange(T) * 30.0 > 45, targets=[0], services=["a", "b", "c"],
                           norm=norm, alarm={"model+restart+absence": a}, rule={"model+restart+absence": z}, restart=z, absent=z)
assert explain.outcome(run({0: 2}))["class"] == "OK"
assert explain.outcome(run({0: 2, 1: 2}))["class"] == "B"         # b ranks first (larger degree), a second
assert explain.outcome(run({1: 2}))["class"] == "D"
assert explain.outcome(run({}))["class"] == "E"
assert explain.family("net_delay_search") == "rete" and explain.family("redis_misconfig_graph") == "applicativo"
print("ok")
