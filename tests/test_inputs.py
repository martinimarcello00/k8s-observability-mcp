# Run from the repo root: PYTHONPATH=. python tests/test_inputs.py  (no cluster, no data needed)
import numpy as np

from anomaly import build, inputs
from anomaly.inputs import fill_misses

F = [f[0] for f in build.FEATURES]
C = [j for j, f in enumerate(build.FEATURES) if f[3] == "container"]  # container features
N = [j for j, f in enumerate(build.FEATURES) if f[3] == "pod"]  # network features
R = F.index("restarts")


def run(T=8, S=2):
    # every cell present; the value of a cell is its step index; no restart
    x = np.arange(T, dtype=float)[:, None, None] + np.zeros((T, S, len(F)))
    x[:, :, R] = 0
    return x


# --- a container sample cAdvisor skipped: filled with the previous value; the input is not modified
x = run()
x[3, 0, C] = np.nan
y, p = fill_misses(x, F)
assert np.all(y[3, 0, C] == 2) and p[3, 0, 0] and np.isnan(x[3, 0, C]).all()
x = run()
x[3, 1, N] = np.nan  # the network series is a group of its own
y, p = fill_misses(x, F)
assert np.all(y[3, 1, N] == 2) and p[3, 1, 1]

# --- a pod gone for three steps: its first step is filled (online it cannot be told yet), then it is absent
x = run()
x[3:6, 0, C] = np.nan
y, p = fill_misses(x, F)
assert np.all(y[3, 0, C] == 2) and np.isnan(y[4:6, 0, C]).all()
assert list(p[3:7, 0, 0]) == [True, False, False, True]

# --- part of a group missing (the rates right after a restart): untouched, the container is there
x = run()
x[3, 0, [F.index("cpu"), F.index("cpu_user")]] = np.nan
y, p = fill_misses(x, F)
assert np.isnan(y[3, 0, F.index("cpu")]) and p[3, 0, 0]

# --- a restart at t or at t-1: not filled
x = run()
x[3, 0, C] = np.nan
x[3, 0, R] = 1 / 30
y, p = fill_misses(x, F)
assert np.isnan(y[3, 0, C]).all() and not p[3, 0, 0]
x = run()
x[4, 0, C] = np.nan
x[3, 0, R] = 1 / 30
assert np.isnan(fill_misses(x, F)[0][4, 0, C]).all()

# --- container and network missing together: the pod is gone, not a skipped sample
x = run()
x[3, 0, C + N] = np.nan
y, p = fill_misses(x, F)
assert np.isnan(y[3, 0, C + N]).all() and not p[3, 0].any()

# --- the first step has nothing before it
x = run()
x[0, 0, C] = np.nan
assert np.isnan(fill_misses(x, F)[0][0, 0, C]).all()

# --- a cell that never exists (throttling without a CPU limit) stays NaN and does not hide a skipped sample;
#     a group that does not exist at all counts as present
x = run()
x[:, 0, F.index("cpu_throttled")] = np.nan
x[3, 0, C] = np.nan
x[:, 1, N] = np.nan
y, p = fill_misses(x, F)
assert np.isnan(y[:, 0, F.index("cpu_throttled")]).all() and p[:, 0, 0].all() and p[:, 1, 1].all()
assert np.all(y[3, 0, [j for j in C if F[j] != "cpu_throttled"]] == 2)

# --- causal: step t computed on the steps up to t (online) equals step t computed on the whole run (offline)
rng = np.random.default_rng(0)
x = run(T=60, S=4)
for t, s in zip(*np.nonzero(rng.random(x.shape[:2]) < .2)):
    x[t, s, C] = np.nan
for t, s in zip(*np.nonzero(rng.random(x.shape[:2]) < .15)):
    x[t, s, N] = np.nan
for t, s in zip(*np.nonzero(rng.random(x.shape[:2]) < .05)):
    x[t, s, rng.choice(C)] = np.nan
for t, s in zip(*np.nonzero(rng.random(x.shape[:2]) < .05)):
    x[t, s, R] = 1 / 30
exists = ~np.isnan(x).all(axis=0)
y, p = fill_misses(x, F, exists)
for t in range(len(x)):
    yt, pt = fill_misses(x[:t + 1], F, exists)
    assert np.array_equal(yt[t], y[t], equal_nan=True) and np.array_equal(pt[t], p[t])

# --- lags: the threads of a store read as a change only where store_delta says, the other services keep the level
S = ["user-service", "post-storage-mongodb", "home-timeline-redis"]
th, ws = inputs.B0.index("threads"), inputs.B0.index("mem_working_set")
L = inputs.lags(S, store_delta={"threads": 2})
assert L[:, ws].tolist() == [1, 1, 1] and L[:, th].tolist() == [0, 2, 2]
assert (inputs.lags(S) == inputs.lags(S, store_delta={})).all() and inputs.lags(S)[:, th].tolist() == [0, 0, 0]
assert inputs.lags(["x-memcached"], store_delta=inputs.STORE_DELTA["social"])[0, th] == 1
assert not inputs.lags(S, store_delta=inputs.STORE_DELTA["hotel"])[:, th].any()
# threads step from 10 to 16 at step 4 in every service
x = run(T=10, S=3)
x[:, :, F.index("threads")] = np.where(np.arange(10) < 4, 10, 16)[:, None]
base, o = inputs.prepare(x, F), inputs.prepare(x, F, lag=L)
assert np.array_equal(base, inputs.prepare(x, F, lag=inputs.lags(S)), equal_nan=True)  # default = DELTA everywhere
assert np.allclose(o[:, 0, th], np.log1p(x[:, 0, F.index("threads")]))  # app service: the level
for i in (1, 2):
    assert np.isnan(o[:2, i, th]).all()
    assert np.allclose(inputs.to_units(o[2:, i, th], "threads", 2), [6 if 4 <= t < 6 else 0 for t in range(2, 10)])
rest = [j for j in range(len(inputs.B0)) if j != th]
assert np.array_equal(o[:, :, rest], base[:, :, rest], equal_nan=True)  # nothing else changes
assert inputs.unit("threads", 1) == "threads/step" and inputs.unit("threads") == "threads"
assert inputs.unit("mem_rss") == "MiB/step" and inputs.to_units(np.log1p(5.0), "threads") == 5.0

print("ok")
