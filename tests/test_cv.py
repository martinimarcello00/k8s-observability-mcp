# Run from the repo root: PYTHONPATH=. python tests/test_cv.py  (no cluster, no data needed)
from types import SimpleNamespace

import numpy as np
import optuna

from anomaly import inputs
from anomaly.models import cv, evaluate as ev

S = 2


def run(i, role, T, fault=False):
    """A run whose feature 0 is the number i everywhere: a stub model that scores it tells which runs it was given."""
    X = np.zeros((T, S, len(inputs.B0)))
    X[:, :, 0] = i
    t = np.arange(T) * 30.0
    return SimpleNamespace(id=f"{role}/r{i}", role=role, fold="dev" if fault else None, t=t, on=np.ones(T, bool),
                           services=["a", "b"], t_inject=-1.0 if fault else None, fault=np.full(T, fault),
                           healthy=np.zeros(T, bool), X=X, lag=np.zeros((S, len(inputs.B0)), int), absent=np.zeros((T, S), bool), targets=[0] if fault else [],
                           scenario="x", source=role)


class Stub:
    """Scores a step with its run number: the threshold is the largest number among the runs it was fit on."""
    features = (inputs.B0[0],)
    params = {}
    seen = []

    def fit(self, X, val, services):
        Stub.seen.append(({int(x[0, 0, 0]) for x in X}, {int(x[0, 0, 0]) for x in val}))

    def score(self, X):
        return X.copy(), np.zeros_like(X)


ev.MODELS["stub"] = Stub
sessions = [run(i, "train", 180 if i <= 6 else 90) for i in range(1, 12)] + [run(i, "val", 180) for i in (12, 13)]
others = [run(20, "test", 90), run(21, "test-unseen", 90), run(22, "noop", 30)]
dev = [run(30 + i, "fault-dev", 30, fault=True) for i in range(3)]
runs = sessions + others + dev

# --- folds: a partition of the clean train and val sessions only, balanced by steps
fs = cv.folds(runs)
ids = [r.id for f in fs for r in f]
assert sorted(ids) == sorted(r.id for r in sessions) and len(set(ids)) == len(ids)
steps = [sum(int(r.on.sum()) for r in f) for f in fs]
assert max(steps) - min(steps) <= 180, steps

# --- each fold is measured and nothing else: fit on three other folds, stopped on the next one, thresholded on both
res = cv.cross_validate("stub", runs)
numbers = lambda rs: {int(r.X[0, 0, 0]) for r in rs}
for i, (f, (fit, val)) in enumerate(zip(res.folds, Stub.seen)):
    mine, stop = numbers(fs[i]), numbers(fs[(i + 1) % len(fs)])
    assert val == stop and not (fit | val) & mine and not fit & val and fit | val | mine == numbers(sessions)
    assert np.allclose(f.thr, max(fit | val) * (1 + ev.TIE), rtol=1e-12) and (f.thr > max(fit | val)).all()
    assert not {r.id for r in f.held} & {*f.train, *f.val}
assert all(r.role in ("train", "val") for f in res.folds for r in f.held)

# --- pooled: every healthy step held out once (summed), the dev fault steps once (averaged over the folds); the runs
#     passed in are not touched
p = res.pooled.loc[cv.VARIANT]
assert p.FP + p.TN == sum(steps) and p.TP + p.FN == sum(int(r.fault.sum()) for r in dev)
assert not hasattr(sessions[0], "alarm")
# a held-out session numbered above all the fit ones is a false alarm: here the highest numbered ones
assert p.FP > 0 and res.table.groupby("fold").FP.first().gt(0).sum() >= 1
assert p["faults found %"] == 100  # the dev runs (30+) are above every threshold

# --- an idle service scores a constant: a rounding error above it is not an alarm, a real change is
idle = [SimpleNamespace(on=np.ones(5, bool), score=np.full((5, 1), 0.0123, np.float32))]
thr = ev.healthy_max(idle, "score")
r = SimpleNamespace(score=np.array([[0.0123 * (1 + 1e-6)], [0.02]]), restart=np.zeros((2, 1), bool), absent=np.zeros((2, 1), bool))
r.score1 = r.score
ev.set_alarms([r], thr, thr)
assert r.alarm["model"][:, 0].tolist() == [False, True]

# --- a spike: one step above SPIKE_K times the single-step maximum alarms at once; one below it waits for the second step
one = np.ones(1)
r = SimpleNamespace(score1=np.array([[0], [1.01], [0], [0.99], [0.99], [0]]) * ev.SPIKE_K, restart=np.zeros((6, 1), bool),
                    absent=np.zeros((6, 1), bool))
r.score = ev.persist(r.score1)
ev.set_alarms([r], one, one)
assert r.alarm["model"][:, 0].tolist() == [False, True, False, False, True, False]

# --- the ranking is read RANK_STEPS = 2 steps into the alarm: the faulty service a (target) leads only at the next step,
#     b alarms first; a rule met at the next step ranks first; RANK_STEPS = 1 ranks at the alarm step
norm, no = np.array([[0.5, 2.0], [9.0, 3.0], [0.0, 0.0]]), np.zeros((3, 2), bool)
r = SimpleNamespace(id="fault-dev/r1", fold="dev", scenario="x", targets=[0], services=["a", "b"], t=np.arange(3) * 30.0,
                    t_inject=-1.0, fault=np.ones(3, bool), norm=norm, rule={v: no for v in ev.VARIANTS},
                    alarm={v: norm > 1 for v in ev.VARIANTS}, restart=no, absent=no)
assert ev.RANK_STEPS == 2 and list(ev.ranked_at(r, "model", 0)) == [0, 1] and ev.fault_row(r)[f"{cv.VARIANT} top@1"] == 1
assert list(ev.ranked_at(r, "model", 2)) == [0, 1]  # the window stops at the end of the run
restart = no.copy()
restart[1, 1] = True
assert list(ev.ranked_at(SimpleNamespace(norm=norm, rule={"model": restart}), "model", 0)) == [1, 0]
ev.RANK_STEPS = 1
assert list(ev.ranked_at(r, "model", 0)) == [1, 0] and ev.fault_row(r)[f"{cv.VARIANT} top@1"] == 0
ev.RANK_STEPS = 2

# --- what a trial keeps gives the pooled figures back
o = cv.outcome(res)
f = cv.figures(o["FP"], o["TN"], o["faults"])
assert all(abs(f[c] - p[c]) < 1e-3 for c in ("F1", "precision", "recall", "healthy in alarm %", "faults found %", "top@1 %", "top@3 %"))

# --- the rule: F1 within TOLERANCE of the best top@3; the reference stays for a gain within the noise
T = lambda **rows: cv.pd.DataFrame(rows, index=["F1", "top@3 %"]).T
assert cv.best(T(a=(0.9, 60), b=(0.7, 78), c=(0.75, 76))).name == "c"
assert cv.decide(T(ref=(0.70, 75), b=(0.71, 77)), "ref") == "ref"  # both gains are noise
assert cv.decide(T(ref=(0.70, 75), b=(0.73, 75)), "ref") == "b" and cv.decide(T(ref=(0.70, 70), b=(0.69, 80)), "ref") == "b"
assert cv.decide(T(ref=(0.75, 70), b=(0.60, 80)), "ref") == "ref"  # wins one objective, loses the other
assert cv.decide(T(ref=(0.72, 55), b=(0.60, 83), c=(0.73, 68)), "ref") == "c"  # b does not hide c, better on both
df = T(ref=(0.72, 55), b=(0.60, 83), c=(0.73, 68), d=(0.71, 54)).assign(reference=[True, False, False, False])
assert cv.candidates(df, 3) == ["ref", "c", "d"]

# --- leaving a scenario out: "lucky" is good only on scenario 4, so there it is not chosen, and the honest figures fall
fault = lambda s, x: {"run": s, "scenario": s, "steps": 30, "recall": x, "found": 1.0, "top@1": x, "top@3": x, "top@5": x}
outcomes = {"ref": {"FP": 1, "TN": 99, "faults": [fault(str(i), 0.5) for i in range(5)]},
            "lucky": {"FP": 1, "TN": 99, "faults": [fault(str(i), 1.0 if i == 4 else 0.5) for i in range(5)]}}
table, made = cv.leave_one_out(outcomes, "ref")
assert made["4"] == "ref" and made["0"] == "lucky"
assert table.loc["chosen", "top@3 %"] == 60 and table.loc["chosen, scenario left out", "top@3 %"] == 50 == table.loc["reference", "top@3 %"]

# --- every version has a whole space, with the defaults in it: the reference is the first trial
for name in [m for m in ev.MODELS if m != "stub"]:
    space, default = cv.space_of(name), ev.MODELS[name]().params
    assert all(cv.in_space(default[q], v) for q, v in space.items() if isinstance(v, (list, tuple))), name
assert not isinstance(cv.space_of("orcrist-AD")["D"], list) and not isinstance(cv.space_of("orcrist-AA")["INSTANCE_DROPOUT"], tuple)

# --- the search space: lists are choices, (lo, hi) ranges, (lo, hi, "log") log ranges, the rest fixed
space = {"VAR": [0.9, 0.95], "SD_FLOOR": (0.0, 0.3), "K": (2, 8), "LR": (1e-4, 1e-2, "log"), "MIN_SD": 1e-6}
t = optuna.trial.FixedTrial({"VAR": 0.95, "SD_FLOOR": 0.1, "K": 4, "LR": 1e-3})
assert cv.suggest(t, space) == {"VAR": 0.95, "SD_FLOOR": 0.1, "K": 4, "LR": 1e-3, "MIN_SD": 1e-6}
assert cv.in_space(0.95, [0.9, 0.95]) and cv.in_space(0.1, (0.0, 0.3)) and not cv.in_space(0.5, (0.0, 0.3))
print("ok")
