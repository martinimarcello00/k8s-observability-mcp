"""Experiment 2 training sets: python tests/test_load240.py"""
from anomaly.models import evaluate as ev
from anomaly.models.load240 import ORDERS, training_sets

for app, n in (("hotel", 10), ("social", 9)):
    sets = training_sets(app)
    assert len(sets) == n, (app, list(sets))
    assert list(sets)[0] == "k6-ABC" and len(sets["k6-ABC"][1]) == len(ev.MODELS)
    for name, (spec, models) in sets.items():
        k = int(name[1])
        assert len(ev.train_reps(app, spec) - set(ev.TRAIN_GROUPS[app]["base"])) == k, (name, spec)
        assert all(ev.train_reps(app, spec) - set(ev.TRAIN_GROUPS[app]["base"]) == set(ORDERS[app][o][:k]) for o in name[3:])
assert training_sets("social")["k2-AB"][0] == "base+load240[32,33]" and "k2-C" in training_sets("social")
print("ok")
