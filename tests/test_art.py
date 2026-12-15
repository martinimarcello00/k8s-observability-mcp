# Run from the repo root: PYTHONPATH=. python tests/test_art.py  (no cluster, no data needed)
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from anomaly.models import art, evaluate as ev

rng = np.random.default_rng(0)
C = len(art.ART.features)

# --- windows: STEPS + 1 steps in a row, none outside on
on = np.ones(14, bool)
on[7] = False
assert art.windows(on).tolist() == [list(range(k, k + 6)) for k in (0, 1, 8)]

# --- the graph: callee <- caller, and each service with itself
hotel = list(art.build.datagraph_services(ev.REPO / "service-graph" / art.build.DATAGRAPH["Hotel Reservation"]))
A = art.graph("hotel", hotel)
assert A[hotel.index("geo"), hotel.index("search")] == 1 and A[hotel.index("search"), hotel.index("geo")] == 0
assert A[hotel.index("mongodb-geo"), hotel.index("geo")] == 1 and (np.diag(A) == 1).all() and A.sum() == 17 + 16

# --- the network, with an odd number of services: alone, a window gives the same prediction whatever the batch holds,
# in both versions; together, only the fixed one does (the defect of the released code)
A3 = np.eye(3) + np.eye(3, k=1)
x = torch.randn(8, art.STEPS, 3, C)
for version, depends in (("fixed", False), ("released", True)):
    torch.manual_seed(0)
    net = art.Net(A3, C, version == "released").eval()
    with torch.no_grad():
        assert net(x).shape == (8, 3, C) and torch.allclose(net(x)[:1], net(x[:1]), atol=1e-6)
        assert torch.allclose(net(x, together=True)[:1], net(x[:1], together=True), atol=1e-6) is not depends
    assert net.g2.weight.requires_grad is not depends

# --- training: the released version leaves the second graph layer as it was, the fixed one moves it; the loss goes down
Z = np.sin(np.arange(60) / 3)[:, None, None] * np.ones((60, 3, C))
w = art.windows(np.ones(60, bool))
for version in art.VERSIONS:
    torch.manual_seed(7)
    before = art.Net(A3, C, version == "released").g2.weight.clone()
    torch.manual_seed(7)
    state, how = art.train_net(Z, w, A3, version == "released", 7, epochs=3)
    assert torch.equal(state["g2.weight"], before) is (version == "released")
    assert how["epochs"] == 3 and how["loss"][-1] < how["loss"][0]

# --- deviations: the system's is the sum of the T_VALUE largest services; the service that deviates on the channel that
# dominates the system ranks first, also when another one deviates a little everywhere
r2 = np.full((4, 5, C), 0.01)
r2[:, 2, 3], r2[:, 1] = 50, 0.5
s = art.system(r2)
assert s.shape == (4, C) and np.isclose(s[0, 3], 50 + 0.5 + 0.01) and np.isclose(s[0, 0], 0.01 + 0.5 + 0.01)
assert art.similarity(r2).argmax() == 2
assert (art.similarity(np.zeros((2, 5, C))) == 0).all()  # nothing deviates: no division by zero

# --- their threshold: the exponential tail above the 95th percentile, read below it as q is larger than the tail
v = rng.exponential(10, 5000)
t = np.sort(v)[4750]
assert np.isclose(art.tail_threshold(v), t - (v[v > t] - t).mean() * math.log(500 / 249)) and art.tail_threshold(v) < t

# --- one model on synthetic runs: healthy ones and a fault, through the protocol
mu, scale, cells = np.zeros((3, C)), np.ones((3, C)), np.ones((3, C), bool)
cells[0, 0] = False
nets = [art.train_net(Z, w, A3, False, s, epochs=2)[0] for s in (0, 1)]
model = art.ART({"version": "fixed", "nets": nets, "mu": torch.as_tensor(mu), "scale": torch.as_tensor(scale), "cells": torch.as_tensor(cells)})


def run(role, T=40, fault=None):
    X = 0.1 * rng.normal(size=(T, 3, len(ev.inputs.B0 + ev.inputs.TRACE)))
    X[:, :, ev.inputs.B0.index("restarts")] = 0
    f = np.zeros(T, bool)
    if fault:
        f[fault:] = True
        X[fault:, 1] += 8 * (np.arange(X.shape[2]) == ev.inputs.B0.index("cpu_user"))
    return SimpleNamespace(id=f"{role}/{T}", role=role, source=role, scenario="s", X=X, lag=np.zeros(X.shape[1:], int), t=30 * np.arange(T),
                           on=np.arange(T) >= 10, fault=f, healthy=~f & (np.arange(T) >= 10) if role != "train" else np.zeros(T, bool),
                           absent=np.zeros((T, 3), bool), t_inject=30 * (fault - 1) if fault else None)


runs = [run("train", 300), run("test", 80), run("fault-test", 40, 20)]
X = runs[1].X[:, :, ev.columns(model, runs)]
r2, expected = model.score(X)
assert (r2[:art.STEPS] == 0).all() and (r2[art.STEPS:] > 0).any() and np.isnan(expected[:art.STEPS]).all()
Y = X.copy()
Y[50:] = 9  # the future does not change the past
assert np.allclose(model.score(Y)[0][:50], r2[:50])
Y = X.copy()
Y[30, 0, 1], Y[:, 0, 0] = np.nan, 1e6  # a missing value is the mean, a cell out of the model is not read
assert np.isfinite(model.score(Y)[0]).all() and model.score(Y)[0].max() < 1e3
ev.score_runs(model, runs)
art.set_alarms(runs, runs[:1])
fault = runs[2]
assert not fault.alarm["model"][10:20].any() and fault.alarm["model"][20:].all() and art.first_alarm(fault, fault.alarm["model"]) == 20
assert art.similarity(fault.r2[20:22]).argmax() == 1
assert runs[1].alarm["authors"].mean() > runs[1].alarm["model"].mean()  # their threshold is the lower one
fault.absent[12, 0] = True
art.set_alarms(runs, runs[:1])
assert fault.alarm["rules"][12] and not fault.alarm["model"][12]

# --- detection: the confusion matrix per inference; an alarm of ours rebuilt from its episode; a fault never found
row = art.detection_row(fault, fault.alarm["model"], 20)
assert (row["TP"], row["FN"], row["FP"], row["TN"], row["found"], row["minutes"]) == (20, 0, 0, 10, 1, 0.5)
assert art.detection_row(fault, np.zeros(40, bool), None)["found"] == 0 and art.detection_row(runs[1], np.zeros(80, bool), None)["found"] is None
alarms = pd.DataFrame([(fault.id, 600, 1.0), (fault.id, 900, .5), ("other", 0, 9.0)], columns=["run", "start", "minutes"])
assert np.flatnonzero(art.ours_alarm(alarms, fault)).tolist() == [20, 21, 30]
df = pd.DataFrame([{"training": "base", "method": "m", "variant": "model", **d} for d in (row, art.detection_row(runs[1], np.arange(80) == 15, None))])
got = art.detection_summary(df).iloc[0]
assert got["precision"] == round(20 / 21, 3) and got["recall"] == 1 and got["healthy in alarm % test"] == round(100 / 70, 1) and got["faults found %"] == 100

print("art: ok")
