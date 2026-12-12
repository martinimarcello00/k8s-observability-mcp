# Run from the repo root: PYTHONPATH=. python tests/test_orcrist.py  (no cluster, no data needed; about a minute)
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from anomaly import inputs
from anomaly.models import evaluate as ev, orcrist
from anomaly.models.orcrist import model as om

rng = np.random.default_rng(0)
F = len(om.Orcrist.features)
names = ["frontend", "mongodb-geo", "memcached-rate"]
assert [om.service_type(s) for s in names] == ["service", "mongodb", "memcached"]


W, level = rng.normal(size=(2, F)), np.array([4.0, 1.0, 2.0])
NT = len(inputs.TRACE)


def traced(X):
    """X with the trace features: noise around 1, never a value on mongodb-geo, no_span_share always 0."""
    E = 1 + 0.02 * np.random.default_rng(1).normal(size=(*X.shape[:2], NT))
    E[:, :, -1], E[:, 1] = 0, np.nan
    return np.concatenate([X, E], 2)


def runs(T):
    """3 services whose features follow 2 shared factors (the load), each with its own level and scale; the last
    feature of mongodb-geo is flat."""
    f = rng.normal(size=(T, 2))
    X = np.stack([level[i] + (i + 1) * 0.3 * f @ W + 0.05 * rng.normal(size=(T, F)) for i in range(3)], 1)
    X[:, 1, F - 1] = 0.5
    return X


X, V = runs(3000), runs(600)
TMP = tempfile.mkdtemp()
sizes = {}
for version in [v for v in orcrist.VERSIONS if not orcrist.VERSIONS[v].get("traces")]:
    m = om.Orcrist(version, MAX_EPOCHS=120).fit([X], [V], names)
    assert not m.cols[1, F - 1] and m.cols[0].all()  # the flat cell is left out
    assert m.card(names)["mongodb-geo"]["left_out"] == [m.features[F - 1]]

    # a healthy step scores low and is reconstructed; a feature pushed up scores high, on that feature, deterministically
    y = V[:6].copy()
    y[3:5, 0, 4] += 6 * V[:, 0, 4].std()
    r2, expected = m.score(y)
    healthy = m.score(V)[0][:, 0].sum(1).max()
    assert r2[3, 0].sum() > 3 * healthy, (version, r2[3, 0].sum(), healthy)
    assert np.argmax(r2[3, 0]) == 4 and np.array_equal(r2, m.score(y)[0])
    assert np.isnan(expected[0, 1, F - 1]) and r2[:, 1, F - 1].sum() == 0
    sd, kl = m.spread(y)
    assert (sd[:, 0] > 0).all() and np.isnan(sd[0, 1, F - 1]) and (kl >= 0).all() and kl.shape == (6, 3)

    # the localization names the feature, its direction and a normal range that holds the expected value
    r = SimpleNamespace(P=y, lagP=np.zeros(y.shape[1:], int), r2=r2, expected=expected, sd=sd)
    top = ev.why(r, 3, 0, list(m.features))[0]
    assert top["feature"] == m.features[4] and top["direction"] == "up"
    assert top["normal"][0] <= top["expected"] <= top["normal"][1] < top["observed"]
    # saved and loaded, it scores the same and keeps its thresholds, persistent and single step
    m.save(Path(TMP, "model.pt"), names, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    l, svc, thr = om.load(Path(TMP, "model.pt"))
    assert svc == names and thr.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] and np.array_equal(l.score(y)[0], r2)
    assert l.card(names) == m.card(names)
    sizes[version] = m.params["parameters"]
    print(version, m.params["best_epoch"], m.params["parameters"], round(float(r2[3, 0].sum() / healthy), 1))

# --- AC-TM: the trace features are observed too; one that is always 0 when healthy stays and scores when it moves, a node
#     without traces keeps its metrics only; saved and loaded it scores the same
m = om.Orcrist("AC-TM", MAX_EPOCHS=60).fit([traced(X)], [traced(V)], names)
assert m.features == om.Orcrist.features + inputs.TRACE and om.Orcrist("AC").features == om.Orcrist.features
assert m.cols[0].all() and m.cols[2].all() and not m.cols[1, F:].any() and m.cols[1, :F - 1].all()
y = traced(V)[:6]
y[3:5, 0, -1] = np.log1p(80)  # 80 % of the calls without a span
r2 = m.score(y)[0]
healthy = m.score(traced(V))[0][:, 0].sum(1).max()
assert np.argmax(r2[3, 0]) == F + NT - 1 and r2[3, 0].sum() > 3 * healthy
assert r2[3, 0, :-1].sum() < healthy  # clip: the blame stays on the feature that moved, not on the healthy ones
m.save(Path(TMP, "tm.pt"), names)
assert np.array_equal(om.load(Path(TMP, "tm.pt"))[0].score(y)[0], r2)

# --- hel, the HELVAE fusion: with one expert, that expert; two equal experts, the same Gaussian (S = 1); the plan's example,
#     metrics 1.5 +- 0.3 and traces 0.5 +- 0.2, disagree: a wide z between them, 0.98 +- 0.54, S 0.14
t = om.torch
mu, lv, one = t.randn(5, 4), t.randn(5, 4), t.ones(5, 2, dtype=t.bool)
for a, ref in ([True, False], (mu, lv)), ([False, True], (mu + 3, lv - 1)):
    z, l, _ = om.hel(mu, lv, mu + 3, lv - 1, t.tensor([a] * 5))
    assert t.allclose(z, ref[0], atol=1e-5) and t.allclose(l, ref[1], atol=1e-5)
z, l, S = om.hel(mu, lv, mu, lv, one)
assert t.allclose(z, mu, atol=1e-5) and t.allclose(l, lv, atol=1e-5) and t.allclose(S, t.ones(5))
z, l, S = om.hel(t.tensor([[1.5]]), t.tensor([[math.log(0.09)]]), t.tensor([[0.5]]), t.tensor([[math.log(0.04)]]), one[:1])
assert [round(float(v), 2) for v in (z, (l / 2).exp(), S)] == [0.98, 0.54, 0.14]
# --- poe: the precisions add up; an absent expert drops out, so without the traces it is the metrics times the prior;
#     the plan's example with the prior 0 +- 1: 0.79 +- 0.16, led by the confident traces
z, l = om.poe(t.stack([mu, mu + 3, 0 * mu]), t.stack([lv, lv - 1, 0 * lv]), t.tensor([[1.0] * 5, [0.0] * 5, [1.0] * 5]))
p = (-lv).exp() + 1
assert t.allclose(z, mu * (-lv).exp() / p, atol=1e-5) and t.allclose(l, -p.log(), atol=1e-5)
z, l = om.poe(t.tensor([[[1.5]], [[0.5]], [[0.0]]]), t.tensor([[[math.log(0.09)]], [[math.log(0.04)]], [[0.0]]]), t.ones(3, 1))
assert [round(float(v), 2) for v in (z, (l / 2).exp())] == [0.79, 0.16]

# --- AC-TM-HEL and AC-TM-PoE: an encoder for the metrics and one for the traces; each finds the trace feature that moved,
#     keeps the blame there, and mongodb-geo, without traces, has no traces' expert, hence no disagreement; saved and
#     loaded, the same
for version in ("AC-TM-HEL", "AC-TM-PoE"):
    m = om.Orcrist(version, MAX_EPOCHS=60).fit([traced(X)], [traced(V)], names)
    assert m.features == om.Orcrist("AC-TM").features and hasattr(m.net, "enc_t") and m.params["MODALITY_DROPOUT"] == 0.2
    r2 = m.score(y)[0]
    healthy = m.score(traced(V))[0][:, 0].sum(1).max()
    assert np.argmax(r2[3, 0]) == F + NT - 1 and r2[3, 0].sum() > 3 * healthy and r2[3, 0, :-1].sum() < healthy, version
    d = m.disagreement(y)
    assert d.shape == (6, 3) and np.isnan(d[:, 1]).all() and ((d[:, [0, 2]] >= 0) & (d[:, [0, 2]] <= 1)).all()
    assert np.nanmean(d[3:5, 0]) > np.nanmean(d[:3, 0]), version  # the traces moved, the metrics did not: they disagree
    m.save(Path(TMP, "fused.pt"), names)
    l = om.load(Path(TMP, "fused.pt"))[0]
    assert np.array_equal(l.score(y)[0], r2) and np.array_equal(l.disagreement(y), d, equal_nan=True)
    print(version, m.params["best_epoch"], m.params["parameters"], round(float(r2[3, 0].sum() / healthy), 1), d[3, 0].round(2))

# --- every parameter is per instance: other sizes, depth, KL weight and weight decay train; the history has one row per
#     epoch and the callback sees each; an unknown parameter is refused
rows = []
m = om.Orcrist("AC", MAX_EPOCHS=30, K=2, H=16, LAYERS=3, BETA=0.5, WEIGHT_DECAY=1e-4, KL_WARMUP=5, PATIENCE=5)
m.on_epoch = rows.append
m.fit([X], [V], names)
assert len(m.history) == len(rows) == m.params["epochs"] and rows[-1]["beta"] == 0.5
assert m.latent(V[:3])[0].shape == (3, 3, 2) and m.params["parameters"] != sizes["AC"]
try:
    om.Orcrist("AA", LAYER=3)
    raise AssertionError("an unknown parameter was accepted")
except ValueError:
    pass
# --- dropout and the norms train, are off when scoring, and are saved
for hp in ({"DROPOUT": 0.2, "NORM": "layer"}, {"NORM": "batch", "WEIGHT_DECAY": 1e-2}):
    m = om.Orcrist("AC", MAX_EPOCHS=15, **hp).fit([X], [V], names)
    r2 = m.score(V)[0]
    assert np.array_equal(r2, m.score(V)[0]) and np.allclose(r2[:5], m.score(V[:5])[0], rtol=1e-3)  # a step alone or with others
    m.save(Path(TMP, "n.pt"), names)
    assert np.array_equal(om.load(Path(TMP, "n.pt"))[0].score(V)[0], r2)

# --- the ensemble: the mean of the networks of its seeds, each equal to the one trained alone; saved and loaded, the same
e = ev.MODELS["orcrist-AC"](SEEDS=[3, 4], MAX_EPOCHS=15).fit([X], [V], names)
alone = [om.Orcrist("AC", SEED=s, MAX_EPOCHS=15).fit([X], [V], names) for s in (3, 4)]
assert np.allclose(e.score(V)[0], np.mean([m.score(V)[0] for m in alone], 0)) and e.params["SEEDS"] == [3, 4]
sd, kl = e.spread(V)
assert (sd[:, 0] >= np.sqrt(np.mean([m.spread(V)[0][:, 0] ** 2 for m in alone], 0)) - 1e-6).all() and kl.shape == V.shape[:2]
e.save(Path(TMP, "e.pt"), names, [1.0, 2.0, 3.0])
l, svc, thr = om.load(Path(TMP, "e.pt"))
assert type(l) is om.Ensemble and np.array_equal(l.score(V)[0], e.score(V)[0]) and l.params == e.params and list(thr) == [1.0, 2.0, 3.0]

# --- device: the default is the GPU when there is one; the same seed on the same device gives the same model; CPU and
#     GPU train the same network (same outputs and parameters, numbers close but not equal)
assert om.Orcrist("AA").params["DEVICE"] == ("cuda" if om.torch.cuda.is_available() else "cpu")
for dev in ["cpu"] + (["cuda"] if om.torch.cuda.is_available() else []):
    a, b = (om.Orcrist("AB", MAX_EPOCHS=15, DEVICE=dev).fit([X], [V], names) for _ in range(2))
    assert a.params["val_curve"] == b.params["val_curve"] and np.array_equal(a.score(V)[0], b.score(V)[0]), dev
    assert next(a.net.parameters()).device.type == dev and a.score(V)[0].dtype == np.float32
    print(dev, a.params["val_loss"], a.params["seconds"])

print("ok")
