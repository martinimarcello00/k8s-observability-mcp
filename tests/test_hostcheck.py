import gzip
import json

import numpy as np

from anomaly import hostcheck as h

T, S = 200, 4


def run(scale=np.ones(S), seed=0, t0=1e9):
    """A clean session: cpu_user = 0.002 x rx_packets^0.9 x scale per service, with noise; 3 load mixes."""
    r = np.random.default_rng(seed)
    p = r.uniform(50, 500, (T, S))
    x = np.zeros((T, S, 2), np.float32)
    x[:, :, 0] = 2e-3 * p ** 0.9 * scale * np.exp(r.normal(0, 0.03, (T, S)))
    x[:, :, 1] = p
    t = t0 + 30 * np.arange(T)
    z = dict(x=x, t=t, rate=np.full(T, 100.0), mix=np.arange(T) % 3, services=np.array([f"s{i}" for i in range(S)]),
             features=np.array(["cpu_user", "rx_packets"]))
    return z, dict(kind="clean", fault_type="No fault", t_workload=t0, t_inject=t0)


def test_cost_moves_with_the_host_not_with_one_service():
    coef = h.fit([run(seed=s) for s in range(3)])
    idx, mean = h.cost(*run(seed=9), coef)
    assert abs(np.nanmedian(idx) - 1) < 0.03
    assert np.isnan(mean[:10]).all()  # the first 5 minutes are not read
    one = np.ones(S)
    one[0] = 3  # one service works 3x harder (a fault): the median over services does not move
    assert abs(np.nanmedian(h.cost(*run(one, seed=9), coef)[0]) - 1) < 0.05
    slow = h.cost(*run(np.full(S, 1.6), seed=9), coef)[1]  # every service 1.6x: the host
    assert np.nanmin(slow) > h.SLOW


def test_threshold_follows_the_configuration_and_mark(tmp_path):
    assert h.config(0)[0] == "qemu" and h.config(2e9)[0] == "xeon-6418h"
    meta = tmp_path / "meta.json"
    for slow, status in ((False, "valid"), (True, "invalid")):
        meta.write_text(json.dumps({"status": "valid", "reason": None}))
        h.mark(tmp_path, {"slow": slow, "suspect_min": 20.0 if slow else 3.0, "threshold": 0.975})
        m = json.loads(meta.read_text())
        assert m["status"] == status and m["V6_host"]["slow"] == slow
        assert (m["reason"] or "").startswith("V6") == slow


def test_a_busy_machine_is_suspect(tmp_path):
    """Steps 50-89 with 30 of 32 cores in use: suspect, though no service spends more CPU for its traffic."""
    z, lab = run(seed=9, t0=1.2e9)
    used = np.where((np.arange(T + 2) >= 51) & (np.arange(T + 2) < 91), 30.0, 1.0)  # cores, one value per 30 s interval
    t = lab["t_workload"] - 30 + 30 * np.arange(T + 2)
    series = [{"metric": {"instance": "n", "cpu": "0", "mode": m}, "values": [[a, str(b)] for a, b in zip(t, np.cumsum(30 * v))]}
              for m, v in (("user", used), ("idle", 32 - used))]
    (tmp_path / "prometheus").mkdir()
    with gzip.open(tmp_path / "prometheus" / "extra_node_cpu.json.gz", "wt") as f:
        json.dump(series, f)
    coef = h.fit([run(seed=s) for s in range(3)])
    ref = {a: {"services": list(z["services"]), "coef": coef.tolist()} for a in ("hotel", "social")}
    out, suspect = h.check_built(z, lab | {"app_scenario": "Social Network"}, tmp_path, ref)
    assert out["cost10_max"] < h.SLOW and 19 <= out["busy_min"] <= 21 and out["slow"]
    assert abs(int(suspect.sum()) - 40) <= 2 and suspect[55:85].all() and not suspect[:45].any()
