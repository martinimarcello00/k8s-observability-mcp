"""Data for the fault viewer: per dev fault run, what the model saw on every node and every call edge, step by step.

    PYTHONPATH=. python -m anomaly.explain orcrist-AC-TM hotel social [--data <build.DATASET>/built] [--out results/explain]
    python -m http.server -d results/explain    # then open http://localhost:8000

Dev only: evaluate.load(test=False) never reads the test. The frozen model of anomaly/models/train.py
(results/<model>-B0/<app>/model.pt, with its thresholds) scores the dev faults with evaluate's protocol: degree, spike,
rules, the alarm of the last variant, the ranking over RANK_STEPS steps.

Nodes: degree (score / threshold, above 1 in alarm), alarm, rule, the area of the signal that weighs most (AREA, or
"ciclo di vita" when a rule holds), the features behind each step with degree >= 0.5 (evaluate.why) and their series.
Edges: the datagraph's, plus the calls seen in the traces only. Per step, calls per second and the median network delay
of the call (the caller's time minus the callee's; the whole call for a database or cache, as typed.time_features
measures it before splitting it between the two ends). Their normal range comes from the loaded steps of the val
sessions: an edge is out of it (degree above 1) when its delay is above the val's 99.5th percentile or its calls fall
below the val's 0.5th percentile.

Written to OUT: <app>/<run>.json per dev run, <app>/edges_normal.json (the cached range), index.json, and index.html
(a copy of anomaly/explain.html, the viewer).
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from anomaly import build, inputs, typed
from anomaly.models import evaluate as ev

AREA = {"cpu_user": "calcolo", "cpu_system": "calcolo", "threads": "calcolo",
        "mem_working_set": "memoria", "mem_rss": "memoria", "mem_cache": "memoria",
        "rx_bytes": "rete", "tx_bytes": "rete", "rx_packets": "rete", "tx_packets": "rete",
        "net_p50_ms": "rete", "net_p95_ms": "rete",
        "rps": "applicativo", "calls_in": "applicativo", "calls_per_request": "applicativo",
        "self_p50_ms": "applicativo", "self_p95_ms": "applicativo", "no_span_share": "applicativo"}
AREAS = ["calcolo", "memoria", "rete", "applicativo", "ciclo di vita"]
FAMILY = [("stress_cpu", "calcolo"), ("mem_stress", "memoria"), ("net_", "rete"), ("io_", "disco"),
          ("pod_", "ciclo di vita"), ("", "applicativo")]  # first prefix that matches; misconfigs and the rest last
SPAN_COLS = ["trace", "span", "parent", "start_us", "duration_us", "service", "kind", "callee", "datastore"]
LAT_Q, CALLS_Q = 0.995, 0.005
SHOW = 0.5  # a node's features are kept from this degree up


def family(scenario):
    return next(a for p, a in FAMILY if scenario.startswith(p))


def edge_series(spans, grid, step, sampling, gaps=(), min_spans=typed.MIN_SPANS):
    """{(caller, callee): (calls [T], p50 [T])}: calls per second (0 in a step the traces cover without that call) and
    the median network delay in ms (NaN under min_spans calls); NaN everywhere in the trace gaps."""
    key = lambda other: pd.util.hash_array((spans.trace + other).to_numpy(object))
    sp = spans.assign(id=key(spans.span), up=key(spans.parent))
    answer = sp.loc[sp.parent != ""].sort_values("start_us").drop_duplicates("up").set_index("up").duration_us
    calls = typed._on_grid(sp[(sp.kind == "client") & (sp.callee != "") & (sp.callee != sp.service)], grid, step)
    net = ((calls.duration_us - calls.id.map(answer).where(calls.datastore.astype(str) != "True", 0)) / 1000).clip(lower=0)
    g = net.groupby([calls.service, calls.callee, calls.t])
    n, p50 = g.size(), g.median().where(g.size() >= min_spans)
    covered = (grid - step >= spans.start_us.min() / 1e6) & (grid <= spans.start_us.max() / 1e6) & ~np.isin(grid, list(gaps))
    out = {}
    for e in n.index.droplevel(2).unique():
        c = n.loc[e].reindex(grid).fillna(0).to_numpy(float) / step / sampling
        out[e] = (np.where(covered, c, np.nan), np.where(covered, p50.loc[e].reindex(grid).to_numpy(float), np.nan))
    return out


def run_edges(path, labels, grid):
    spans = pd.read_csv(f"{path}.spans.csv.gz", keep_default_na=False, usecols=SPAN_COLS,
                        dtype={c: str for c in ("trace", "span", "parent", "callee")})
    gaps = (labels.get("V5_traces") or [None, {}])[1].get("trace_gaps") or ()
    return edge_series(spans, grid, labels["step"], labels["trace_sampling"], gaps)


def edges_normal(val, data, app, cache):
    """{(caller, callee): [p50 high, calls low]} (None when the val has no value) over the loaded steps of the val sessions, cached in `cache`."""
    if cache.exists():
        return {tuple(k.split(" -> ")): v for k, v in json.loads(cache.read_text()).items()}
    lat, calls = {}, {}
    for r in val:
        p = Path(data, app, "clean", r.id.split("/")[-1])
        for e, (c, l) in run_edges(p, json.loads(p.with_suffix(".json").read_text()), r.t).items():
            calls.setdefault(e, []).append(c[r.on])
            lat.setdefault(e, []).append(l[r.on])
    q = lambda a, x: float(np.nanquantile(a, x)) if np.isfinite(a).any() else None
    out = {e: [q(np.concatenate(lat[e]), LAT_Q), q(np.concatenate(calls[e]), CALLS_Q)] for e in calls}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({" -> ".join(e): v for e, v in out.items()}, indent=0))
    return out


def edge_degree(calls, p50, normal):
    """[T]: the larger of p50 / its normal high and calls low / calls (a drop no val step had), capped at 99."""
    hi, lo = normal or (None, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        lat = p50 / hi if hi else np.full_like(p50, np.nan)
        drop = lo / calls if lo else np.full_like(calls, np.nan)
    return np.minimum(np.fmax(lat, drop), 99)


def outcome(r, v=ev.VARIANTS[-1]):
    """First alarm after the injection, the ranking read over RANK_STEPS from it, the target's place and the class:
    OK first; B 2nd-3rd and in alarm; C in alarm, lower; D never in alarm while others are; E no alarm."""
    first = ev.starts(r.alarm[v]).any(1) & r.fault
    if not first.any():
        return {"class": "E", "found": False}
    k = int(first.argmax())
    order, w = ev.ranked_at(r, v, k).tolist(), slice(k, k + ev.RANK_STEPS)
    pos = min(order.index(i) for i in r.targets) + 1
    hit = bool((r.alarm[v][:, r.targets].any(1) & r.fault).any())
    return {"class": "OK" if pos == 1 else "B" if pos <= 3 and hit else "C" if hit else "D", "found": True,
            "step": k, "minutes": round((r.t[k] - r.t_inject) / 60, 2), "target_rank": pos,
            "ranking": [{"service": r.services[i], "degree": g3(r.norm[w, i].max()), "rules": ev.tags(r, w, i).split()}
                        for i in order[:5]]}


def g3(v):
    return float(f"{v:.3g}") if np.isfinite(v) else None


def lst(a):
    return [g3(x) for x in np.asarray(a, float)]


def run_json(r, features, graph, edges, normal, labels):
    v = ev.VARIANTS[-1]
    S, T = r.services, len(r.t)
    fi = [[features.index(f) for f in features if AREA[f] == a] for a in AREAS[:-1]]
    share = np.stack([r.r2[:, :, j].sum(2) for j in fi], 2)
    area = np.where(r.rule[v], len(AREAS) - 1, share.argmax(2))
    shown = (r.norm >= SHOW) | r.alarm[v]
    why, series = {}, {}
    for k, i in zip(*np.where(shown)):
        rows = ev.why(r, k, i, features)
        why.setdefault(str(k), {})[S[i]] = rows
        for row in rows:
            series.setdefault(S[i], set()).add(row["feature"])
    ser = {}
    for s, fs in series.items():
        i = S.index(s)
        for f in fs:
            j, w = features.index(f), r.lagP[i, features.index(f)]
            d = {"observed": lst(inputs.to_units(r.P[:, i, j], f, w)), "expected": lst(inputs.to_units(r.expected[:, i, j], f, w)),
                 "unit": inputs.unit(f, w)}
            if r.sd is not None:
                d["low"], d["high"] = (lst(inputs.to_units(r.expected[:, i, j] + n * r.sd[:, i, j], f, w)) for n in (-2, 2))
            ser.setdefault(s, {})[f] = d
    nodes = [{"name": n, "type": t} for n, t in build.datagraph_nodes(graph)]
    known = {(a, b): rel for a, rel, b in build.datagraph_edges(graph)}
    es = []
    for e in list(known) + [e for e in edges if e not in known]:
        c, l = edges.get(e, (np.full(T, np.nan), np.full(T, np.nan)))
        es.append({"source": e[0], "target": e[1], "rel": known.get(e, "TRACE"), "calls": lst(c), "p50": lst(l),
                   "normal": normal.get(e), "degree": lst(edge_degree(c, l, normal.get(e)))})
    return {"app": labels["app_scenario"], "run": r.id, "scenario": r.scenario, "family": family(r.scenario),
            "fault_type": labels["fault_type"], "targets": [S[i] for i in r.targets],
            "minutes": lst((r.t - r.t_inject) / 60), "fault": r.fault.tolist(), "on": r.on.tolist(),
            "services": S, "areas": AREAS, "nodes": nodes, "edges": es,
            "degree": [lst(r.norm[:, i]) for i in range(len(S))],
            "alarm": r.alarm[v].T.astype(int).tolist(),
            "rule": [["".join(n[0] for n, h in (("restart", r.restart[k, i]), ("absent", r.absent[k, i])) if h)
                      for k in range(T)] for i in range(len(S))],
            "area": area.T.tolist(), "why": why, "series": ser, "outcome": outcome(r)}


def export(name, app, data, out):
    from anomaly.models.orcrist.model import load as load_net
    runs = ev.load(app, data, test=False)
    model, services, thr = load_net(ev.REPO / "results" / f"{name}-B0" / app / "model.pt")
    assert services == runs[0].services, "the model was trained on other services"
    dev, val = [r for r in runs if r.role == "fault-dev" and r.targets], [r for r in runs if r.role == "val"]
    ev.score_runs(model, dev)
    ev.set_alarms(dev, *thr)
    graph = ev.REPO / "service-graph" / build.DATAGRAPH[json.loads(Path(data, app, "dev", f"{dev[0].id.split('/')[-1]}.json").read_text())["app_scenario"]]
    normal = edges_normal(val, data, app, Path(out, app, "edges_normal.json"))
    index = []
    for r in dev:
        p = Path(data, app, "dev", r.id.split("/")[-1])
        labels = json.loads(p.with_suffix(".json").read_text())
        j = run_json(r, list(model.features), graph, run_edges(p, labels, r.t), normal, labels)
        j["model"] = name
        f = Path(out, app, f"{p.name}.json")
        f.write_text(json.dumps(j, separators=(",", ":")))
        o = j["outcome"]
        index.append({"app": app, "file": f"{app}/{f.name}", "run": p.name, "scenario": r.scenario, "family": j["family"],
                      "fault_type": j["fault_type"], "targets": j["targets"], "class": o["class"],
                      "minutes": o.get("minutes"), "target_rank": o.get("target_rank")})
        print(f"{app} {p.name}: {o['class']}", flush=True)
    return index


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("apps", nargs="+", choices=("hotel", "social"))
    p.add_argument("--data", type=Path, default=build.DATASET / "built")
    p.add_argument("--out", type=Path, default=ev.REPO / "results" / "explain")
    a = p.parse_args(argv)
    for app in a.apps:
        Path(a.out, app).mkdir(parents=True, exist_ok=True)
    old = Path(a.out, "index.json")
    index = [x for x in (json.loads(old.read_text())["runs"] if old.exists() else []) if x["app"] not in a.apps]
    for app in a.apps:
        index += export(a.model, app, a.data, a.out)
    old.write_text(json.dumps({"model": a.model, "runs": index}, indent=0))
    shutil.copy(Path(__file__).with_name("explain.html"), Path(a.out, "index.html"))


if __name__ == "__main__":
    main()
