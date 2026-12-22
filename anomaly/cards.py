"""The informative graph given to the agents: the services Orcrist suspects, their neighbours in the datagraph and what
traces and logs say explicitly, for one snapshot (docs/sre_agent_orcrist_plan.md, section 5).

    g = graph(ranking, spans, logs, datagraph, t_alarm, t_snap, sampling)
    print(render(g))

It reads nothing after the snapshot and nothing about the injection, so the offline runs and the live cluster go through
the same code. Nothing here judges a service: the graph lists facts. Three windows:
- events (failed requests, new error lines): (t_alarm - LOOKBACK_S, t_snap], because an alarm may rest on two steps;
- numbers (traffic, latency, shares): the last STEP_S before the snapshot. Over the window of the events a fault that
  starts halfway through it is diluted: a median would still be the healthy one;
- normal: the BASE_S before the events, clipped to t_start (the load's start).

ranking: the services in Orcrist's order, the dicts of evaluate.localization_rows (service, degree, in_alarm, rules,
features); spans: typed.spans through typed.add_callees; logs: typed.logs.

Nodes, the union of (why each is in is kept in its `why`):
- the services in alarm among the first `top` of the ranking; with none in alarm, the first `top`;
- their neighbours in the datagraph, `hops` away, in both directions (errors and latency climb to the callers, load can go
  down to the callees);
- where the failed requests start (broken_points), from ORIGIN_SHARE of them;
- the services with new error lines, and the nodes those lines name: who logs is usually the caller, the message names
  the callee.
A service's one-line description comes from descriptions.json, next to the datagraph. MISSING_USES adds, for the agents
only, the stores a service uses that the datagraph leaves out.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from anomaly import build, typed

STEP_S = 30
LOOKBACK_S = 60  # two steps: a persistent alarm at t rests on the steps ending at t - 30 and t
BASE_S = 300
TOP = 3
TEMPLATES = 3  # error templates shown per service
ORIGIN_SHARE = 0.1  # a node is an origin when at least this share of the failed requests starts there
BAD = ("error", "fatal", "warning")
MASK = re.compile(r"0x[0-9a-f]+|[0-9a-f]{8,}|\d+", re.I)
# Services whose spans carry an error tag, seen in the dev faults: elsewhere "no error" in the spans says nothing
TAGS_ERRORS = {"frontend", "search", "nginx-thrift"}
SLOW_S = 1  # a request at the entry slower than this is slow: a fault on a small share of the requests leaves the p95 where it was
QUIET = 5  # neighbours without a signal shown on a line each; the rest by name only, so that a hub does not flood the text
RULES = {"restart": "a container restarted", "absent": "its metrics disappeared"}
# USES edges the datagraph lacks, from the DeathStarBench source (18/12). Only here: in the datagraph they would give a
# callee to calls the frozen model reads without one (typed.add_callees). Taken only where both nodes exist, so an app
# without them gets nothing, and like every edge shown only between two nodes of the graph.
MISSING_USES = [("user-mention-service", "USES", "user-memcached"), ("user-mention-service", "USES", "user-mongodb")]


def neighbours(edges):
    """{node: {its callers and callees}} of build.datagraph_edges."""
    out = {}
    for a, _, b in edges:
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def broken_points(spans):
    """typed.deepest_errors without trusting the error tags: in every trace with an error, the deepest spans that fail or
    are a call to a traced service nobody answered, with their origin. Social's C++ services never tag an error, so there the
    deepest tagged span is always the gateway's; a call without answer shows in the shape of the trace."""
    s = spans[spans.trace.isin(spans.trace[spans.error == 1].unique())]
    lonely = typed.unanswered_calls(s)
    broken = s[(s.error == 1) | s.index.isin(lonely.index[(lonely.callee != "") & ~lonely.datastore])]
    parent = dict(zip(zip(s.trace, s.span), s.parent))
    above = set()  # every ancestor of a broken span
    for t, p in zip(broken.trace, broken.parent):
        while p and (t, p) not in above:
            above.add((t, p))
            p = parent.get((t, p), "")
    deepest = broken[np.array([k not in above for k in zip(broken.trace, broken.span)], bool)]
    return deepest.assign(origin=deepest.callee.where((deepest.kind == "client") & (deepest.callee != ""), deepest.service))


def origins(spans, points=broken_points):
    """{node: share of the failed requests that start there}, largest first. points: broken_points, or the rule it was
    compared with on the dev faults (13/12), typed.deepest_errors: within one hop of the culprit in 11 and 7 runs."""
    if not (spans.error == 1).any():
        return {}
    d = points(spans)
    return (d.groupby("origin").trace.nunique() / d.trace.nunique()).sort_values(ascending=False).to_dict()


def named(message, service, nodes, edges):
    """The nodes an error line names: by name ('_' read as '-'), or the kind of store ('MongoDB', 'Redis') when `service`
    uses one of that kind. A name that is also a plain word (Hotel's user, rate) counts only as srv-<name> or <name>:<port>."""
    text = message.lower().replace("_", "-")
    hit = {n for n in nodes if re.search(rf"(?<![\w-]){n}(?![\w-])" if "-" in n else rf"\bsrv-{n}\b|(?<![\w.-]){n}:\d", text)}
    for kind in typed.STORES:
        used = [b for a, r, b in edges if a == service and r == "USES" and kind in b]
        if kind in text and len(used) == 1:
            hit.add(used[0])
    return hit - {service}


def new_errors(logs, t0, t1, nodes, edges):
    """{service: [{count, level, example, named}]}: the error lines written in (t0, t1] whose template (digits and hashes
    masked) the service had not written before t0, the most frequent first."""
    d = logs[logs.level.isin(BAD) & (logs["t"] <= t1)]
    d = d.assign(template=d.message.str.replace(MASK, "#", regex=True).str[:200])
    old = set(zip(d.service[d["t"] <= t0], d.template[d["t"] <= t0]))
    out = {}
    for (s, _), g in d[d["t"] > t0].groupby(["service", "template"]):
        if (s, g.template.iloc[0]) not in old:
            out.setdefault(s, []).append({"count": len(g), "level": g.level.iloc[0], "example": g.message.iloc[0][:200],
                                          "named": sorted(named(g.message.iloc[0], s, nodes, edges))})
    return {s: sorted(v, key=lambda e: -e["count"]) for s, v in out.items()}


def node_facts(spans, seconds, sampling):
    """Per service with spans of its own: requests served per second, their p95, the share slower than SLOW_S, the share of
    its traces where it tagged an error (on any span: Hotel's frontend tags the call that failed, not the request it serves)
    and where anyone did."""
    served = spans[(spans.kind == "server") | (spans.parent == "")]
    g = served.groupby("service")
    own = spans.groupby(["service", "trace"]).error.max()
    failed = spans.groupby("trace").error.max()
    through = pd.Series(failed.reindex(own.index.get_level_values("trace")).to_numpy(), own.index)
    return pd.DataFrame({"rps": g.size() / seconds / sampling, "p95_ms": g.duration_us.quantile(.95) / 1e3,
                         "slow": (served.duration_us >= SLOW_S * 1e6).groupby(served.service).mean(),
                         "errors": own.groupby("service").mean(), "failed": through.groupby("service").mean()}).reindex(list(g.groups))


def edge_facts(spans, seconds, sampling):
    """Per (caller, callee): calls per second, the share that failed (tagged on either side, or unanswered by a traced
    service), the share unanswered, and the median time spent between the two (the whole call for a store, never traced).
    A call lasts at most as long as its caller waits, as in api/jaeger_api.read_spans: Social's nginx closes the call span
    of a failed request up to seconds late. The model's trace features (typed.time_features) keep the spans as recorded."""
    c = spans[(spans.kind == "client") & (spans.callee != "") & (spans.callee != spans.service)]
    kids = (spans[spans.parent != ""].groupby(["trace", "parent"]).agg(answer=("duration_us", "first"), failed=("error", "max"))
            .rename_axis(["trace", "span"]))
    ends = (spans.assign(caller_end=spans.start_us + spans.duration_us).groupby(["trace", "span"]).caller_end.first()
            .rename_axis(["trace", "parent"]))
    c = c.join(kids, on=["trace", "span"]).join(ends, on=["trace", "parent"])
    waited = np.minimum(c.duration_us, c.caller_end.fillna(np.inf) - c.start_us).clip(lower=0)
    lost = c.answer.isna() & ~c.datastore
    c = c.assign(lost=lost, bad=lost | (c.error == 1) | (c.failed == 1),
                 net=(waited - c.answer.where(~c.datastore, 0)).clip(lower=0) / 1e3)
    g = c.groupby(["service", "callee"])
    return pd.DataFrame({"rps": g.size() / seconds / sampling, "failed": g.bad.mean(), "unanswered": g.lost.mean(), "net_ms": g.net.median()})


def both(facts, spans, t_start, t0, t1, sampling):
    """facts in the last step before t1 and, as <column>_normal, in (t_start, t0]; a row seen only in one has 0 traffic
    in the other. A request belongs to the window it starts in, whole: cut at the border, one that failed would look fine."""
    t = spans.groupby("trace").start_us.transform("min") / 1e6
    now = facts(spans[(t > t1 - STEP_S) & (t <= t1)], STEP_S, sampling)
    base = facts(spans[(t > t_start) & (t <= t0)], max(t0 - t_start, 1), sampling)
    out = now.join(base, how="outer", rsuffix="_normal")
    return out.fillna({"rps": 0, "rps_normal": 0})


def graph(ranking, spans, logs, datagraph, t_alarm, t_snap, sampling, t_start=0, top=TOP, hops=1):
    """The informative graph as a dict: snapshot, impact, nodes {name: facts, why}, edges [facts] between the nodes, all_calls
    [facts] with traffic anywhere. With no service in alarm
    (a snapshot someone asked for) t_alarm is the time of the request."""
    kinds, edges = dict(build.datagraph_nodes(datagraph)), build.datagraph_edges(datagraph)
    extra = [e for e in MISSING_USES if e[0] in kinds and e[2] in kinds]
    edges = list(edges) + extra
    about = Path(datagraph).parent / "descriptions.json"
    about = json.loads(about.read_text()) if about.exists() else {}
    near, t0 = neighbours(edges), t_alarm - LOOKBACK_S
    t_start = max(t_start, t0 - BASE_S)
    sec = spans.start_us / 1e6
    spans = spans[(sec > t_start) & (sec <= t_snap)]
    if extra:  # their calls, which typed.add_callees leaves without a callee
        store = {(a, typed.store_kind(b)): b for a, _, b in extra}
        pick = (spans.callee == "") & spans.datastore & spans.service.isin([a for a, _, _ in extra])
        callee = spans.callee.copy()
        callee[pick] = [store.get((s, typed.store_kind(o)), "") for s, o in zip(spans.service[pick], spans.operation[pick])]
        spans = spans.assign(callee=callee)
    evidence = spans[spans.start_us > t0 * 1e6]
    facts, calls = both(node_facts, spans, t_start, t0, t_snap, sampling), both(edge_facts, spans, t_start, t0, t_snap, sampling)
    called = {b for a, r, b in edges if r == "CALLS"}
    entries = [n for n in facts.index if n in kinds and n not in called]
    entry = max(entries, key=lambda n: facts.rps_normal[n], default=None)
    why = {}

    def add(node, reason):
        if node in kinds:
            why.setdefault(node, []).append(reason)

    rank = {r["service"]: (n, r) for n, r in enumerate(ranking, 1)}
    seeds = [r["service"] for r in ranking[:top] if r["in_alarm"]] or [r["service"] for r in ranking[:top]]
    for s in seeds:
        add(s, f"Orcrist #{rank[s][0]}")
    ring = seen = set(seeds)
    for _ in range(hops):
        step = {}
        for s in sorted(ring):
            for b in near.get(s, ()):
                if b not in seen:
                    step.setdefault(b, []).append(s)
        for b, via in step.items():
            add(b, "neighbour of " + ", ".join(via))
        ring = set(step)
        seen = seen | ring
    start = origins(evidence)
    for s, share in start.items():
        if share >= ORIGIN_SHARE:
            # at the entry it only says that the trace shows nothing deeper: Social's services never tag an error
            add(s, f"{share:.0%} of the failed requests " + ("show no failure below it" if s == entry else "start here"))
    errors = new_errors(logs, t0, t_snap, kinds, edges)
    for s, rows in errors.items():
        add(s, "new error lines")
        for n in sorted({n for e in rows for n in e["named"]}):
            add(n, f"named in the new error lines of {s}")

    row = lambda f, k: {c: None if pd.isna(v) else round(float(v), 4) for c, v in f.loc[k].items()} if k in f.index else None
    nodes = {}
    for s, reasons in why.items():
        n, r = rank.get(s, (None, {}))
        nodes[s] = {"kind": kinds[s], "description": about.get(s), "why": reasons, "rank": n, "degree": r.get("degree"),
                    "in_alarm": bool(r.get("in_alarm")), "since": r.get("since"),
                    "rules": r.get("rules", []), "features": r.get("features", []), "spans": row(facts, s),
                    "tags_errors": s in TAGS_ERRORS, "logs": errors.get(s, [])[:TEMPLATES]}
    links = [{"caller": a, "callee": b, "relation": r, "calls": row(calls, (a, b))} for a, r, b in edges if a in nodes and b in nodes]
    # every call with traffic in either window, for around: render shows only the calls between the nodes
    every = [{"caller": a, "callee": b, "relation": r, "calls": row(calls, (a, b))} for a, r, b in edges if (a, b) in calls.index]
    return {"t_alarm": t_alarm, "t_snap": t_snap, "t_normal": [t_start, t0], "alarm": any(r["in_alarm"] for r in ranking), "entry": entry, "impact": row(facts, entry) if entry else None,
            "origins": start, "nodes": nodes, "edges": links, "all_calls": every}


def around(g, service):
    """The part of a graph about one of its services: its node, the nodes it calls or is called by, the calls between them,
    and every call of its callers, also to services outside the graph. Whether only the calls to the service suffer or all
    of a caller's calls do tells which end is at fault. A snapshot from before all_calls gives the calls between the nodes."""
    near = {service} | {n for e in g["edges"] if service in (e["caller"], e["callee"]) for n in (e["caller"], e["callee"])}
    edges = [e for e in g["edges"] if e["caller"] in near and e["callee"] in near]
    every = g.get("all_calls", [])
    callers = {e["caller"] for e in every + edges if e["callee"] == service}
    seen = {(e["caller"], e["callee"]) for e in edges}
    edges += [e for e in every if (e["caller"] in callers or service in (e["caller"], e["callee"])) and (e["caller"], e["callee"]) not in seen]
    return g | {"nodes": {s: n for s, n in g["nodes"].items() if s in near}, "edges": edges}


# --- text for the agents

def num(v):
    return "?" if v is None else f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"


def utc(t):
    return pd.Timestamp(t, unit="s").strftime("%H:%M:%S")


def traffic(f, load):
    """Traffic against normal once the change of the load at the entry is taken out: 1.0x follows the load."""
    if not f or not f["rps_normal"]:
        return "no traffic before"
    return f"traffic {f['rps'] / f['rps_normal'] / load:.1f}x"


def p95(f):
    """The p95 of the requests a service served, against normal; with none served it says so."""
    was = "none served before" if f["p95_ms_normal"] is None else f"normal {num(f['p95_ms_normal'])} ms"
    return f"no requests served (p95 {was})" if f["p95_ms"] is None else f"p95 {num(f['p95_ms'])} ms ({was})"


def changed(f, load):
    """Whether an edge is worth a line: failures, or traffic or time between the two ends away from normal."""
    if not f:
        return False
    ratio = f["rps"] / f["rps_normal"] / load if f["rps_normal"] else 0
    slow = f["net_ms"] is not None and f["net_ms_normal"] is not None and f["net_ms"] > 2 * f["net_ms_normal"] + 0.5
    return (f["failed"] or 0) > 0.01 or not 0.7 < ratio < 1.5 or slow


def render(g):
    """The graph as text. One block per service with a signal, one line for those without (past QUIET, their names only);
    only the calls that moved, then the names of the others."""
    i = g["impact"]
    load = i["rps"] / i["rps_normal"] if i and i["rps_normal"] and i["rps"] else 1.0
    a, b = g["t_normal"]
    out = [f"SNAPSHOT {utc(g['t_snap'])} UTC | detector: " + (f"in alarm since {utc(g['t_alarm'])}" if g["alarm"] else "no alarm"),
           f"Values below: the last {STEP_S} s ({utc(g['t_snap'] - STEP_S)}-{utc(g['t_snap'])}) against normal ({utc(a)}-{utc(b)})",
           "Degree: a service's anomaly score divided by its alarm threshold, set on healthy runs (above 1: in alarm). It tells how abnormal the service is, not that it is the cause"]
    if i:
        slow = "" if i.get("slow") is None else f"requests over {SLOW_S} s {100 * i['slow']:.1f}% (normal {100 * (i.get('slow_normal') or 0):.1f}%), "
        out.append(f"IMPACT at {g['entry']}: failed requests {100 * (i['failed'] or 0):.1f}% (normal {100 * (i['failed_normal'] or 0):.1f}%), {p95(i)}, {slow}"
                   f"{num(i['rps'])} req/s (before {num(i['rps_normal'])} req/s). Traffic below is against normal, the change of this load taken out")
    quiet = []
    for s, n in g["nodes"].items():
        f, rules = n["spans"], [RULES.get(x, x) for x in n["rules"]]
        head = f"{s} [{n['kind'].lower()}; {'; '.join(n['why'])}]"
        if f:
            errors = ("errors not tagged in its spans" if not n["tags_errors"] else None if f["errors"] is None else  # None: nothing served
                      f"errors {100 * f['errors']:.1f}%" + ("" if f["errors_normal"] is None else f" (normal {100 * f['errors_normal']:.1f}%)"))
            golden = ", ".join(x for x in (traffic(f, load), p95(f), errors) if x)
        else:
            golden = "no spans of its own: see the calls it receives" if n["kind"] != "Service" else "no spans in the window"
        if not (n["in_alarm"] or n["logs"] or rules) and all(w.startswith("neighbour of") for w in n["why"]):
            quiet.append((n["degree"] or 0, s, f"- {head} degree {num(n['degree'])}, {golden}"))
            continue
        out.append(f"\n{head}")
        if n.get("description"):
            out.append(f"  {n['description']}")
        state = f"in alarm since {utc(n['since'])}" if n.get("since") else "in alarm" if n["in_alarm"] else "not in alarm"
        out.append(f"  detector: degree {num(n['degree'])} ({state})" + "".join(f", {x}" for x in rules))
        for x in n["features"]:
            normal = f", normal {num(x['normal'][0])}-{num(x['normal'][1])}" if "normal" in x else ""
            out.append(f"    {x['feature']} {num(x['observed'])} {x['unit']} (expected {num(x['expected'])}{normal}) {x['direction']}, {x['share']:.0%} of the score")
        out.append(f"  requests: {golden}")
        for e in n["logs"]:
            out.append(f"  new {e['level']} line x{e['count']}: {e['example']}")
    if quiet:
        quiet.sort(key=lambda q: -q[0])
        out += ["\nNO SIGNAL OF THEIR OWN", *(q[2] for q in quiet[:QUIET])]
        if len(quiet) > QUIET:
            out.append(f"- {len(quiet) - QUIET} more neighbours without a signal: " + ", ".join(q[1] for q in quiet[QUIET:]))
    pair = lambda e: f"{e['caller']} {'->' if e['relation'] == 'CALLS' else 'uses'} {e['callee']}"
    moved = [e for e in g["edges"] if changed(e["calls"], load)]
    if moved:
        out.append("\nCALLS THAT MOVED (caller -> callee; a service uses a database or cache)")
    for e in moved:
        c = e["calls"]
        if not c["rps"]:
            out.append(f"- {pair(e)}: no calls (normal {num(c['rps_normal'])} req/s)")
            continue
        took = "time between them" if e["relation"] == "CALLS" else "whole call"  # a database or cache is never traced
        was = "" if c["net_ms_normal"] is None else f" (normal {num(c['net_ms_normal'])} ms)"
        gap = "no call answered" if c["net_ms"] is None else f"{took} {num(c['net_ms'])} ms{was}"  # None: every call unanswered
        out.append(f"- {pair(e)}: {traffic(c, load)}, failed {100 * (c['failed'] or 0):.0f}%, unanswered {100 * (c['unanswered'] or 0):.0f}%, {gap}")
    still = [pair(e) + ("" if e["calls"] else " (no calls seen)") for e in g["edges"] if e not in moved]
    if still:
        out.append("\nOTHER CALLS, as normal: " + "; ".join(still))
    return "\n".join(out)


def render_since(t, changes):
    """Who entered or left alarm after the snapshot, up to t: for each service that changed, its last change. Without the
    degrees of now: minutes into a fault the effects score above the cause (dev, Social: top@1 from 90 to 59%).
    changes: [{service, t, in_alarm}] in time order."""
    last = {c["service"]: c for c in changes}
    times = {s: sum(c["service"] == s for c in changes) for s in last}
    return "\n".join([f"SINCE THE SNAPSHOT, up to {utc(t)} UTC"] + ([
        f"- {s} {'entered' if c['in_alarm'] else 'left'} alarm at {utc(c['t'])}" + (f" ({times[s]} changes)" if times[s] > 1 else "")
        for s, c in last.items()] or ["- no service entered or left alarm"]))
