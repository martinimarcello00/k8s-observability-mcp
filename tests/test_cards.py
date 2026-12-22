# Run from the repo root: PYTHONPATH=. python tests/test_cards.py  (no cluster, no data needed)
import copy
from pathlib import Path

import pandas as pd

from anomaly import build, cards, typed

SOCIAL = Path("service-graph/social-network-datagraph.txt")
EDGES, NODES = build.datagraph_edges(SOCIAL), [n for n, _ in build.datagraph_nodes(SOCIAL)]


def trace(name, t, broken=False):
    """nginx -> compose-post -> text -> user-mention, 10 ms apart; broken: user-mention never answers and only nginx tags it."""
    rows = [("root", "", "nginx-thrift", "/compose", ""), ("c1", "root", "nginx-thrift", "compose_post_client", "client"),
            ("s1", "c1", "compose-post-service", "compose_post_server", "server"), ("c2", "s1", "compose-post-service", "compose_text_client", "client"),
            ("s2", "c2", "text-service", "compose_text_server", "server"), ("c3", "s2", "text-service", "compose_user_mentions_client", "client")]
    if not broken:
        rows.append(("s3", "c3", "user-mention-service", "compose_user_mentions_server", "server"))
    return [{"trace": name, "span": s, "parent": p, "start_us": int((t + i * .01) * 1e6), "duration_us": 1000, "service": v, "operation": o,
             "kind": k, "error": int(broken and s == "root")} for i, (s, p, v, o, k) in enumerate(rows)]


rows = [r for i in range(300) for r in trace(f"ok{i}", 1000 + i)] + [r for i in range(60) for r in trace(f"ko{i}", 1300 + i, broken=True)]
spans = typed.add_callees(pd.DataFrame(rows), SOCIAL)
late = typed.add_callees(pd.DataFrame(trace("ok0", 1000) + [r for i in range(50) for r in trace(f"late{i}", 1361 + i, broken=True)]), SOCIAL)

# the tags alone stop at the gateway; the call nobody answered gives the service
bad = spans[spans.start_us > 1300e6]
assert cards.origins(bad, typed.deepest_errors) == {"nginx-thrift": 1.0}
assert cards.origins(bad) == {"user-mention-service": 1.0}
assert cards.origins(spans[spans.start_us < 1299e6]) == {}

# names in the messages, as the two apps write them
hotel = Path("service-graph/hotel-reservation-datagraph.txt")
h_nodes, h_edges = [n for n, _ in build.datagraph_nodes(hotel)], build.datagraph_edges(hotel)
assert cards.named("Failed to send compose-unique_id to unique_id-service", "compose-post-service", NODES, EDGES) == {"unique-id-service"}
assert cards.named("Failed to connect to Redis: Connection refused", "social-graph-service", NODES, EDGES) == {"social-graph-redis"}
assert cards.named("Failed to connect to Redis", "nginx-thrift", NODES, EDGES) == set()  # it uses no Redis
assert cards.named("user 12 not found, rate limit", "frontend", h_nodes, h_edges) == set()  # plain words, not services
assert cards.named("dial tcp: lookup srv-rate, rate:8084 refused", "search", h_nodes, h_edges) == {"rate"}

# only the templates the service had not written before are new
line = lambda t, s, m, level="error": {"t": t, "service": s, "level": level, "message": m}
logs = pd.DataFrame([line(1100, "nginx-thrift", "timeout after 12 ms"), line(1310, "nginx-thrift", "timeout after 99 ms"),
                     line(1310, "text-service", "Failed to connect user-mention-service"), line(1311, "text-service", "hello", "info"),
                     line(1400, "media-service", "Failed later")])
assert cards.new_errors(logs, 1280, 1360, NODES, EDGES) == {"text-service": [
    {"count": 1, "level": "error", "example": "Failed to connect user-mention-service", "named": ["user-mention-service"]}]}

rank = [{"service": s, "degree": d, "in_alarm": d > 1, "rules": [], "features": []} for s, d in
        [("nginx-thrift", 3.0), ("media-mongodb", .9), ("user-mongodb", .8), ("user-mention-service", .2)]]
calm = [{**r, "in_alarm": False} for r in rank]
args = (SOCIAL, 1340, 1360, 1.0)
g = cards.graph(rank, spans, logs, *args, t_start=1000)
assert "media-mongodb" not in g["nodes"], "in the first 3 but not in alarm: no seed while another service is"
assert g["nodes"]["user-mention-service"]["why"] == ["100% of the failed requests start here", "named in the new error lines of text-service"]
assert {"compose-post-service", "home-timeline-service", "user-timeline-service"} <= set(g["nodes"])  # neighbours of the seed
call = next(e["calls"] for e in g["edges"] if (e["caller"], e["callee"]) == ("text-service", "user-mention-service"))
assert cards.graph(calm, spans, logs, *args)["alarm"] is False and g["alarm"]

# the stores user-mention uses, missing from the datagraph: an edge for the agents, never a callee for the model
mmc = [{"trace": f"ok{i}", "span": "c4", "parent": "s3", "start_us": int((1000 + i + .06) * 1e6), "duration_us": 500,
        "service": "user-mention-service", "operation": "mmc_mget_client", "kind": "client", "error": 0} for i in range(300)]
stored = typed.add_callees(pd.DataFrame(rows + mmc), SOCIAL)
assert (stored.callee[stored.span == "c4"] == "").all() and stored.datastore[stored.span == "c4"].all()
u = cards.graph([{"service": "user-mention-service", "degree": 3.0, "in_alarm": True, "rules": [], "features": []}],
                stored, logs, *args, t_start=1000)
assert {"text-service", "user-memcached", "user-mongodb"} <= set(u["nodes"])  # its neighbours, as for any service
e = next(e for e in u["edges"] if (e["caller"], e["callee"]) == ("user-mention-service", "user-memcached"))
assert e["relation"] == "USES" and e["calls"]["rps_normal"] > 0 and "user-mention-service uses user-memcached" in cards.render(u)
assert cards.named("Failed to query MongoDB", "user-mention-service", NODES, EDGES + cards.MISSING_USES) == {"user-mongodb"}
assert not [n for e in cards.MISSING_USES for n in (e[0], e[2]) if n in h_nodes]  # Hotel has none of them: no edge, no name
assert call["unanswered"] == 1 and call["unanswered_normal"] == 0
assert g["entry"] == "nginx-thrift" and g["impact"]["failed"] == 1 and g["impact"]["failed_normal"] == 0
assert {"media-mongodb", "user-mongodb"} <= set(cards.graph(calm, spans, logs, *args, t_start=1000)["nodes"])  # none in alarm: all 3

# nothing after the snapshot is read
assert cards.graph(rank, pd.concat([spans, late[late.start_us > 1360e6]], ignore_index=True), logs, *args, t_start=1000) == g

# nginx closes the call span of a failed request late (Social, 17/12: 815 ms in a 3.9 ms request): the time between caller and
# callee counts only while the caller waited
row = lambda span, parent, service, op, kind, start, us: {"trace": "x", "span": span, "parent": parent, "start_us": start, "duration_us": us,
                                                          "service": service, "operation": op, "kind": kind, "error": 0}
closed_late = typed.add_callees(pd.DataFrame([row("root", "", "nginx-thrift", "/compose", "", 0, 4000),
                                              row("c1", "root", "nginx-thrift", "compose_post_client", "client", 500, 815_000),
                                              row("s1", "c1", "compose-post-service", "compose_post_server", "server", 600, 2400)]), SOCIAL)
assert cards.edge_facts(closed_late, 1, 1.0).loc[("nginx-thrift", "compose-post-service"), "net_ms"] == 1.1  # 3.5 ms waited, 2.4 worked

text = cards.render(g)
assert "failed requests 100.0%" in text and "text-service -> user-mention-service" in text and " nan" not in text
# a service brought in only by failed requests or log lines gets a block, with what it does; no "?" where nothing was
# served or answered; units and the normal on every value
assert ("\nuser-mention-service [service; 100% of the failed requests start here; named in the new error lines of text-service]\n"
        "  Turns the @usernames") in text
assert "no requests served (p95 normal 1 ms)" in text and "unanswered 100%, no call answered" in text
assert "errors 100.0% (normal 0.0%)" in text and "p95 1 ms (normal 1 ms)" in text and "(before 1 req/s)" in text

# since when, rules in words, a hub's quiet neighbours by name past QUIET, a database or cache is used
h = copy.deepcopy(g)
h["nodes"]["nginx-thrift"] |= {"since": 1300.0, "rules": ["restart"]}
h["nodes"] |= {f"svc{k}": {**g["nodes"]["compose-post-service"], "degree": k / 10} for k in range(6)}
h["edges"].append({"caller": "user-service", "callee": "user-memcached", "relation": "USES", "calls": {
    "rps": 1.0, "failed": .5, "unanswered": 0.0, "net_ms": 2.0, "rps_normal": 1.0, "failed_normal": 0.0, "unanswered_normal": 0.0, "net_ms_normal": 1.0}})
t = cards.render(h)
assert "detector: degree 3 (in alarm since 00:21:40), a container restarted" in t
assert t.splitlines()[2].startswith("Degree: ") and "not that it is the cause" in t.splitlines()[2]
assert "\n- svc5 [" in t and "\n- 4 more neighbours without a signal: " in t and "- svc0 [" not in t
assert "- user-service uses user-memcached: traffic 1.0x, failed 50%, unanswered 0%, whole call 2 ms (normal 1 ms)" in t
# the share of slow requests, which a fault on few of them shows and the p95 does not
one_slow = pd.DataFrame(trace("s0", 1000) + trace("s1", 1001))
one_slow.loc[(one_slow.trace == "s0") & (one_slow.span == "root"), "duration_us"] = 2_000_000
assert cards.node_facts(typed.add_callees(one_slow, SOCIAL), 1, 1.0).loc["nginx-thrift", "slow"] == .5
assert "p95 1 ms (normal 1 ms), requests over 1 s 0.0% (normal 0.0%), 0.967 req/s" in text
old = {k: v for k, v in g.items() if k != "all_calls"}
old["impact"] = {k: v for k, v in g["impact"].items() if not k.startswith("slow")}
assert "requests over" not in cards.render(old)  # a snapshot from before the share reads as it did

# a card holds every call of the service's callers, also to services outside the graph; the full text only the calls between nodes
assert {(e["caller"], e["callee"]) for e in g["all_calls"]} == {
    ("nginx-thrift", "compose-post-service"), ("compose-post-service", "text-service"), ("text-service", "user-mention-service")}
calls = lambda c: {"rps": 1.0, "failed": 0.0, "unanswered": 0.0, "net_ms": 1.0, "rps_normal": 1.0, "failed_normal": 0.0, "unanswered_normal": 0.0, "net_ms_normal": 1.0}
e = lambda a, b: {"caller": a, "callee": b, "relation": "CALLS", "calls": calls(1)}
small = {"nodes": {"b": {}, "a": {}}, "edges": [e("a", "b")], "all_calls": [e("a", "b"), e("a", "c"), e("d", "c"), e("b", "x")]}
assert [(x["caller"], x["callee"]) for x in cards.around(small, "b")["edges"]] == [("a", "b"), ("a", "c"), ("b", "x")]
assert [(x["caller"], x["callee"]) for x in cards.around({**small, "all_calls": []}, "b")["edges"]] == [("a", "b")]
assert cards.render({**g, "all_calls": []}) == text
print("ok")
