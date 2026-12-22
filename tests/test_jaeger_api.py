# Run from the repo root: PYTHONPATH=. python tests/test_jaeger_api.py  (no cluster/Jaeger needed)
import json
import os
from types import SimpleNamespace as NS
import api.jaeger_api as jaeger_api
from api.base_k8s_client import MECHANISM
from api.jaeger_api import JaegerAPI, strip_flagd

j = JaegerAPI.__new__(JaegerAPI)  # skip k8s/Jaeger init, process_trace is pure

# OpenTracing (hotel/social): root span without references, error in event=error logs
ot = {"traceID": "t1", "processes": {"p1": {"serviceName": "frontend"}, "p2": {"serviceName": "geo"}},
      "spans": [
          {"spanID": "a", "processID": "p1", "operationName": "op", "startTime": 100, "duration": 5000, "references": [], "tags": []},
          {"spanID": "b", "processID": "p2", "operationName": "op", "startTime": 200, "duration": 1000, "references": [{"refType": "CHILD_OF", "spanID": "a"}],
           "tags": [{"key": "error", "value": True}],
           "logs": [{"fields": [{"key": "event", "value": "error"}, {"key": "message", "value": "boom"},
                                {"key": "stack", "value": "line1\nline2"}]}]}]}
assert j.process_trace(ot) == {"traceID": "t1", "start_utc": "00:00:00", "latency_ms": 5.0, "has_error": True, "sequence": "frontend -> geo", "error_message": "boom; line1",
                               "look_at": {"problem": "error inside the service", "service": "geo", "operation": "op", "duration_ms": 1.0}}

# OTel (Astronomy Shop): no root span in Jaeger, error in otel.status_description / event=exception, wrapped upstream
otel = {"traceID": "t2", "processes": {"p1": {"serviceName": "checkout"}, "p2": {"serviceName": "payment"}},
        "spans": [
            {"spanID": "a", "processID": "p1", "operationName": "op", "startTime": 1000, "duration": 3000, "references": [{"refType": "CHILD_OF", "spanID": "browser"}],
             "tags": [{"key": "error", "value": True},
                      {"key": "otel.status_description", "value": "could not charge: Invalid token."}]},
            {"spanID": "b", "processID": "p2", "operationName": "op", "startTime": 1500, "duration": 4500, "references": [{"refType": "CHILD_OF", "spanID": "a"}],
             "tags": [{"key": "error", "value": True}, {"key": "otel.status_description", "value": "Invalid token."}],
             "logs": [{"fields": [{"key": "event", "value": "exception"}, {"key": "exception.message", "value": "Invalid token."},
                                  {"key": "exception.stacktrace", "value": "Error: Invalid token.\n  at charge"}]}]}]}
got = j.process_trace(otel)
assert (got["latency_ms"], got["sequence"], got["error_message"]) == (5.0, "checkout -> payment", "could not charge: Invalid token.")
assert got["look_at"]["service"] == "payment"  # the deepest failure, not the caller that reports it

# No flag in it (Hotel Reservation, Social Network): the very same trace back
assert strip_flagd(ot) is ot and strip_flagd(otel) is otel

# flagd EventStream subscription (Envoy span carries it in http.url, its egress span in the operation name): dropped
stream = {"traceID": "s", "processes": {"p1": {"serviceName": "frontend-proxy"}},
          "spans": [{"processID": "p1", "operationName": "POST", "startTime": 1, "tags": [{"key": "http.url", "value": "http://frontend-proxy:8080/flagservice/flagd.evaluation.v1.Service/EventStream"}]},
                    {"processID": "p1", "operationName": "router flagservice egress", "startTime": 1, "tags": []}]}
assert strip_flagd(stream) is None

# Astronomy Shop, real traces from Jaeger (demo 3.1.0 on the kind cluster, 2026-10-01, flags injected as AIOpsLab does).
# Nothing about flagd or feature flags may be left; the real signal (sequence, latency, errors) stays.
with open(os.path.join(os.path.dirname(__file__), "astronomy_shop_traces.json")) as f:
    real = json.load(f)
for name, trace in real.items():
    after = strip_flagd(trace)
    assert after is None or not MECHANISM.search(json.dumps(after)), name
    if after:
        before, now = j.process_trace(trace), j.process_trace(after)
        hops = iter(before["sequence"].split(" -> "))
        assert all(hop in hops for hop in now["sequence"].split(" -> ")), name  # same order, only hops removed
        assert (now["latency_ms"], now["has_error"]) == (before["latency_ms"], before["has_error"]), name

# Flag plumbing only (EventStream, flag lookups answered by flagd, lookups failing while flagd restarts): the trace goes
for name in ("eventstream", "flagd_server_spans", "cart_flagd_outage"):
    assert strip_flagd(real[name]) is None, name
# A checkout flow that ends with cart looking up a flag on flagd: only those 5 flag spans go, and with them the last
# two hops (cart is there only for the lookup)
flow = real["business_trace_through_flagd"]
assert (len(flow["spans"]), len(strip_flagd(flow)["spans"])) == (51, 46)
assert j.process_trace(flow)["sequence"].endswith(" -> shipping -> cart -> flagd")
assert j.process_trace(strip_flagd(flow))["sequence"] == j.process_trace(flow)["sequence"].removesuffix(" -> cart -> flagd")
# productCatalogFailure on: same 19 spans, the flag events/attributes go, the error stays without the announcement
catalog = strip_flagd(real["product_catalog_failure"])
assert len(catalog["spans"]) == 19
assert j.process_trace(real["product_catalog_failure"])["error_message"] == "13 INTERNAL: Error: Product Catalog Fail Feature Flag Enabled"
assert j.process_trace(catalog)["error_message"] == "13 INTERNAL: Error: Product Catalog Fail"
# ad crash-looping (adFailure, adManualGc): frontend can't reach it, nothing about flags in it, untouched
assert strip_flagd(real["ad_unavailable"]) is real["ad_unavailable"]

# Page full of stream traces: search again per operation and return the real ones
def fake_get(url, params=None):
    if url.endswith("/operations"): data = ["POST", "router frontend egress"]
    elif params.get("operation") == "router frontend egress": data = [ot]
    else: data = [{**stream, "traceID": str(i)} for i in range(params["limit"])]
    return NS(raise_for_status=lambda: None, json=lambda: {"data": data})
jaeger_api.requests.get, j.jaeger_url = fake_get, "http://jaeger"
assert [t["traceID"] for t in j.get_jaeger_traces("frontend-proxy", limit=3)] == ["t1"]

# --- what to look at in a trace

def span(sid, parent, service, operation, kind="", start=0, ms=1, **tags):
    logs = [{"fields": [{"key": "event", "value": "error"}, {"key": "message", "value": tags.pop("message")}]}] if "message" in tags else []
    return {"spanID": sid, "processID": service, "operationName": operation, "startTime": start, "duration": int(ms * 1000), "logs": logs,
            "references": [{"refType": "CHILD_OF", "spanID": parent}] if parent else [],
            "tags": [{"key": k.replace("__", "."), "value": v} for k, v in {**({"span.kind": kind} if kind else {}), **tags}.items()]}

def trace(tid, *spans):
    return {"traceID": tid, "spans": list(spans), "processes": {s["processID"]: {"serviceName": s["processID"]} for s in spans}}

# Hotel, network loss on user (a real trace): the call never reached user, whose name is only in the operation
lost = trace("4464cf06ed612478", span("a", None, "frontend", "HTTP GET /user", "server", 0, 6000.839, http__status_code=500),
             span("b", "a", "frontend", "/user.User/CheckUser", "client", 0, 6000.779, response_code="Canceled", error=True,
                  message="rpc error: code = Canceled desc = context canceled"))
assert j.process_trace(lost) == {
    "traceID": "4464cf06ed612478", "start_utc": "00:00:00", "latency_ms": 6000.839, "has_error": True, "sequence": "frontend",
    "error_message": "rpc error: code = Canceled desc = context canceled",
    "look_at": {"problem": "call without answer", "service": "frontend", "operation": "/user.User/CheckUser", "duration_ms": 6000.779,
                "calls": "user", "reached_callee": False, "status": "Canceled"}}

# Social: only nginx marks the error, the unanswered call two levels below is the culprit; the database call is not
thrift = trace("s1", span("a", None, "nginx-thrift", "/wrk2-api/post/compose", ms=50, error=True), span("b", "a", "nginx-thrift", "compose_post_client", ms=49),
               span("c", "b", "compose-post-service", "compose_post_server", ms=48), span("d", "c", "compose-post-service", "compose_user_mentions_client", ms=40),
               span("e", "c", "compose-post-service", "store_mongo_insert_client", ms=45))
assert j.process_trace(thrift)["look_at"] == {"problem": "call without answer", "service": "compose-post-service", "operation": "compose_user_mentions_client",
                                              "duration_ms": 40.0, "calls": "unknown, see operation", "reached_callee": False}
assert j.process_trace(thrift, {("compose-post-service", "compose_user_mentions_client"): "user-mention-service"})["look_at"]["calls"] == "user-mention-service"

# nginx gives up after 10 s: the time is further down, in a cache. The same failure in 6 ms leaves nothing to blame but the logs
def gave_up(ms, below):
    return trace("s2", span("a", None, "nginx-thrift", "/wrk2-api/post/compose", ms=ms, error=True), span("b", "a", "nginx-thrift", "compose_post_client", ms=ms),
                 span("c", "b", "compose-post-service", "compose_post_server", ms=below), span("d", "c", "social-graph-service", "social_graph_redis_get_client", ms=below - 1))
look = j.process_trace(gave_up(10_000, 21_000))["look_at"]
assert (look["problem"], look["service"], look["calls"]) == ("timeout, most time waiting for this call", "social-graph-service", "redis")
assert jaeger_api.read_spans(gave_up(10_000, 21_000))["c"]["duration"] == 21_000_000  # a callee working on after its caller gave up keeps its time
look = j.process_trace(gave_up(6, 5))["look_at"]
assert "read the logs" in look["problem"] and look["service"] == "nginx-thrift"

# No error, slow network: the caller waited 600 ms, the callee worked 3
slow = trace("n1", span("a", None, "frontend", "HTTP GET /hotels", "server", ms=610), span("b", "a", "frontend", "/search.Search/Nearby", "client", ms=603),
             span("c", "b", "search", "/search.Search/Nearby", "server", ms=3))
look = j.process_trace(slow)["look_at"]
assert (look["problem"], look["calls"], look["duration_ms"], look["callee_worked_ms"]) == ("most time waiting for this call", "search", 603.0, 3.0)
# Two parallel calls of 80 ms explain 80 ms of the 100, not 160
parallel = trace("n2", span("a", None, "geo", "op", "server", 0, 100), span("b", "a", "geo", "x", "client", 10_000, 80), span("c", "a", "geo", "y", "client", 10_000, 80),
                 span("d", "b", "rate", "x", "server", 10_000, 79), span("e", "c", "user", "y", "server", 10_000, 79))
assert jaeger_api.own_time(jaeger_api.read_spans(parallel)["a"]) == 20_000
# A cache call takes its name from the service graph when one candidate is left, its kind otherwise
cache = trace("r1", span("a", None, "home-timeline-service", "read_server", ms=900), span("b", "a", "home-timeline-service", "read_redis_find_client", ms=890))
assert j.process_trace(cache, dependencies=lambda s: {"home-timeline-redis": "Cache"})["look_at"]["calls"] == "home-timeline-redis"
assert j.process_trace(cache, dependencies=lambda s: "has no dependencies")["look_at"]["calls"] == "redis"

# --- the searches: a Jaeger that, like the real one, obeys start and end, ignores lookback and knows its own service names

NOW, asked = 2_000_000_000, []
store = []
def fake_jaeger(url, params=None):
    if url.endswith("/api/services"): data = ["flagd", "frontend", "nginx-thrift", "nginx-web-server", "user-mention-service"]
    elif url.endswith("/operations"):
        data = (["compose_user_mentions_server"] if "user-mention" in url else ["/wrk2-api/post/compose", "compose_post_client"]
                if "nginx-thrift" in url else ["compose_post_server"])
    else:  # duration and operation on one span of the service searched, as Jaeger does
        asked.append(params)
        def fits(t, sp):
            return (t["processes"][sp["processID"]]["serviceName"] == params["service"] and params.get("operation", sp["operationName"]) == sp["operationName"]
                    and sp["duration"] >= int(params.get("minDuration", "0ms")[:-2]) * 1000)
        hit = [t for t in store if params["start"] <= t["spans"][0]["startTime"] <= params["end"]
               and ("tags" not in params or any(g["key"] == "error" for sp in t["spans"] for g in sp["tags"]))
               and any(fits(t, sp) for sp in t["spans"])]
        data = sorted(hit, key=lambda t: t["spans"][0]["startTime"])[-params["limit"]:]
    return NS(raise_for_status=lambda: None, json=lambda: {"data": data})
jaeger_api.requests.get, jaeger_api.time.time = fake_jaeger, lambda: NOW
def at(t, seconds_ago):
    return {**t, "traceID": f"{t['traceID']}-{seconds_ago}", "spans": [{**sp, "startTime": int((NOW - seconds_ago) * 1e6)} for sp in t["spans"]]}

# Window: nothing older than asked, real start and end; a busy service stops at the first short block
store[:] = [at(slow, s) for s in range(6, 900)]
assert len(j.get_jaeger_traces("frontend", lookback="5m")) == 20 and [a["end"] - a["start"] for a in asked] == [10**6 * n for n in (1, 2, 4, 8, 16)]
asked.clear()
store[:] = [at(slow, 200), at(slow, 400)]
assert [t["traceID"] for t in j.get_jaeger_traces("frontend", lookback="5m")] == ["n1-200"]
assert asked[-1]["start"] == (NOW - 300) * 10**6 and all(a["start"] == b["end"] for a, b in zip(asked, asked[1:]))
os.environ["JAEGER_START_US"] = str((NOW - 100) * 10**6)  # the environment was ready 100 s ago: nothing from before
assert j.get_jaeger_traces("frontend", lookback="5m") == [] and asked[-1]["start"] == (NOW - 100) * 10**6
os.environ["DATA_START_US"] = str((NOW - 50) * 10**6)  # the latest of the two limits wins
assert j.get_jaeger_traces("frontend", lookback="5m") == [] and asked[-1]["start"] == (NOW - 50) * 10**6
del os.environ["JAEGER_START_US"], os.environ["DATA_START_US"]

# The last SETTLE_S are not read: the answers of the newest calls may not be stored yet (Social, live 22/12)
store[:] = [at(slow, 10)]
assert j.get_processed_traces("frontend", lookback="5m")["info"].startswith("No traces of 'frontend'")

# Groups: the same problem once, with its count, and slow traces can be asked for
store[:] = [at(lost, s) for s in range(45, 63)] + [at(slow, 75)]
got = j.get_processed_traces("frontend", lookback="5m")
assert [(g["traces"], g["look_at"]["calls"], g["has_error"]) for g in got["groups"]] == [("18 of 19", "user", True), ("1 of 19", "search", False)]
assert got["groups"][0]["newest_utc"] == "03:32:35"  # 45 s before NOW, 03:33:20
assert len(got["groups"][0]["trace_ids"]) == 3 and got["groups"][0]["latency_ms"]["median"] == 6000.8
assert j.get_processed_traces("frontend", only_errors=True)["traces_count"] == 18
assert j.get_processed_traces("frontend", min_duration_ms=500, lookback="5m")["traces_count"] == 19
assert j.get_slow_traces("frontend", 2000)["traces_count"] == 18

# Social, failed requests: nginx closes the call span late (dev 17/12: 815 ms in a 3.9 ms request). A call lasts only as long
# as its caller waits, so these are not slow; 30 of them, newer, must not hide the 3 slow requests behind them
late = lambda tid: trace(tid, span("a", None, "nginx-thrift", "/wrk2-api/post/compose", ms=3.9, error=True), span("b", "a", "nginx-thrift", "compose_post_client", ms=815),
                         span("c", "b", "compose-post-service", "compose_post_server", ms=2.4))
long = lambda tid: trace(tid, span("a", None, "nginx-thrift", "/wrk2-api/post/compose", ms=700), span("b", "a", "nginx-thrift", "compose_post_client", ms=690),
                         span("c", "b", "compose-post-service", "compose_post_server", ms=685))
assert jaeger_api.read_spans(late("l"))["b"]["duration"] == 3900 and jaeger_api.read_spans(long("s"))["b"]["duration"] == 690_000
store[:] = [at(late("l"), s) for s in range(35, 65)] + [at(long("s"), s) for s in (100, 110, 120)]
asked.clear()
got = j.get_processed_traces("nginx-thrift", min_duration_ms=500, lookback="5m")
assert got["traces_count"] == 3 and all(g["latency_ms"]["median"] == 700.0 for g in got["groups"])
assert {a.get("operation") for a in asked} == {None, "/wrk2-api/post/compose"}  # never the call operation: it would find them again
assert j.get_processed_traces("nginx-thrift", lookback="5m")["traces_count"] == 20  # without a minimum, the newest as before

# Nothing found: what was asked, the window searched, and whether the service has other traces at all
store[:] = [at(slow, 55)]
info = j.get_processed_traces("frontend", only_errors=True, lookback="5m")["info"]
assert "has an error" in info and "does have other traces" in info and "UTC (last 5.0 min)" in info and "lookback" not in info
store.clear()
assert "search again without only_errors" in info
assert "no trace at all" in j.get_processed_traces("frontend", only_errors=True)["info"]
# A trace that ended 2 s ago can still miss its answers: not shown yet
store[:] = [at(lost, 2)]
assert "info" in j.get_processed_traces("frontend")

# A call nobody answered is named by who serves its operation, even if that service is down and in none of these traces
assert j.get_callees([thrift]) == {("nginx-thrift", "compose_post_client"): "compose-post-service", ("compose-post-service", "compose_user_mentions_client"): "user-mention-service"}

# Names are Jaeger's, and an untraced database is no error of the cluster (an "error" made the triage report a fault)
assert "info" not in j.get_processed_traces("nginx-web-server") or "no spans" not in j.get_processed_traces("nginx-web-server")["info"]
got = j.get_processed_traces("mongodb-geo")
assert "error" not in got and "not traced" in got["info"] and "nginx-web-server" in got["info"] and "flagd" not in got["info"]
# Jaeger down is an error, for slow traces too
def down(*a, **k): raise jaeger_api.requests.exceptions.ConnectionError("down")
jaeger_api.requests.get = down
assert list(j.get_callees([thrift])) == [("nginx-thrift", "compose_post_client")]  # what the traces say is still there
assert "error" in j.get_processed_traces("frontend") and "error" in j.get_slow_traces("frontend", 500)

# One trace as a tree: the calls, not the tags (the url of this request holds a password)
j.get_trace = lambda tid: {**lost, "spans": [{**sp, "tags": sp["tags"] + [{"key": "http.url", "value": "/user?password=111"}]} for sp in lost["spans"]]}
tree = j.get_trace_tree("x")
assert tree["tree"] == ["frontend | server | HTTP GET /user | +0.0 ms | took 6000.8 ms | status 500",
                        "  frontend | client | /user.User/CheckUser | +0.0 ms | took 6000.8 ms | status Canceled | "
                        "ERROR rpc error: code = Canceled desc = context canceled | NO ANSWER"]
assert "password" not in json.dumps(tree)
for name, t in real.items():  # every real Astronomy trace reads without errors, each span once
    j.get_trace = lambda tid, t=t: t
    assert len(j.get_trace_tree("x")["tree"]) == len(t["spans"]), name
print("ok")
