# Run from the repo root: PYTHONPATH=. python tests/test_detector.py  (no cluster, no data needed)
# The detector on a fake app: frontend calls search twice a second, and at FAULT something happens
import asyncio
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import requests

import mcp_server

from anomaly import build, detector, inputs, typed
from anomaly.models.orcrist import model as orcrist
from api import log_api

LOAD, FAULT = 9000, 9400  # the settle ends at 9300
GRAPH = detector.ev.REPO / "service-graph" / detector.APPS["hotel"][0]
SERVICES = build.datagraph_services(GRAPH)


class Stub:
    """A model that suspects only a service whose callers get no answer."""
    features = inputs.B0[:-1] + inputs.TRACE

    def score(self, X):
        r2 = np.zeros_like(X)
        j = self.features.index("no_span_share")
        r2[:, :, j] = np.nan_to_num(X[:, :, j])
        return r2, np.zeros_like(X)


orcrist.load = lambda path: (Stub(), SERVICES, np.ones((2, len(SERVICES))))


class App:
    """now is the clock: nothing after it is given. mute: from then search records no span; gone: from then the container
    of search has no sample; down: when Prometheus does not answer."""

    def __init__(self, mute=np.inf, gone=np.inf, down=lambda now: False):
        self.now, self.mute, self.gone, self.down = float(LOAD), mute, gone, down

    def series(self, metric, start, now):
        if self.down(self.now):
            raise requests.ConnectionError("refused")
        rows, network = [], "network" in metric
        for s in SERVICES:
            end = self.gone if s == "search" and not network else np.inf
            labels = {"pod": f"{s}-abc-def"} | ({"interface": "eth0"} if network else {"container": s})
            rows.append({"metric": labels, "values": [[t, "0" if "restarts" in metric else str(t * 10)] for t in range(LOAD - 100, int(self.now) - 14, 15) if t < end]})
        return rows

    def traces(self, start, end):
        for i in range(int(start * 2), int(end * 2)):
            t = i / 2
            if t < LOAD:
                continue
            row = lambda n, parent, p, kind, ms: {
                "traceID": f"t{i}", "spanID": n, "operationName": "/search.Search/Nearby", "processID": p, "startTime": int(t * 1e6), "duration": ms * 1000,
                "references": [{"refType": "CHILD_OF", "spanID": parent}] if parent else [], "tags": [{"key": "span.kind", "value": kind}]}
            spans = [row("root", "", "p1", "server", 20), row("call", "root", "p1", "client", 10)]
            if t < self.mute:
                spans.append(row("work", "call", "p2", "server", 9))
            yield {"traceID": f"t{i}", "spans": spans, "processes": {"p1": {"serviceName": "frontend"}, "p2": {"serviceName": "search"}}}

    def logs(self, start):
        return typed.log_table([])


def run(app, **kw):
    def sleep(s):
        app.now += s
    return detector.watch(detector.Detector("hotel", app, LOAD, **kw), lambda: app.now, sleep)


# healthy: it stops at the end of the wait, says there is no alarm, and the ranking is there all the same
got = run(App())
assert not got["graph"]["alarm"] and got["graph"]["t_snap"] == LOAD + 600 and len(got["ranking"]) == len(SERVICES), got["graph"]

# search stops answering at 9400: in alarm from the second whole step without answers (9450: persistence), read one step
# later. Nobody answers any more, but the detector remembers who did, also long after
got = run(App(mute=FAULT))
g = got["graph"]
assert g["alarm"] and got["ranking"][0]["service"] == "search" and got["ranking"][0]["features"][0]["feature"] == "no_span_share", got["ranking"][0]
assert (g["t_alarm"], g["t_snap"]) == (9450, 9480), g
assert got["ranking"][0]["since"] == 9450 and "\n  detector: degree" in got["text"] and "(in alarm since 02:37:30)" in got["text"], got["text"]
call = next(e["calls"] for e in g["edges"] if (e["caller"], e["callee"]) == ("frontend", "search"))
assert call["unanswered"] == 1 and call["unanswered_normal"] == 0, call

# search crashes at every start and Kubernetes keeps only its last dead instance: at the snapshot (read at 9510) that is
# the crash of 9495, after the snapshot's 9480. The lines of the crashes before are in the graph, read while they existed
class Crashing(App):
    def logs(self, start):
        dead = [c for c in (9401, 9440, 9495) if c <= self.now][-1:]
        stamp = lambda c: f"1970-01-01T{c // 3600:02d}:{c % 3600 // 60:02d}:{c % 60:02d}Z"
        lines = [f"{stamp(c)} panic: dial tcp 10.96.0.9:11211: connect: connection refused" for c in dead if c >= start]
        return typed.log_table([("search-a-b", "app", True, lines), ("search-a-b", "app", False, [f"{stamp(9300)} INF serving"])])


crashing = Crashing(mute=FAULT)
got = run(crashing)
assert list(crashing.logs(LOAD).t) == [9495, 9300], crashing.logs(LOAD)  # what a read at the snapshot alone would have
[e] = got["graph"]["nodes"]["search"]["logs"]
assert (e["count"], e["level"], e["example"]) == (2, "fatal", "panic: dial tcp 10.96.0.9:11211: connect: connection refused"), e
assert "new fatal line x2: panic: dial tcp" in got["text"], got["text"]

# the container is gone: the rule, from its second step without samples (its last one is at 9395, in the step of 9420)
got = run(App(gone=FAULT))
assert got["ranking"][0]["service"] == "search" and got["ranking"][0]["rules"] == ["absent"], got["ranking"][0]
assert got["graph"]["t_alarm"] == 9480

# in alarm since the settle: not a new alarm
assert not run(App(mute=LOAD + 100))["graph"]["alarm"]

# Prometheus silent for a minute: no service looks gone, and the steps missed are read afterwards
got = run(App(down=lambda now: 9380 < now < 9450))
assert not got["graph"]["alarm"]
got = run(App(mute=FAULT, down=lambda now: 9470 < now < 9500))  # it was down when the alarm was due
assert (got["graph"]["t_alarm"], got["graph"]["t_snap"]) == (9450, 9480), got["graph"]
# silent to the end: no graph, and the reason
got = run(App(down=lambda now: True))
assert got["graph"] is None and "refused" in got["text"], got

# after the snapshot it goes on: the graph stays, and the file says who entered or left alarm since
def after(app, change, until=10500, latest=None):
    def sleep(s):
        app.now += s
    d = detector.Detector("hotel", app, LOAD)
    d.latest = latest
    found = detector.watch(d, lambda: app.now, sleep)
    change(app)
    return found, list(detector.follow(d, found, until, lambda: app.now, sleep))


found, later = after(App(mute=FAULT), lambda app: setattr(app, "mute", np.inf))  # search answers again
assert len(later) == (10500 - 9480) / 30 and all(f["graph"] is found["graph"] and f["text"] == found["text"] for f in later)
assert later[0]["since"]["t"] == 9510 and "since" not in found
end = later[-1]["since"]
assert [(c["service"], c["in_alarm"]) for c in end["changes"]] == [("search", False)] and end["in_alarm"] == {}, end
assert end["text"].splitlines()[1:] == ["- search left alarm at 02:38:30"], end["text"]

found, later = after(App(), lambda app: setattr(app, "mute", 9700))  # no alarm at the end of the wait, one later
assert not found["graph"]["alarm"] and "- no service entered or left alarm" in later[0]["since"]["text"]
end = later[-1]["since"]
assert end["changes"] == [{"service": "search", "t": 9750.0, "in_alarm": True}] and set(end["in_alarm"]) == {"search"}, end
assert end["text"] == "SINCE THE SNAPSHOT, up to 02:55:00 UTC\n- search entered alarm at 02:42:30", end["text"]

# Prometheus silent while the alarm starts: the steps missed are read afterwards, at their own time
found, later = after(App(), lambda app: (setattr(app, "mute", 9700), setattr(app, "down", lambda now: 9760 < now < 9850)))
assert later[-1]["since"]["changes"] == end["changes"] and len(later) < (10500 - 9600) / 30, later[-1]["since"]

# the functions the live app goes through
asked = []
cluster = object.__new__(detector.Cluster)
cluster.entry, cluster.config = "frontend", SimpleNamespace(target_namespace="ns", prometheus_url="http://p", jaeger_url="http://j")
cluster.get = lambda url, params: asked.append((url, params)) or ({"result": [1]} if "query" in params else [params["start"]])
assert cluster.series("container_threads", 100, 190) == [1]
assert asked[-1] == ("http://p/api/v1/query", {"query": 'container_threads{namespace="ns"}[90s]', "time": 190})
assert list(cluster.traces(100, 125)) == [100_000_000, 110_000_000, 120_000_000] and asked[-1][1]["end"] == 125_000_000

# the logs of the pods: the dead instance too, once when Kubernetes gives it twice, and one that is gone hides nothing
LOGS = {("search-a-b", False): "T1 now", ("search-a-b", True): "T0 before", ("geo-a-b", False): "T0 panic: x", ("geo-a-b", True): "T0 panic: x",
        ("rate-a-b", False): "T1 alive"}  # rate restarted and its dead instance was removed


def pod_log(name, previous=False, **_):
    return LOGS[name, previous].replace("T", "2026-12-15T10:00:0").replace(" ", "Z ", 1)


status = lambda restarts: SimpleNamespace(container_statuses=[SimpleNamespace(name="app", restart_count=restarts)])
api = object.__new__(log_api.LogAPI)
api.namespace = "ns"
pods = [SimpleNamespace(metadata=SimpleNamespace(name=n), status=status(r)) for n, r in (("search-a-b", 1), ("geo-a-b", 4), ("rate-a-b", 1))]
log_api.LogAPI.k8s_client = SimpleNamespace(read_namespaced_pod_log=pod_log, list_namespaced_pod=lambda ns: SimpleNamespace(items=pods))
log_api.LogAPI, real = lambda ns: api, log_api.LogAPI
got = cluster.logs(0)
assert list(zip(got.service, got.previous, got.message)) == [("search", 1, "before"), ("search", 0, "now"), ("geo", 1, "panic: x"), ("rate", 0, "alive")], got
log_api.LogAPI = real

# each step's reading, for the MCP tool: from the settle on, before and after the snapshot
def ask(**args):
    answer = asyncio.run(mcp_server.mcp.call_tool("get_anomalies", args))
    return (answer[0] if isinstance(answer, tuple) else answer)[0].text


os.environ.pop("ANOMALY_LATEST", None)
assert ask().startswith("No reading yet")
with tempfile.TemporaryDirectory() as folder:
    os.environ["ANOMALY_LATEST"] = str(Path(folder, "latest.json"))
    assert ask().startswith("No reading yet")  # not written yet: not the same as no anomaly
    readings, save = [], detector.save
    detector.save = lambda found, path: (path.name == "latest.json" and readings.append((found["t"], [r["service"] for r in found["ranking"] if r["in_alarm"]], found["graph"]["alarm"], found["graph"]["t_normal"])), save(found, path))
    found, later = after(App(), lambda app: setattr(app, "mute", 9700), latest=Path(folder, "latest.json"))
    assert [t for t, *_ in readings] == list(range(9300, 10501, 30)), [t for t, *_ in readings]
    assert all(bool(on) == alarm for _, on, alarm, _ in readings) and all(on == ([] if t < 9750 else ["search"]) for t, on, _, _ in readings), readings
    # the normal: before the alarm the minutes before the reading, from STEP_S after the load starts; after it, the window before the alarm
    assert all(normal == ([max(LOAD + 30, t - 360), t - 60] if t < 9750 else [9390, 9690]) for t, _, _, normal in readings), [(t, n) for t, *_, n in readings]
    text = ask()
    assert text.startswith("READING 02:55:00 UTC | detector: in alarm now: search\nValues below: the last 30 s"), text
    part = ask(service="search")
    assert "\nsearch [service; Orcrist #1" in part and "frontend -> search" in part and "frontend -> user" not in part, part
    far = ask(service="mongodb-user")
    assert far.startswith("READING 02:55:00 UTC") and "\nmongodb-user: number" in far and "not in the graph" in far, far
    assert "The detector watches: frontend" in ask(service="nginx"), ask(service="nginx")
    assert [p.name for p in Path(folder).iterdir()] == ["latest.json"]
    readings.clear()
    after(App(), lambda app: None, until=9700)  # without --latest nothing is written
    detector.save = save
    assert readings == []

print("ok")
