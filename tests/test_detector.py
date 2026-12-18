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

# the MCP tool that reads the snapshot
def ask(**args):
    answer = asyncio.run(mcp_server.mcp.call_tool("get_anomalies", args))
    return (answer[0] if isinstance(answer, tuple) else answer)[0].text


os.environ.pop("ANOMALY_SNAPSHOT", None)
assert ask().startswith("No snapshot")
with tempfile.TemporaryDirectory() as folder:
    os.environ["ANOMALY_SNAPSHOT"] = str(Path(folder, "snapshot.json"))
    assert ask().startswith("No snapshot")  # not written yet: not the same as no anomaly
    found = run(App(mute=FAULT))
    Path(folder, "snapshot.json").write_text(json.dumps(found))
    assert ask() == found["text"] and "in alarm since 02:37:30" in found["text"], found["text"]
    part = ask(service="search")
    assert "\nsearch [service; Orcrist #1" in part and "frontend -> search" in part and "frontend -> user" not in part and "\n- geo" in part, part
    far = ask(service="mongodb-user")
    assert far.startswith("mongodb-user: number") and "not in the graph" in far, far
    assert "The detector watches: frontend" in ask(service="nginx"), ask(service="nginx")
    Path(folder, "snapshot.json").write_text(json.dumps(run(App(down=lambda now: True))))
    assert "no data" in ask(service="search")

print("ok")
