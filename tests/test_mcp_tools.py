# Run from the repo root: PYTHONPATH=. python tests/test_mcp_tools.py  (no cluster needed)
# The MCP tools on pods, metrics and the service graph, called through the server as an agent does
import asyncio
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace as NS
import mcp_server
from anomaly import build
from api import prometheus_api
from api.datagraph import DataGraph
from api.k8s_api import K8sAPI
from api.prometheus_api import PrometheusAPI

def call(tool, **args):
    got = asyncio.run(mcp_server.mcp.call_tool(tool, args))
    text = (got[0] if isinstance(got, tuple) else got)[0].text
    return json.loads(text) if text.startswith("{") else text

# --- pods
def pod(name, phase="Running", statuses=None, conditions=None):
    return NS(metadata=NS(name=name, namespace="ns"), spec=NS(containers=[NS(name="app")]),
              status=NS(phase=phase, container_statuses=statuses, conditions=conditions, reason=None, message=None))
def container(ready=True, restarts=0, waiting=None):
    state = NS(waiting=NS(reason=waiting, message="back-off 5m0s") if waiting else None, terminated=None)
    return [NS(name="app", ready=ready, restart_count=restarts, state=state, last_state=None)]
refused = [NS(type="PodScheduled", status="False", reason="Unschedulable", message="0/4 nodes are available: 4 node(s) didn't match Pod's node affinity/selector.")]
PODS = {"frontend": [pod("frontend-1", statuses=container())], "geo": [pod("geo-1", statuses=container(False, 6, "CrashLoopBackOff"))],
        "user": [pod("user-1", "Pending", conditions=refused)], "rate": []}
k8s = NS(list_namespaced_service=lambda ns: NS(items=[NS(metadata=NS(name=s)) for s in PODS]),
         read_namespaced_service=lambda s, ns: NS(spec=NS(selector={"app": s})),
         list_namespaced_pod=lambda ns, label_selector=None: NS(items=PODS[label_selector[4:]] if label_selector else sum(PODS.values(), [])))

api = PrometheusAPI.__new__(PrometheusAPI)  # skip the connection to Prometheus and Kubernetes
api.namespace, api._k8s_client, api._services_cache, api._pods_cache = "ns", k8s, None, None
api.pods = api.get_pods_list()
logs = NS(get_pod_logs=lambda name, minutes, important: f"{name} {minutes} {important}")
mcp_server.prometheus_api, mcp_server.log_api, mcp_server.jaeger_api = api, logs, object()

assert call("get_pods_from_service", service_name="frontend")["pods"] == [{"pod_name": "frontend-1", "pod_status": "Running", "ready": "1/1", "restarts": 0}]
# The phase of a pod in CrashLoopBackOff is Running
assert call("get_pods_from_service", service_name="geo")["pods"] == [
    {"pod_name": "geo-1", "pod_status": "Running", "ready": "0/1", "restarts": 6, "reason": "CrashLoopBackOff"}]
assert call("get_pods_from_service", service_name="user")["pods"][0] == {"pod_name": "user-1", "pod_status": "Pending", "ready": "0/1", "restarts": 0, "reason": "Unschedulable"}
assert "nothing answers the calls to this service" in call("get_pods_from_service", service_name="rate")["info"]
assert "does not exist" in call("get_pods_from_service", service_name="nope")["error"]

# The triage of the cluster: a Pending pod is a problem, with the scheduler's reason
triage = K8sAPI.__new__(K8sAPI)
triage.namespace, triage._k8s_client = "ns", k8s
report = triage.get_problematic_pods()
assert [(p["pod_name"], p["container_issues"][0]["reason"]) for p in report["problematic_pods"]] == [("geo-1", "CrashLoopBackOff"), ("user-1", "Unschedulable")]
assert "0/4 nodes" in report["problematic_pods"][1]["container_issues"][0]["message"] and "info" not in report
PODS["geo"], PODS["user"] = [], []
assert "All pods appear healthy" in triage.get_problematic_pods()["info"]

assert call("get_logs", resource_name="frontend", resource_type="service", minutes=7) == "frontend-1 7 True"
assert "nothing answers" in call("get_logs", resource_name="rate", resource_type="service")
assert "does not exist" in call("get_logs", resource_name="nope", resource_type="service")

# --- metrics: a Prometheus that answers each query with its own constant series, minus the second point
asked = []
def query_range(query, start_time, end_time, step):
    asked.append(query)
    times = range(int(start_time.timestamp()), int(end_time.timestamp()) + 1, int(step[:-1]))
    if "spec_memory" in query: return []  # no limit set
    return [{"metric": {}, "values": [[t, "0.123456"] for i, t in enumerate(times) if i != 1]}]
api.prometheusClient = NS(custom_query_range=query_range)

now = call("get_metrics", resource_name="frontend-1", resource_type="pod")
assert now["metrics"]["cpu_cores"] == 0.123 and now["limits"] == {"cpu_cores": 0.123} and "does not rule out a network fault" in now["note"]
assert set(now["metrics"]) == set(prometheus_api.USAGE) and re.fullmatch(r"\d\d:\d\d:\d\d", now["time_utc"])
series = call("get_metrics_range", resource_name="frontend", resource_type="service", time_range_minutes=120)["pods"][0]
assert series["step_s"] == 240 and len(series["metrics"]["threads"]) == 30 and series["metrics"]["threads"][:3] == [0.123, None, 0.123]
assert len(call("get_metrics_range", resource_name="frontend-1", resource_type="pod", time_range_minutes=1)["metrics"]["threads"]) == 1
# Observed for 10 minutes: the 2 hours asked become the 8 whose rates, over the last 2 minutes, hold nothing from before
os.environ["DATA_START_US"] = str(int((time.time() - 600) * 1e6))
cut = call("get_metrics_range", resource_name="frontend-1", resource_type="pod", time_range_minutes=120)
assert len(cut["metrics"]["threads"]) * cut["step_s"] <= 480 and 6 <= len(cut["metrics"]["threads"]) <= 8, cut
del os.environ["DATA_START_US"]
assert "does not exist" in call("get_metrics", resource_name="nope-1", resource_type="pod")["error"]
assert "nothing answers" in call("get_metrics", resource_name="rate", resource_type="service")["info"]
# Only the application containers, and the pod's own series for the network; every metric the models use is read the same way
assert all(('container!=""' in q) != ("container_network" in q) for q in asked)
kinds = {m: kind for metrics, kind, _ in prometheus_api.USAGE.values() for m in metrics}
assert all(kinds[m] == kind for _, m, kind, _ in build.FEATURES if m in kinds) and len(kinds.keys() & {f[1] for f in build.FEATURES}) == 11
assert any("[120s]" in q for q in asked) and any("[240s]" in q for q in asked) and not any("[60s]" in q for q in asked)
def down(**k): raise ConnectionError("down")
api.prometheusClient = NS(custom_query_range=down)
assert "Failed to read" in call("get_metrics", resource_name="frontend-1", resource_type="pod")["error"]

# --- service graph, the real one of Hotel Reservation
FILE = Path(__file__).parent.parent / "service-graph/hotel-reservation-datagraph.txt"
NODES, EDGES = dict(build.datagraph_nodes(FILE)), list(build.datagraph_edges(FILE))
def query(text, params=None):
    name = next(iter((params or {}).values()), None)
    if "DISTINCT" in text: return [{"name": a} for a, _, b in EDGES if b == name]
    if ":CALLS" in text: return [{"c.name": b} for a, r, b in EDGES if a == name and r == "CALLS"]
    if ":USES" in text: return [{"dependencyName": b, "dependencyType": NODES[b]} for a, r, b in EDGES if a == name and r == "USES"]
    return [{"name": n} for n in NODES]
graph = DataGraph.__new__(DataGraph)
graph.query, graph.services = query, [n for n, kind in NODES.items() if kind == "Service"]
mcp_server.datagraph = graph

got = call("get_services_used_by", service="search")
assert (sorted(got["services_used"]), got["used_by"]) == (["geo", "rate"], ["frontend"])
assert call("get_services_used_by", service="mongodb-geo")["used_by"] == ["geo"]  # it was an error: "doesn't exist in the cluster"
got = call("get_dependencies", service="frontend")  # no database: an empty answer, not an error
assert "error" not in got and got["dependencies"] == {} and got["used_by"] == []
assert call("get_dependencies", service="rate")["dependencies"] == {"mongodb-rate": "Database", "memcached-rate": "Cache"}
got = call("get_services_used_by", service="rate-7bdc978679-vh894")
assert "not in the service graph" in got["error"] and "mongodb-rate" in got["error"]
# The planner of the SRE agent loops over this answer: a sentence became one service per letter
assert graph.get_services_used_by("mongodb-geo") == [] and graph.get_dependencies("mongodb-geo") == {}
print("ok")
