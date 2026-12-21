# Run from the repo root: PYTHONPATH=. python tests/test_log_api.py  (no cluster needed)
from types import SimpleNamespace as NS
from api.log_api import LogAPI

class FakeK8s:
    """logs: {container: text}; without timestamps every line is written at 10:00:00. Like the real one it obeys since_seconds
    (now is 10:05:00) and tail_lines, and serves the dead instance with previous=True."""
    def __init__(self, logs, dead=None): self.logs, self.dead = logs, dead or {}
    def read_namespaced_pod(self, name, namespace):
        return NS(spec=NS(containers=[NS(name=c) for c in self.logs]),
                  status=NS(container_statuses=[NS(name=c, restart_count=int(c in self.dead)) for c in self.logs]))
    def read_namespaced_pod_log(self, name, namespace, container, timestamps, since_seconds=None, tail_lines=None, previous=False):
        lines = [l if l.startswith("2026-12-04T") else f"2026-12-04T10:00:00.5Z {l}" for l in (self.dead if previous else self.logs)[container].split("\n")]
        if since_seconds:
            lines = [l for l in lines if l[11:19] >= f"{10 + (5 * 60 - since_seconds) // 3600:02}:{(5 * 60 - since_seconds) // 60 % 60:02}:00"]
        return "\n".join(lines[-tail_lines:] if tail_lines else lines)

def logs_of(containers, important=True, dead=None, minutes=5):
    api = LogAPI.__new__(LogAPI)  # skip k8s init
    api.namespace, api.pods, api._k8s_client = "ns", ["pod"], FakeK8s(containers, dead)
    return api.get_pod_logs("pod", minutes, important)

def rows(*args, **kw):
    """The messages of the answer, without its first line and the times."""
    return [line.split(" | ", 1)[1] for line in logs_of(*args, **kw).split("\n")[1:]]

# Status codes inside timestamps/IDs are not important; real status codes and text keywords are
out = rows({"payment": '{"level":"info","time":1790674934741,"msg":"Transaction complete."}\n'
                          '{"level":"warn","msg":"Payment request failed. Invalid token."}\n'
                          'GET /api/cart 404\n'
                          'WARNING: OOMKilled'})
assert out == ['{"level":"warn","msg":"Payment request failed. Invalid token."}', 'GET /api/cart 404', 'WARNING: OOMKilled'], out

# Single-container pod: logs unchanged. Multi-container pod: every container read, lines prefixed
assert rows({"app": "a\nb"}, important=False) == ["a", "b"]
assert rows({"server": "ERROR x", "sidecar": "started"}, important=False) == ["[server] ERROR x", "[sidecar] started"]

# Social, redis_misconfig (real lines): the line that names the culprit is written 10 times at the start, then one error
# repeats 21354 times. The last 500 lines do not hold it; as messages it comes first
flood = ["2026-12-04T10:01:30.5Z Thrift: Fri Dec  4 01:30:02 2026 TSocket::open() connect() <Host: social-graph-service Port: 9090>: Connection refused"] * 10
flood += [f"2026-12-04T10:0{2 + i // 10000}:{i // 200 % 60:02}.{i % 1000:03}Z [2026-Dec-04 01:30:02.{i}] <error>: (HomeTimelineHandler.h:129:WriteHomeTimeline) Failed to get followers from social-network-service"
          for i in range(21354)]
out = logs_of({"home-timeline-service": "\n".join(sorted(flood))}).split("\n")
assert out[0] == "pod, last 5 min: 21364 important lines of 21364, 2 different messages (count, first and last time UTC, first line):"
assert out[1].startswith("x10 10:01:30-10:01:30 | Thrift:") and "social-graph-service" in out[1] and out[2].startswith("x21354 10:02:00-10:04:")
assert len("\n".join(out)) < 500
# A status code is not a number like the others: 200 and 500 stay two messages
assert len(rows({"nginx": "GET /a 200 in 12 ms\nGET /a 500 in 13 ms\nGET /a 500 in 14 ms"}, important=False)) == 2

# Three different silences: healthy lines only, nothing in the window, nothing at all
out = logs_of({"app": "started\nlistening on 8080"})
assert "2 log lines, none with errors or warnings" in out and "listening on 8080" in out
out = logs_of({"app": "2026-12-04T09:40:00.5Z panic: no reachable servers"})
assert "no log line in the last 5 min" in out and "newest of 2026-12-04T09:40:00 UTC" in out and "panic: no reachable servers" in out
assert logs_of({"app": ""}) == "pod: no log line at all."
# More minutes reach the older line
assert "1 important lines of 1" in logs_of({"app": "2026-12-04T09:40:00.5Z panic: no reachable servers"}, minutes=30)

# The panic of a container that died in the window is in its previous instance; in CrashLoopBackOff both reads give the same log
panic = "2026-12-04T10:03:00.5Z panic: auth error"
assert rows({"geo": "2026-12-04T10:04:00.5Z starting geo: error"}, dead={"geo": panic}) == ["panic: auth error", "starting geo: error"]
assert logs_of({"geo": panic}, dead={"geo": panic}).endswith("\n10:03:00 | panic: auth error")
assert rows({"geo": "2026-12-04T10:04:00.5Z error b"}, dead={"geo": "2026-12-04T09:00:00.5Z panic: an hour ago"}) == ["error b"]

# With a start of the observed period nothing from before it comes out, whatever the window, and not as "last lines" either
import os, time
from datetime import datetime, timezone
at = lambda hms: datetime.fromisoformat(f"2026-12-04T{hms}+00:00").timestamp()
real_time, time.time = time.time, lambda: at("10:05:00")
os.environ["DATA_START_US"] = str(int(at("10:01:00") * 1e6))
assert logs_of({"geo": "2026-12-04T10:00:30.5Z panic: no reachable servers\n2026-12-04T10:02:00.5Z error b"}, minutes=30) == (
    "pod, last 4 min: 1 important lines of 1, 1 different messages (count, first and last time UTC, first line):\n10:02:00 | error b")
assert logs_of({"geo": "2026-12-04T10:00:30.5Z panic: no reachable servers"}, minutes=30) == "pod: no log line since 2026-12-04T10:01:00 UTC, the start of the observed period."
assert logs_of({"geo": "2026-12-04T10:04:30.5Z error c"}, minutes=1).startswith("pod, last 1 min: ")  # a shorter window stays as asked
del os.environ["DATA_START_US"]
time.time = real_time

# Over the limit the oldest messages go, and the answer says so
big = logs_of({"app": "\n".join(f"error {chr(97 + i // 26)}{chr(97 + i % 26)} {'x' * 900}" for i in range(60))}).split("\n")
assert "older messages left out" in big[1] and " error ch x" in big[-1] and sum(map(len, big)) < 20_500

# Astronomy Shop, real lines (kind cluster 2026-10-01; shipping's WARN from the AIOpsLab run of 2026-08-01): flag
# evaluations and talk with flagd go, flag announcements keep only their symptom, real failures stay untouched
shipping_eval = ('\x1b[2m2026-10-01T17:09:52.707820Z\x1b[0m \x1b[32m INFO\x1b[0m \x1b[2mshipping::shipping_service\x1b[0m\x1b[2m:\x1b[0m '
                 '\x1b[3mfeature_flag_key\x1b[0m\x1b[2m=\x1b[0m"intlShippingSlowdown" \x1b[3mfeature_flag_provider_name\x1b[0m\x1b[2m=\x1b[0m"flagd" '
                 '\x1b[3mfeature_flag_variant\x1b[0m\x1b[2m=\x1b[0m"off"')
shipping_flagd = "2026-08-01T12:27:20.477972Z  WARN new:new: open_feature_flagd::resolver::rpc: Connection attempt 1 failed, retrying in 1000ms: transport error"
fraud = ("2026-10-01 17:49:16 - fraud-detection - FeatureFlag 'kafkaQueueProblems' is enabled, sleeping 1 second "
         "trace_id=a3338111516b6b73f97c17a8fe211366 span_id=f04b739e4f59eeed trace_flags=03 ")
ad_failure = ("2026-10-01 17:48:35 - oteldemo.AdService - GetAds Failed with status Status{code=UNAVAILABLE, description=null, cause=null} "
              "trace_id=fd02380c3a864263820e825f306d3174 span_id=1a24202e890b351b trace_flags=01")
ad_gc = "Feature Flag adManualGc enabled, performing a manual gc now"  # demo 3.1.0 source (AdService.java:242): ad crash-looped before logging it
lines = "\n".join([shipping_eval, shipping_flagd, fraud, ad_failure, ad_gc])
assert rows({"app": lines}, important=False) == [
    "2026-10-01 17:49:16 - fraud-detection - sleeping 1 second trace_id=a3338111516b6b73f97c17a8fe211366 span_id=f04b739e4f59eeed trace_flags=03",
    ad_failure,
    "performing a manual gc now",
]
# Before, flagd's WARN was among the important lines; now only the real failure is
assert rows({"app": lines}) == [ad_failure]

# Pod and service lists (real names, AIOpsLab run 2026-08-01): no flagd, so every tool answers "does not exist"
names = lambda *n: NS(items=[NS(metadata=NS(name=x)) for x in n])
api = LogAPI.__new__(LogAPI)
api.namespace, api._pods_cache, api._services_cache = "astronomy-shop", None, None
api._k8s_client = NS(list_namespaced_pod=lambda ns: names("email-6d9bc6d666-bqqct", "flagd-6797468f77-xgwrd", "fraud-detection-5d94d88bb7-9np78"),
                     list_namespaced_service=lambda ns: names("email", "flagd", "fraud-detection"))
assert api.get_pods_list() == ["email-6d9bc6d666-bqqct", "fraud-detection-5d94d88bb7-9np78"]
assert api.get_services_list() == ["email", "fraud-detection"]
print("ok")
