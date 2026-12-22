import json
import os
import re
import time
import requests
import logging
from collections import Counter
from datetime import datetime, timezone
from statistics import median
from typing import Callable, Optional, Dict, List, Any
from anomaly.typed import DATASTORE_OP, _kind
from .base_k8s_client import BaseK8sClient, MECHANISM, hide_flag_announcement
from .config_manager import ConfigManager, data_start_us

logger = logging.getLogger(__name__)

# Jaeger copies every trace a search matches, under the lock its writes need, before it applies the limit: a search over minutes
# of traffic took seconds and lost the spans sent meanwhile. So the window is searched in blocks, newest first, each twice as
# long as the one before, until there are enough traces.
FIRST_BLOCK_US = 1_000_000
# Services send their spans in batches: in the last seconds a call can look unanswered only because the answer is not stored yet.
# 5 s was too short: on Social, calls of 1-3 ms looked unanswered in the newest traces and were answered in the export (live, 22/12).
# The detector waits as long (DELAY_S).
SETTLE_S = 30
# A failure that took this long is a timeout: whoever kept the request waiting matters more than the span that gave up
TIMEOUT_US = 1_000_000
GRPC_OPERATION = re.compile(r"^/(\w+)\.\w+/\w+$")  # /user.User/CheckUser is a call to user

def strip_flagd(trace: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Hide the fault-injection mechanism (see MECHANISM) from a trace, None when nothing is left.
    Flag evaluation spans (flagd's own, the callers' Resolve*, OFREP and Envoy /flagservice/ calls) are leaves and go;
    flag attributes and evaluation events go; error messages announcing a flag keep only their symptom.
    Astronomy Shop services and browsers also keep a stream open to flagd (EventStream) in a trace of its own: it lasts
    as long as the connection and fails at every deadline or flagd restart, noise for slow/error trace triage."""
    if not MECHANISM.search(json.dumps(trace)):
        return trace

    def clean(value):
        return hide_flag_announcement(value) if isinstance(value, str) else value

    hidden = {pid for pid, process in trace["processes"].items() if MECHANISM.search(process["serviceName"])}
    spans = []
    for span in trace["spans"]:
        tags = [{**tag, "value": clean(tag.get("value"))} for tag in span.get("tags", [])]
        if (span["processID"] in hidden or MECHANISM.search(span["operationName"])
                or any(MECHANISM.search(str(tag["value"])) for tag in tags)):
            continue
        logs = [{**log, "fields": [{**field, "value": clean(field.get("value"))} for field in log.get("fields", [])]}
                for log in span.get("logs", [])]
        spans.append({**span,
                      "tags": [tag for tag in tags if not MECHANISM.search(tag["key"])],
                      "logs": [log for log in logs
                               if not any(MECHANISM.search(f"{field['key']}={field['value']}") for field in log["fields"])]})
    if not spans:
        return None
    return {**trace, "spans": spans, "processes": {pid: p for pid, p in trace["processes"].items() if pid not in hidden}}

def lookback_s(lookback: str) -> int:
    """'30s', '5m', '1h' in seconds."""
    return int(lookback[:-1]) * {"s": 1, "m": 60, "h": 3600}[lookback[-1]]

def utc(us: float) -> str:
    return datetime.fromtimestamp(us / 1e6, timezone.utc).strftime("%H:%M:%S")

def error_messages(span: Dict[str, Any]) -> List[str]:
    """Why a failed span failed, from its status and its error logs."""
    # OTel puts the error reason in the span status
    messages = [tag["value"] for tag in span.get("tags", []) if tag.get("key") == "otel.status_description"]
    for log in span.get("logs") or []:
        # OpenTracing: event=error with message/stack; OTel: event=exception with exception.*
        fields = {field["key"]: field["value"] for field in log.get("fields", [])}
        if fields.get("event") in ("error", "exception"):
            message = fields.get("message") or fields.get("exception.message")
            if message:
                messages.append(message)
            # OTel stacktrace's first line just repeats exception.message, so only use it as a fallback
            stack = fields.get("stack") or (None if message else fields.get("exception.stacktrace"))
            if stack:
                messages.append(stack.split("\n")[0])
    return messages

def read_spans(trace: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{span id: span}, in start order, each with its children.

    A call lasts at most as long as its caller waits: its end is cut at the end of the span that opened it. Social Network's
    nginx closes the call span of a failed request up to seconds after the request ended (17/12: 815 ms in a 3.9 ms request);
    a callee that works on after its caller gave up keeps its whole span, that work is real."""
    spans = {}
    for s in sorted(trace["spans"], key=lambda s: s["startTime"]):
        tags = {tag["key"]: tag.get("value") for tag in s.get("tags", [])}
        status = next((tags[k] for k in ("http.status_code", "http.response.status_code", "response_code", "rpc.grpc.status_code") if k in tags), "")
        spans[s["spanID"]] = {
            "id": s["spanID"],
            "parent": next((r.get("spanID") for r in s.get("references") or [] if r.get("refType") == "CHILD_OF"), None),
            "service": trace["processes"][s["processID"]]["serviceName"], "operation": s["operationName"],
            "kind": _kind(tags, s["operationName"]), "start": s["startTime"], "duration": s["duration"], "status": str(status),
            "error": str(tags.get("error", "")).lower() == "true", "messages": error_messages(s),
            # databases and caches send no spans: a call to them never shows an answer
            "datastore": bool(DATASTORE_OP.search(s["operationName"]) or tags.get("db.system")), "children": []}
    for s in spans.values():  # in start order: a caller is cut before its calls
        parent = spans.get(s["parent"])
        if parent:
            parent["children"].append(s)
            if s["kind"] == "client":
                s["duration"] = max(0, min(s["duration"], parent["start"] + parent["duration"] - s["start"]))
    return spans

def unanswered(span: Dict[str, Any]) -> bool:
    return span["kind"] == "client" and not span["children"] and not span["datastore"]

def own_time(span: Dict[str, Any]) -> float:
    """Microseconds of a span that its children do not explain. For a call: what the caller waited beyond the callee's work."""
    if span["kind"] == "client":
        return span["duration"] - max((c["duration"] for c in span["children"]), default=0)
    covered, reached = 0, span["start"]  # children can overlap: parallel calls
    for c in span["children"]:
        start, end = max(c["start"], reached), min(c["start"] + c["duration"], span["start"] + span["duration"])
        covered, reached = covered + max(0, end - start), max(reached, end)
    return span["duration"] - covered

def culprit(spans: Dict[str, Dict[str, Any]]):
    """(span to look at, what is wrong with it): where the failure of a trace starts or, when nothing failed, where most of its
    time goes.

    A failure is followed down to the deepest span that failed or is a call nobody answered. The second half matters on Social
    Network: its C++ services never mark a span as failed, only nginx does, and the unanswered call below is what tells."""
    def below(span):
        return [span] + [s for child in span["children"] for s in below(child)]

    def slowest(candidates):
        s = max(candidates, key=own_time)
        return s, ("most time waiting for this call" if s["kind"] == "client"
                   else "most time inside the service, or in a database call it does not trace")

    broken = [s for s in spans.values() if s["error"] or unanswered(s)]
    if not any(s["error"] for s in spans.values()):
        return slowest(spans.values())
    above = set()
    for s in broken:
        parent = s["parent"]
        while parent in spans and parent not in above:
            above.add(parent)
            parent = spans[parent]["parent"]
    s = max((s for s in broken if s["id"] not in above), key=lambda s: (s["error"], s["duration"]))
    if unanswered(s):
        return s, "call without answer"
    if s["kind"] == "client":
        return s, "failed call"
    if not s["children"]:
        return s, "error inside the service"
    if s["duration"] >= TIMEOUT_US:
        s, problem = slowest(below(s))
        return s, f"timeout, {problem}"
    return s, "error, but no call below it is marked as failed: read the logs of the services in the sequence"

def answered_by(span: Dict[str, Any]) -> str:
    """The service that answered a call, '' when none did."""
    return next((c["service"] for c in span["children"] if c["service"] != span["service"]), "")

def datastore(span: Dict[str, Any], dependencies: Optional[Callable[[str], Any]]) -> str:
    """The database or cache of a call, by name when the service graph leaves one candidate, else its kind."""
    operation = span["operation"].lower()
    kind = "mongodb" if "mongo" in operation else "redis" if "redis" in operation else "memcached" if DATASTORE_OP.search(operation) else "database"
    used = dependencies(span["service"]) if dependencies else None
    names = [name for name in used if kind in name] if isinstance(used, dict) else []
    return names[0] if len(names) == 1 else kind

class JaegerAPI(BaseK8sClient):
    def __init__(self, jaeger_url: Optional[str] = None):
        config_manager = ConfigManager()
        self.jaeger_url = jaeger_url or config_manager.config.jaeger_url
        
        # Initialize with namespace=None to get all services across namespaces
        super().__init__(namespace=None)

    def get_traced_services(self) -> List[str]:
        """The services Jaeger holds spans of: the names a search accepts, which are not always the Kubernetes ones."""
        response = requests.get(f"{self.jaeger_url}/api/services")
        response.raise_for_status()
        return sorted(s for s in response.json().get("data") or [] if not MECHANISM.search(s))

    def get_operations(self, service: str) -> List[str]:
        response = requests.get(f"{self.jaeger_url}/api/services/{service}/operations")
        response.raise_for_status()
        return response.json().get("data") or []

    def window(self, lookback: str, settle_s: float = 0):
        """(start, end) of the last `lookback`, in microseconds, never before the instant the harness declares the environment ready, or data_start_us."""
        end = int((time.time() - settle_s) * 1e6)
        return max(end - lookback_s(lookback) * 1_000_000, int(os.environ.get("JAEGER_START_US") or 0), data_start_us()), end
    
    def get_jaeger_traces(self, service: str, limit: int = 20, lookback: str = "15m", min_latency_ms: Optional[float] = None,
                          only_errors: bool = False, settle_s: float = 0) -> Optional[List[Dict[str, Any]]]:
        """The newest traces of a service in the last `lookback`, optionally only those where one of its own spans lasted at
        least min_latency_ms or failed. None when Jaeger does not answer."""
        logger.info(f"Querying Jaeger for '{service}' traces...")
        api_url = f"{self.jaeger_url}/api/traces"
        window_start, window_end = self.window(lookback, settle_s)

        params = {"service": service, "limit": limit}
        if min_latency_ms is not None:
            params["minDuration"] = f"{int(min_latency_ms)}ms"
        if only_errors:
            params["tags"] = '{"error":"true"}'

        def newest(traces) -> List[Dict[str, Any]]:
            """Each trace once: one that crosses two blocks, or matches two operations, comes back twice."""
            return sorted({trace["traceID"]: trace for trace in traces}.values(),
                          key=lambda trace: min(span["startTime"] for span in trace["spans"]), reverse=True)[:limit]

        def search(extra: Dict[str, str] = {}) -> List[Dict[str, Any]]:
            found, end, block = {}, window_end, FIRST_BLOCK_US
            while end > window_start and len(found) < limit:
                # Jaeger ignores lookback, it reads start and end only
                start = max(window_start, end - block)
                response = requests.get(api_url, params={**params, **extra, "start": start, "end": end})
                response.raise_for_status()
                found.update({trace["traceID"]: trace for trace in response.json().get("data") or []})
                end, block = start, block * 2
            return newest(found.values())

        def real(trace: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            """None for a trace of flagd's EventStream alone or, with min_latency_ms, for one where no span of the service lasts
            that long once calls are cut at their caller's end (read_spans): Jaeger matched it on a call span closed late."""
            trace = strip_flagd(trace)
            if trace and min_latency_ms is not None and not any(
                    s["service"] == service and s["duration"] >= min_latency_ms * 1000 for s in read_spans(trace).values()):
                return None
            return trace

        try:
            traces = search()
            kept = [trace for trace in map(real, traces) if trace]
            if len(traces) == limit and len(kept) < limit:
                # Traces that are not what was asked can fill the whole page and push real ones out: EventStream traces
                # (frontend-proxy: ~15/min from browser sessions), or Social's failed requests, whose nginx call spans close
                # late. Search again per operation, as real requests have their own (e.g. Envoy's "router frontend egress"),
                # then keep the most recent ones. With a minimum duration, not the operations that are calls by name: Jaeger
                # checks duration and operation on the same span, and there it would find the late call spans again.
                for operation in self.get_operations(service):
                    if min_latency_ms is None or _kind({}, operation) != "client":
                        kept += [trace for trace in map(real, search({"operation": operation})) if trace]
            return newest(kept)
        except requests.exceptions.RequestException as e:
            logger.error(f"Error connecting to Jaeger: {e}")
            return None
        except KeyError:
            logger.error("Unexpected response format from Jaeger. 'data' key not found.")
            return None

    def process_trace(self, trace: Dict[str, Any], callees: Optional[Dict] = None, dependencies: Optional[Callable[[str], Any]] = None) -> Dict[str, Any]:
        """A trace reduced to its latency, its services and the one call or service to look at (see culprit).

        callees: {(service, operation): callee}, to name the target of a call nobody answered here (see get_callees).
        dependencies: service -> its databases and caches, from the service graph."""
        spans = read_spans(trace)
        root = next((s for s in spans.values() if not s["parent"]), None)
        if root:
            latency = root["duration"]
        else:
            # OTel (e.g. Astronomy Shop): the root span lives in a client that doesn't export to Jaeger
            latency = max(s["start"] + s["duration"] for s in spans.values()) - min(s["start"] for s in spans.values())

        sequence = []
        for s in spans.values():
            if not sequence or s["service"] != sequence[-1]:
                sequence.append(s["service"])

        has_error = any(s["error"] for s in spans.values())
        result = {"traceID": trace["traceID"], "start_utc": utc(min(s["start"] for s in spans.values())), "latency_ms": latency / 1000.0,
                  "has_error": has_error, "sequence": " -> ".join(sequence)}
        if has_error:
            # OTel repeats (and wraps) the same message on every span up the call chain:
            # drop duplicates and messages already contained in a longer one
            unique = list(dict.fromkeys(m for s in spans.values() if s["error"] for m in s["messages"]))
            if unique:
                result["error_message"] = "; ".join(d for d in unique if not any(d != o and d in o for o in unique))

        s, problem = culprit(spans)
        look_at = {"problem": problem, "service": s["service"], "operation": s["operation"], "duration_ms": s["duration"] / 1000.0}
        if s["kind"] == "client":
            guess = GRPC_OPERATION.match(s["operation"])
            look_at["calls"] = (answered_by(s) or (datastore(s, dependencies) if s["datastore"] else "")
                                or (callees or {}).get((s["service"], s["operation"])) or (guess.group(1) if guess else "unknown, see operation"))
            if not s["datastore"]:
                look_at["reached_callee"] = bool(s["children"])
            if s["children"]:
                look_at["callee_worked_ms"] = max(c["duration"] for c in s["children"]) / 1000.0
        if s["status"]:
            look_at["status"] = s["status"]
        result["look_at"] = look_at
        return result

    def get_callees(self, traces: List[Dict[str, Any]]) -> Dict:
        """{(service, operation): service that answers it}, from the calls answered in these traces and, for those nobody answered
        here, from the operations Jaeger knows: on Social Network compose_media_client is answered by whoever has compose_media_server."""
        calls = [s for trace in traces for s in read_spans(trace).values() if s["kind"] == "client"]
        callees = {(s["service"], s["operation"]): answered_by(s) for s in calls if answered_by(s)}
        missing = {(s["service"], s["operation"]) for s in calls if unanswered(s) and s["operation"].endswith("_client")} - callees.keys()
        if missing:
            try:
                servers = {operation: service for service in self.get_traced_services() for operation in self.get_operations(service)}
            except requests.exceptions.RequestException as e:
                logger.warning(f"Operations not read from Jaeger, some callees stay unknown: {e}")
                return callees
            for service, operation in missing:
                server = servers.get(operation.removesuffix("_client") + "_server")
                if server:
                    callees[service, operation] = server
        return callees

    def get_processed_traces(self, service: str, limit: int = 20, lookback: str = "15m", only_errors: bool = False,
                             min_duration_ms: Optional[float] = None, dependencies: Optional[Callable[[str], Any]] = None) -> Dict[str, Any]:
        """The newest matching traces of a service, grouped by the call or service to look at, largest group first."""
        failed = {"error": "Failed to fetch traces from Jaeger"}
        try:
            traced = self.get_traced_services()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error connecting to Jaeger: {e}")
            return failed
        if service not in traced:
            # Not an error of the cluster: databases and caches are never traced, and Jaeger has its own names
            return {"service": service, "info": f"Jaeger has no spans of '{service}': databases and caches are not traced, look at the "
                                                f"services that call them. Services with traces: {', '.join(traced) or 'none'}."}

        start, end = self.window(lookback, SETTLE_S)
        window = f"{utc(start)}-{utc(end)} UTC (last {max(0, end - start) / 6e7:.1f} min)"
        traces = self.get_jaeger_traces(service, limit, lookback, min_duration_ms, only_errors, SETTLE_S)
        if traces is None:
            return failed
        slow = f"a duration of at least {min_duration_ms:g} ms" if min_duration_ms is not None else ""
        asked = " and ".join(filter(None, ["an error" if only_errors else "", slow]))
        if not traces:
            info = f"No traces of '{service}' in {window}."
            if asked:
                others = self.get_jaeger_traces(service, 1, lookback, settle_s=SETTLE_S)
                info = (f"No trace where a span of '{service}' has {asked}, in {window}. "
                        + ("The service does have other traces in this window." if others else "The service has no trace at all in this window.")
                        + (" A failure can be marked only on the callers: search again without only_errors." if others and only_errors else ""))
            return {"service": service, "info": info}

        callees, groups = self.get_callees(traces), {}
        for trace in traces:
            t = self.process_trace(trace, callees, dependencies)
            look = t["look_at"]
            groups.setdefault((t["has_error"], *(look.get(k) for k in ("problem", "service", "calls", "operation", "status"))), []).append(t)

        def summary(group: List[Dict[str, Any]]) -> Dict[str, Any]:
            looks = [t["look_at"] for t in group]
            times = {k: round(median(l[k] for l in looks if k in l), 1) for k in ("duration_ms", "callee_worked_ms") if any(k in l for l in looks)}
            common = lambda key: Counter(t.get(key) for t in group).most_common(1)[0][0]
            # newest first: a service that stopped answering still has old traces in the window
            out = {"traces": f"{len(group)} of {len(traces)}", "newest_utc": group[0]["start_utc"], "has_error": group[0]["has_error"], "look_at": {**looks[0], **times},
                   "latency_ms": {"median": round(median(t["latency_ms"] for t in group), 1), "max": round(max(t["latency_ms"] for t in group), 1)},
                   "sequence": common("sequence"), "trace_ids": [t["traceID"] for t in group[:3]]}
            if common("error_message"):
                out["error_message"] = common("error_message")
            return out

        return {"service": service, "window": window, "filter": asked or "none", "traces_count": len(traces),
                "groups": [summary(g) for g in sorted(groups.values(), key=len, reverse=True)]}

    def get_trace_tree(self, trace_id: str, dependencies: Optional[Callable[[str], Any]] = None) -> Optional[Dict[str, Any]]:
        """One trace as an indented list of its calls, without the tags that say nothing about the request."""
        trace = self.get_trace(trace_id)
        if trace is None:
            return None
        spans, lines = read_spans(trace), []
        begin = min(s["start"] for s in spans.values())

        def walk(s, depth):
            parts = [s["service"], s["kind"], s["operation"], f"+{(s['start'] - begin) / 1000:.1f} ms", f"took {s['duration'] / 1000:.1f} ms",
                     s["status"] and f"status {s['status']}", s["error"] and " ".join(["ERROR", *s["messages"]]), unanswered(s) and "NO ANSWER"]
            lines.append("  " * depth + " | ".join(part for part in parts if part))
            for child in s["children"]:
                walk(child, depth + 1)

        for s in spans.values():
            if s["parent"] not in spans:  # the root, or a span whose parent Jaeger does not hold
                walk(s, 0)
        return {**{k: v for k, v in self.process_trace(trace, self.get_callees([trace]), dependencies).items() if k != "sequence"}, "spans": len(spans), "tree": lines}

    def get_trace(self, trace_id: str):
        """Fetches a single trace by trace ID from Jaeger."""
        logger.info(f"Querying Jaeger for trace ID: {trace_id}")
        api_url = f"{self.jaeger_url}/api/traces/{trace_id}"
        
        try:
            response = requests.get(api_url)
            response.raise_for_status()
            trace_data = response.json()
            
            if "data" in trace_data and len(trace_data["data"]) > 0:
                return strip_flagd(trace_data["data"][0])
            else:
                logger.warning(f"No trace found with ID: {trace_id}")
                return None
        except requests.exceptions.RequestException as e:
            logger.error(f"Error connecting to Jaeger: {e}")
            return None
        except (KeyError, IndexError) as e:
            logger.error(f"Unexpected response format from Jaeger: {e}")
            return None
    
    def get_slow_traces(self, service: str, min_duration_ms: float, limit: int = 30, lookback: str = "15m", only_errors: bool = False) -> Dict[str, Any]:
        """get_processed_traces restricted to the traces where the service took at least min_duration_ms."""
        return self.get_processed_traces(service, limit, lookback, only_errors, min_duration_ms)
