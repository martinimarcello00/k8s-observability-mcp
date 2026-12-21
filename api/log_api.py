from datetime import datetime, timezone
import re
from typing import Optional
from anomaly.typed import ANSI
from .base_k8s_client import BaseK8sClient, MECHANISM, hide_flag_announcement
from .config_manager import data_start_us, seconds_back

# A service can fail thousands of times a minute with the same line: lines equal apart from numbers and hashes are one message.
# HTTP status codes do tell two messages apart and stay (group 1), unless they are the end of a timestamp (02.500, 10:15:500)
VARIABLE = re.compile(r"(?:(?<=[ =\"(])|(?<=[a-z\"]:))((?:200|40[0134]|50[0234])\b)|0x[0-9a-f]+|[0-9a-f]{8,}|\d+", re.IGNORECASE)
MAX_CHARS = 20_000
MAX_LINE = 1_000
FALLBACK_LINES = 20

# Return only the log lines that contains the important keywords (case-insensitive).
# Status codes (401, 5xx, ...) only as whole words: as substrings they match inside timestamps and IDs
# ("time":1790674934741 contains 401). Text keywords stay substrings (WARN -> WARNING, OOM -> OOMKilled).
IMPORTANT = re.compile("|".join(rf"\b{k}\b" if k[0].isdigit() else k for k in [
    "ERROR", "WARN", "CRITICAL", "FATAL", "PANIC",
    "EXCEPTION", "FAILURE", "FAILED", "TIMEOUT",
    "REFUSED", "DENIED", "UNREACHABLE", "RESTART",
    "CRASH", "KILLED", "OOM", "5xx", "500", "503", "502",
    "4xx", "401", "403", "404", "CONNECTION", "DISK"]), re.IGNORECASE)

def message_key(line: str) -> str:
    return VARIABLE.sub(lambda m: m[1] or "#", line)[:300]

def group_lines(lines) -> str:
    """One row per message, in order of first appearance: how many times, when first and last, and its first line.

    lines: (Kubernetes timestamp, text), oldest first."""
    groups = {}
    for stamp, text in lines:
        group = groups.setdefault(message_key(text), [0, stamp, stamp, text[:MAX_LINE]])
        group[0] += 1
        group[2] = stamp
    rows = [f"{first[11:19]} | {text}" if count == 1 else f"x{count} {first[11:19]}-{last[11:19]} | {text}"
            for count, first, last, text in groups.values()]
    kept, size = [], 0
    for row in reversed(rows):  # over the limit the oldest messages go
        size += len(row) + 1
        if size > MAX_CHARS:
            kept.append(f"... {len(rows) - len(kept)} older messages left out: ask for fewer minutes")
            break
        kept.append(row)
    return "\n".join(reversed(kept))

class LogAPI(BaseK8sClient):
    def __init__(self, namespace: Optional[str] = None):
        super().__init__(namespace)
        # Initialize pod and service lists using inherited methods
        self.pods = self.get_pods_list()
        self.services = self.get_services_list()

    def read_lines(self, pod_name: str, container: str, prefix: str = "", **options) -> list:
        """[(timestamp, text)] of one container, without empty lines and without the injection mechanism."""
        text = self.k8s_client.read_namespaced_pod_log(name=pod_name, namespace=self.namespace, container=container, timestamps=True, **options)
        lines = []
        for line in (text or "").split("\n"):
            stamp, _, content = line.partition(" ")
            # Injection mechanism hidden: flag announcements keep only their symptom, lines about flagd go
            content = hide_flag_announcement(ANSI.sub("", content))
            if content.strip() and not MECHANISM.search(content):
                lines.append((stamp, prefix + content))
        return lines

    def get_pod_logs(self, pod_name: str, minutes: int = 5, important: bool = True) -> str:
        """The messages a pod wrote in the last `minutes`, never before data_start_us, each once with its count, its dead container instances included."""
        # Check if the pod exists
        if pod_name not in self.pods:
            return f"The pod {pod_name} does not exist in the {self.namespace} namespace."

        seconds = seconds_back(minutes)
        window = f"last {seconds / 60:.3g} min"
        try:
            pod = self.k8s_client.read_namespaced_pod(pod_name, self.namespace)
            # Multi-container pods need the container name, otherwise the API returns 400
            containers = [c.name for c in pod.spec.containers]
            restarted = {s.name for s in pod.status.container_statuses or [] if s.restart_count}
            # Tell containers apart only when there is more than one
            prefix = {c: f"[{c}] " if len(containers) > 1 else "" for c in containers}
            lines = []
            for container in containers:
                current = self.read_lines(pod_name, container, prefix[container], since_seconds=seconds)
                previous = []
                if container in restarted:
                    try:
                        previous = self.read_lines(pod_name, container, prefix[container], since_seconds=seconds, previous=True)
                    except Exception:
                        pass  # the dead container was already removed
                # While a container waits in CrashLoopBackOff, its dead instance is returned in both cases
                lines += current if previous == current else previous + current
            if not lines:
                oldest = datetime.fromtimestamp(data_start_us() // 10**6, timezone.utc).isoformat()[:19]
                last = [line for c in containers for line in self.read_lines(pod_name, c, prefix[c], tail_lines=FALLBACK_LINES) if line[0][:19] >= oldest]
                if not last:
                    return f"{pod_name}: no log line " + (f"since {oldest} UTC, the start of the observed period." if data_start_us() else "at all.")
                return (f"{pod_name}: no log line in the {window}. Its last lines, the newest of {max(s for s, _ in last)[:19]} UTC:\n"
                        + group_lines(sorted(last)))
        except Exception as e:
            return f"Failed to get logs for pod {pod_name}: {str(e)}"

        lines.sort(key=lambda line: line[0])
        shown = [line for line in lines if IMPORTANT.search(line[1])] if important else lines
        window = f"{pod_name}, {window}: "
        if not shown:
            return (window + f"{len(lines)} log lines, none with errors or warnings. The last ones:\n" + group_lines(lines[-FALLBACK_LINES:]))
        return (window + f"{len(shown)} {'important lines of ' + str(len(lines)) if important else 'lines'}, {len({message_key(t) for _, t in shown})} different "
                "messages (count, first and last time UTC, first line):\n" + group_lines(shown))
