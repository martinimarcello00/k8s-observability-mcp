from prometheus_api_client import PrometheusConnect
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, List, Any
from .base_k8s_client import BaseK8sClient
from .config_manager import ConfigManager, data_start_us, seconds_back

logger = logging.getLogger(__name__)

# cAdvisor samples are 10 to 40 s apart: on recorded runs a 60 s window read 1 rate in 5 more than 10% too low, 120 s 1 in 14
RATE_WINDOW_S = 120
MAX_POINTS = 30
MIB, KIB = 2 ** 20, 2 ** 10
NETWORK = "container_network_{}_total"
# name: (cAdvisor metrics, added up; counter read as a per-second rate, or gauge; divided by)
USAGE = {
    "cpu_cores": (["container_cpu_usage_seconds_total"], "rate", 1),
    "cpu_user_cores": (["container_cpu_user_seconds_total"], "rate", 1),
    "cpu_system_cores": (["container_cpu_system_seconds_total"], "rate", 1),
    "cpu_throttled_seconds_per_s": (["container_cpu_cfs_throttled_seconds_total"], "rate", 1),
    "memory_working_set_mib": (["container_memory_working_set_bytes"], "gauge", MIB),
    "memory_rss_mib": (["container_memory_rss"], "gauge", MIB),
    "threads": (["container_threads"], "gauge", 1),
    "network_receive_kib_per_s": ([NETWORK.format("receive_bytes")], "rate", KIB),
    "network_transmit_kib_per_s": ([NETWORK.format("transmit_bytes")], "rate", KIB),
    "network_receive_packets_per_s": ([NETWORK.format("receive_packets")], "rate", 1),
    "network_transmit_packets_per_s": ([NETWORK.format("transmit_packets")], "rate", 1),
    "network_errors_and_drops_per_s": ([NETWORK.format(f"{way}_{what}") for way in ("receive", "transmit") for what in ("errors", "packets_dropped")], "rate", 1),
}
APP = 'container!="", container!="POD"'
LIMITS = {  # POD stands for the labels of the pod
    "cpu_cores": f"sum(max by (container) (container_spec_cpu_quota{{POD, {APP}}} / container_spec_cpu_period{{POD, {APP}}}))",
    "memory_mib": f"sum(max by (container) (container_spec_memory_limit_bytes{{POD, {APP}}})) / {MIB}",
}

def usage_query(name: str, namespace: str, pod: str, window_s: int) -> str:
    """PromQL of one USAGE entry. Network counters belong to the pod, the others to its containers; a restarted container has an
    old and a new series for a while, hence the max by container before the sum."""
    metrics, kind, unit = USAGE[name]
    level = 'container="", interface=~"eth0|"' if name.startswith("network") else APP
    read = lambda metric: f'{metric}{{namespace="{namespace}", pod="{pod}", {level}}}'
    parts = [f"sum(max by (container) ({f'rate({read(m)}[{window_s}s])' if kind == 'rate' else read(m)}))" for m in metrics]
    return f"({' + '.join(parts)}) / {unit}"

class PrometheusAPI(BaseK8sClient):

    normal_metrics = [
        # cpu
        "container_cpu_usage_seconds_total",
        "container_cpu_user_seconds_total",
        "container_cpu_system_seconds_total",
        "container_cpu_cfs_throttled_seconds_total",
        "container_cpu_cfs_throttled_periods_total",
        "container_cpu_cfs_periods_total",
        "container_cpu_load_average_10s",
        # memory
        "container_memory_cache",
        "container_memory_usage_bytes",
        "container_memory_working_set_bytes",
        "container_memory_rss",
        "container_memory_mapped_file",
        # spec
        "container_spec_cpu_period",
        "container_spec_cpu_quota",
        "container_spec_memory_limit_bytes",
        "container_spec_cpu_shares",
        # threads
        "container_threads",
        "container_threads_max",
        # network
        "container_network_receive_errors_total",
        "container_network_receive_packets_dropped_total",
        "container_network_receive_packets_total",
        "container_network_receive_bytes_total",
        "container_network_transmit_bytes_total",
        "container_network_transmit_errors_total",
        "container_network_transmit_packets_dropped_total",
        "container_network_transmit_packets_total",
    ]

    network_metrics = [
        # network
        "container_network_receive_errors_total",
        "container_network_receive_packets_dropped_total",
        "container_network_receive_packets_total",
        "container_network_receive_bytes_total",
        "container_network_transmit_bytes_total",
        "container_network_transmit_errors_total",
        "container_network_transmit_packets_dropped_total",
        "container_network_transmit_packets_total",
    ]   

    def __init__(self, url: Optional[str] = None, namespace: Optional[str] = None) -> None:
        # Use ConfigManager if parameters not provided
        if not url or not namespace:
            config_manager = ConfigManager()
            config = config_manager.config
            url = url or config.prometheus_url
            namespace = namespace or config.target_namespace
        
        self.url = url
        # Create prometheus client
        try:
            self.prometheusClient = PrometheusConnect(self.url, disable_ssl=True)
        except Exception as e:
            logger.error(f"Error connecting to prometheus server: {e}")
        
        # Initialize base class with namespace
        super().__init__(namespace)
        
        # Get list of pods and services using inherited methods
        self.pods = self.get_pods_list()
        self.services = self.get_services_list()
    
    def get_pod_metrics(self, pod_name: str) -> Dict[str, Any]:
        """
            Get all metrics (no Istio) for given pods - INSTANT VALUES ONLY.
            
            Args:
                pod_name (str): Pod name
            
            Returns:
                dict: {resource_info, metrics: {metric_name: current_value}}
        """
        
        all_metrics = self.normal_metrics + self.network_metrics
        # Remove duplicates
        all_metrics = list(set(all_metrics))
        
        results = {
            "resource_type": "pod",
            "resource_namespace": self.namespace,
            "resource_name": pod_name,
            "metrics": {}
        }

        # Check if the pod exists
        if pod_name not in self.pods:
            results["error"] = f"The pod {pod_name} does not exist in the {self.namespace} namespace."
            return results

        for metric in all_metrics:
            try:
                # Instant query
                query = f'{metric}{{namespace="{self.namespace}", pod=~".*{pod_name}.*"}}'
                data = self.prometheusClient.custom_query(query=query)
                
                if data:
                    # Extract just the value from first result
                    if len(data) > 0 and 'value' in data[0]:
                        results["metrics"][metric] = float(data[0]['value'][1])
                    else:
                        results["metrics"][metric] = None
                else:
                    results["metrics"][metric] = None
                    
            except Exception as e:
                results["metrics"][metric] = f"Error: {str(e)}"

        return results
    
    def get_pod_usage(self, pod_name: str, minutes: Optional[int] = None) -> Dict[str, Any]:
        """
            What a pod uses, as rates and sizes: now, or as a series over the last `minutes`, never before data_start_us.

            Application containers are summed, without the pause container and the pod total that cAdvisor also exports.
            The definitions are those of the anomaly models (anomaly/build.py).
        """
        result: Dict[str, Any] = {"pod": pod_name}
        # Check if the pod exists
        if pod_name not in self.pods:
            result["error"] = f"The pod {pod_name} does not exist in the {self.namespace} namespace."
            return result

        # The first point's rates look RATE_WINDOW_S further back
        seconds = seconds_back(minutes, RATE_WINDOW_S if data_start_us() else 0) if minutes else 60
        points = min(MAX_POINTS, max(1, seconds // 60))
        step = seconds // points
        # The last point is now. Prometheus answers at start, start + step, ...: whole seconds keep the two in line
        end = datetime.fromtimestamp(int(datetime.now().timestamp()))
        start = end - timedelta(seconds=(points - 1) * step)
        times = [int(start.timestamp()) + i * step for i in range(points)]

        def read(query: str) -> List[Optional[float]]:
            data = self.prometheusClient.custom_query_range(query=query, start_time=start, end_time=end, step=f"{step}s")
            values = {round(float(t)): float(v) for t, v in data[0]["values"]} if data else {}
            return [float(f"{values[t]:.3g}") if t in values else None for t in times]

        try:
            usage = {name: read(usage_query(name, self.namespace, pod_name, max(step, RATE_WINDOW_S))) for name in USAGE}
            limits = {name: read(query.replace("POD,", f'namespace="{self.namespace}", pod="{pod_name}",'))[-1] for name, query in LIMITS.items()}
        except Exception as e:
            logger.error(f"Error querying Prometheus: {e}")
            result["error"] = f"Failed to read the metrics from Prometheus: {e}"
            return result

        utc = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M:%S")
        if minutes:
            result.update(first_point_utc=utc(times[0]), last_point_utc=utc(times[-1]), step_s=step)
        else:
            result["time_utc"] = utc(times[-1])
        result["metrics"] = {name: values if minutes else values[-1] for name, values in usage.items() if any(v is not None for v in values)}
        result["limits"] = {name: value for name, value in limits.items() if value} or "none set"
        if not result["metrics"]:
            result["info"] = "Prometheus has no data for this pod in this window: it was not running, or it has just started."
        return result

    def get_pod_triage_metrics(self, pod_name: str) -> Dict[str, Any]:
        """
        Performs a simple triage based on universal, instant metrics without pod specs.

        This function checks for clear, high-confidence anomaly signals that do not require
        knowledge of the pod's resource limits. It's designed for a quick first-pass
        health check.

        Args:
            pod_name (str): The name of the pod to triage.

        Returns:
            dict: A dictionary containing the triage result.
                  {'is_anomalous': bool, 'reasons': [str], 'checked_metrics': {}}
        """
        pod_data = self.get_pod_metrics(pod_name)
        
        triage_result = {
            "pod_name" : pod_name,
            "is_anomalous": False,
            "reasons": [],
            "checked_metrics": pod_data.get("metrics", {})
        }

        if "error" in pod_data:
            triage_result["is_anomalous"] = True
            triage_result["reasons"].append(pod_data["error"])
            return triage_result

        metrics = pod_data.get("metrics", {})

        # Triage Rule 1: Thread Saturation
        threads = metrics.get("container_threads")
        threads_max = metrics.get("container_threads_max")
        if threads is not None and threads_max is not None and threads_max > 0:
            thread_ratio = threads / threads_max
            if thread_ratio > 0.95:
                triage_result["is_anomalous"] = True
                triage_result["reasons"].append(
                    f"CRITICAL: Thread usage is at {thread_ratio:.2%} of the maximum ({int(threads)}/{int(threads_max)}). Application may hang or crash."
                )

        # Triage Rule 2: High CPU Load
        cpu_load = metrics.get("container_cpu_load_average_10s")
        if cpu_load is not None and cpu_load > 10.0:
            triage_result["is_anomalous"] = True
            triage_result["reasons"].append(
                f"WARNING: High CPU load average of {cpu_load:.2f}. The CPU is likely saturated, causing high latency."
            )

        # Triage Rule 3: Network Errors & Drops
        # This checks if any errors have occurred during the pod's lifetime.
        network_checks = {
            "container_network_receive_errors_total": "receive errors",
            "container_network_transmit_errors_total": "transmit errors",
            "container_network_receive_packets_dropped_total": "dropped received packets",
            "container_network_transmit_packets_dropped_total": "dropped transmitted packets",
        }
        for metric, description in network_checks.items():
            value = metrics.get(metric)
            if value is not None and value > 1:
                triage_result["is_anomalous"] = True
                triage_result["reasons"].append(
                    f"INFO: Pod has a history of {int(value)} network {description}."
                )

        return triage_result