from mcp.server.fastmcp import FastMCP
import logging
import sys
import os
from pydantic import Field
from typing import Literal, Optional
from typing_extensions import Annotated
from api.config_manager import ConfigManager
from api.prometheus_api import PrometheusAPI
from api.log_api import LogAPI
from api.jaeger_api import JaegerAPI
from api.datagraph import DataGraph

# Global instances - initialized lazily
prometheus_api = None
datagraph = None
log_api = None
jaeger_api = None

def get_apis():
    """Get or create all API instances using singleton pattern"""
    config_manager = ConfigManager()
    config = config_manager.config
    
    global prometheus_api, datagraph, log_api, jaeger_api
    
    if prometheus_api is None:
        prometheus_api = PrometheusAPI(config.prometheus_url, config.target_namespace)
    if datagraph is None:
        datagraph = DataGraph(config.neo4j_uri, config.neo4j_user, config.neo4j_password)
    if log_api is None:
        log_api = LogAPI(config.target_namespace)
    if jaeger_api is None:
        jaeger_api = JaegerAPI(config.jaeger_url)
    
    return prometheus_api, datagraph, log_api, jaeger_api

def get_prometheus_api():
    """Get or create the PrometheusAPI instance"""
    prometheus_api, _, _, _ = get_apis()
    return prometheus_api

def get_datagraph():
    """Get or create the DataGraph instance"""
    _, datagraph, _, _ = get_apis()
    return datagraph

def get_log_api():
    """Get or create the LogAPI instance"""
    _, _, log_api, _ = get_apis()
    return log_api

def get_jaeger_api():
    """Get or create the JaegerAPI instance"""
    _, _, _, jaeger_api = get_apis()
    return jaeger_api

mcp = FastMCP("Cluster API MCP")

NETWORK_NOTE = "Zero network errors and drops does not rule out a network fault: loss, delay and corruption on the path leave these counters at 0. Check the traces."

def usage(resource_name: str, resource_type: str, minutes: Optional[int] = None) -> dict:
    """Usage of a pod, or of every pod behind a service"""
    api = get_prometheus_api()
    if resource_type == "pod":
        return {**api.get_pod_usage(resource_name, minutes), "note": NETWORK_NOTE}
    pods = api.get_pods_from_service(resource_name)
    if not pods["pods"]:  # unknown service, or no pod behind it: the answer says which
        return pods
    return {"service_name": resource_name, "pods": [api.get_pod_usage(pod["pod_name"], minutes) for pod in pods["pods"]], "note": NETWORK_NOTE}

@mcp.tool(
    title="get_metrics",
    description="Retrieve what a Kubernetes pod or service uses now, from Prometheus: CPU cores (total, user, system), CPU throttling, memory, threads, network traffic, errors and drops, and its CPU and memory limits when set. Rates are per second over the last two minutes. Use get_metrics_range to compare with earlier values.",
)
def get_metrics(
    resource_name: Annotated[str, Field(description="The exact name of the Kubernetes resource to retrieve metrics for.")],
    resource_type: Annotated[Literal["pod","service"], Field(description="Type of Kubernetes resource. 'pod' returns metrics for a single pod. 'service' returns the metrics of each pod behind the service.")]
        
) -> dict:
    """Get the current Prometheus metrics of a pod or service"""
    return usage(resource_name, resource_type)

@mcp.tool(
    title="get_metrics_range",
    description="Retrieve the same metrics as get_metrics as series over the last minutes, at most 30 points, oldest first, with the time of the first and last point. null marks a point without data."
)  
def get_metrics_range(
    resource_name: Annotated[str, Field(description="The exact name of the Kubernetes resource to retrieve metrics for.")],
    resource_type: Annotated[Literal["pod","service"], Field(description="Type of Kubernetes resource. 'pod' returns metrics for a single pod. 'service' returns the metrics of each pod behind the service.")],
    time_range_minutes: Annotated[int, Field(description="The time range in minutes to retrieve historical metrics from now. Must be at least 1 minute.", ge=1)]
) -> dict:
    """Get historical Prometheus metrics for a resource over a specified time range from now"""
    return usage(resource_name, resource_type, time_range_minutes)

@mcp.tool(
    title="get_pods_from_service",
    description="Retrieve all Kubernetes pods that belong to a specific service: name, phase, ready containers, restarts and, for a container that is not running, the reason (CrashLoopBackOff, ImagePullBackOff, Unschedulable...). The phase alone can say Running for a pod that keeps crashing."
)
def get_pods_from_service(
    service_name: Annotated[str, Field(description="The exact name of the Kubernetes service to find associated pods for.")]
) -> dict:
    """Get all the pods associated with a specific service"""
    api = get_prometheus_api()
    return api.get_pods_from_service(service_name)

@mcp.tool(
    title="get_cluster_overview",
    description="Get a comprehensive overview of the Kubernetes cluster including all pods and services. Returns counts and complete lists for cluster analysis."
)
def get_cluster_pods_and_services() -> dict:
    """Get the complete list of all pods and services in the target Kubernetes namespace"""
    api = get_prometheus_api()
    pods = api.get_pods_list()
    services = api.get_services_list()
    return {
        "namespace": api.namespace,
        "pods": pods,
        "services": services,
        "summary": f"Found {len(pods)} pods and {len(services)} services in namespace '{api.namespace}'"
    }

def unknown_name(graph: DataGraph, name: str) -> Optional[dict]:
    names = graph.get_names()
    if name in names:
        return None
    return {"error": f"'{name}' is not in the service graph. Known names: {', '.join(names) or 'none'}", "service": name}

@mcp.tool(
    title="get_services_used_by",
    description="Return the services that the given service calls to complete its tasks (services_used) and the services that depend on it (used_by). It accepts databases and caches too: they call no service, and used_by lists the services that use them."
)
def get_services_used_by(
    service: Annotated[str, Field(description="The name of the service, database or cache to analyze.")]
) -> dict:
    """Return the services that the given service calls and those that depend on it"""
    graph = get_datagraph()
    services_used, used_by = graph.get_services_used_by(service), graph.get_used_by(service)
    return unknown_name(graph, service) or {
        "service": service,
        "services_used": services_used,
        "used_by": used_by,
        "summary": f"'{service}' calls {len(services_used)} services and {len(used_by)} services depend on it"
    }

@mcp.tool(
    title="get_dependencies",
    description="Retrieve the databases and caches that the given service uses, with their type, and the services that depend on it (used_by)."
)
def get_dependencies(
    service: Annotated[str, Field(description="The name of the service to analyze for its infrastructure dependencies.")]
) -> dict:
    """Retrieves all dependencies (databases, external services, etc.) for a specified service"""
    graph = get_datagraph()
    dependencies, used_by = graph.get_dependencies(service), graph.get_used_by(service)
    return unknown_name(graph, service) or {
        "service": service,
        "dependencies": dependencies,
        "used_by": used_by,
        "summary": f"'{service}' uses {len(dependencies)} databases and caches and {len(used_by)} services depend on it"
    }

@mcp.tool(
    title="get_logs",
    description="Retrieve logs from a Kubernetes pod or service with optional filtering for important messages."
)
def get_logs(
    resource_name: Annotated[str, Field(description="The exact name of the Kubernetes resource to retrieve logs from.")],
    resource_type: Annotated[Literal["pod","service"], Field(description="Type of Kubernetes resource. 'pod' returns logs for a single pod. 'service' returns logs for all pods behind the service.")],
    tail: Annotated[int, Field(description="Number of recent log lines to retrieve.", ge=1)] = 100,
    important: Annotated[bool, Field(description="If True, filter logs to only include lines with ERROR, WARN, or CRITICAL keywords.")] = True,
) -> str:
    """Retrieves the last log entries of a pod or service with optional filtering for important messages"""
    log_api_instance = get_log_api()
    
    if resource_type == "pod":
        return log_api_instance.get_pod_logs(resource_name, tail, important)
    else:
        # Get pods from service first
        api = get_prometheus_api()
        pods = api.get_pods_from_service(resource_name)
        
        if "error" in pods.keys():
            return f"Error getting pods for service '{resource_name}': {pods['error']}"
        
        # Collect logs from all pods in the service
        service_logs = f"=== Logs for service '{resource_name}' ===\n\n"
        
        for pod in pods["pods"]:
            pod_logs = log_api_instance.get_pod_logs(pod["pod_name"], tail, important)
            service_logs += f"--- Pod: {pod['pod_name']} ---\n"
            service_logs += pod_logs
            service_logs += "\n\n"
        
        return service_logs

@mcp.tool(
    title="get_traces",
    description="Retrieve the most recent traces of a service, at most 20, grouped by what to look at. Each group reports how many traces it holds, when the newest one started (compare it with the end of the window: a service that stopped answering has only old traces) and, in look_at, where their failure starts or, for traces without errors, where most of their time goes: the problem, the service, the service it calls, the operation, how long the caller waited (duration_ms), whether the callee was reached (reached_callee) and how long it worked (callee_worked_ms). A caller that waited much longer than the callee worked, or a callee never reached, points at the network or at the callee's availability. Network faults often cause slow traces and no errors: search with min_duration_ms too, not only with only_errors. Use get_trace with one of the trace_ids for the full call tree."
)
def get_traces(
        service_name: Annotated[str, Field(description="The name of the service for which to retrieve traces. Databases and caches are not traced: use the services that call them.")],
        only_errors: Annotated[bool, Field(description="If True, return only traces where a span of this service failed.")] = False,
        min_duration_ms: Annotated[Optional[int], Field(description="If set, return only traces where a span of this service lasted at least this many milliseconds, e.g. 500.", ge=1)] = None,
        minutes: Annotated[int, Field(description="How many minutes back from now to search.", ge=1, le=60)] = 5
) -> dict:
    """Get the most recent traces of a service, grouped by the call or service to look at"""
    return get_jaeger_api().get_processed_traces(service_name, lookback=f"{minutes}m", only_errors=only_errors, min_duration_ms=min_duration_ms,
                                                 dependencies=get_datagraph().get_dependencies)

@mcp.tool(
    title="get_trace",
    description="Retrieve one trace by its trace ID as a call tree: one line per span, indented under its caller, with service, kind, operation, start offset, duration, status, error message and NO ANSWER on calls that the callee never recorded."
)
def get_trace(
    trace_id: Annotated[str, Field(description="The unique trace ID to retrieve detailed information for.")]
) -> dict:
    """Get the call tree of a specific trace by trace ID"""
    result = get_jaeger_api().get_trace_tree(trace_id, get_datagraph().get_dependencies)
    if result is None:
        return {"error": f"Trace with ID '{trace_id}' not found"}
    return result

if __name__ == "__main__":
    config_manager = ConfigManager()
    config = config_manager.config
    logging.info(f"Target namespace: {config.target_namespace}")
    
    # Determine transport mode with priority: CLI arg > environment variable > default
    # Default: stdio (works with langchain-mcp-adapters subprocess spawning)
    # Alternative: streamable-http (works with pre-running HTTP server on localhost:8000)
    transport = "stdio"
    
    # Check environment variable first: MCP_TRANSPORT=stdio|http|streamable-http
    env_transport = os.environ.get("MCP_TRANSPORT", "").lower()
    if env_transport:
        # Normalize "http" to "streamable-http"
        if env_transport == "http":
            env_transport = "streamable-http"
        if env_transport in ("stdio", "streamable-http"):
            transport = env_transport
            logging.info(f"Transport set from MCP_TRANSPORT env var: {transport}")
    
    # Check command-line arguments: --transport stdio|http|streamable-http
    # This takes precedence over environment variable
    if "--transport" in sys.argv:
        idx = sys.argv.index("--transport")
        if idx + 1 < len(sys.argv):
            arg_transport = sys.argv[idx + 1].lower()
            # Normalize "http" to "streamable-http"
            if arg_transport == "http":
                arg_transport = "streamable-http"
            if arg_transport in ("stdio", "streamable-http"):
                transport = arg_transport
                logging.info(f"Transport set from CLI argument: {transport}")
    
    logging.info(f"Starting MCP server with transport: {transport}")
    mcp.run(transport=transport)