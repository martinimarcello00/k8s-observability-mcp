# ☸️ K8s Observability MCP

Small MCP server that lets you explore Kubernetes metrics, logs, traces, and service graph data via simple tools.

- 🐍 Python 3.13
- 📈 Prometheus
- 🔎 Jaeger
- 🕸️ Neo4j
- ☸️ Kubernetes API

## Features

- 📊 Get pod/service metrics (instant and range)
- 📜 Read pod/service logs with important-line filtering
- 🔗 Service map from Neo4j (uses/depends)
- 🧭 Cluster overview (pods and services)
- 🧵 Trace summaries and details from Jaeger

## Requirements

- 🐍 Python 3.13+
- 📦 Poetry
- ☸️ Access to your cluster (kubeconfig on this machine)
- 📈 Prometheus URL
- 🔎 Jaeger URL
- 🕸️ Neo4j URI, user, password

## Setup

- Install (Poetry)

```bash
poetry install
```

- Configure env

```bash
cp .env.example .env
# edit .env with your values
```

## Run

```bash
poetry run python mcp_server.py
```
Then connect with your MCP client to use the tools.


## Tools

### 🔍 **Kubernetes Resource Inspection**

- **`get_pods_from_service(service)`**
  - Returns all pods belonging to a specific service
  - Shows pod names, phase, ready containers, restarts and why a container is not running

- **`get_cluster_pods_and_services()`**
  - Comprehensive cluster overview
  - Lists all pods and services with counts

### 📊 **Metrics & Observability**

- **`get_metrics(resource_name, resource_type)`**
  - Retrieves what a pod or service uses now: CPU cores, throttling, memory, threads, network traffic, errors and drops, and its limits when set
  - Application containers are summed; counters are read as rates over the last two minutes
  - Parameters:
    - `resource_name`: The exact name of the Kubernetes resource
    - `resource_type`: Either "pod" or "service"

- **`get_metrics_range(resource_name, resource_type, time_range_minutes)`**
  - The same metrics as series, at most 30 points, with the time of the first and last point
  - Parameters:
    - `resource_name`: The exact name of the Kubernetes resource
    - `resource_type`: Either "pod" or "service"
    - `time_range_minutes`: Historical lookback in minutes (minimum 1)

- **`get_logs(resource_name, resource_type, minutes=5, important=True)`**
  - Retrieves what a pod or service logged in the last minutes; repeated lines are one message with its count, first and last time
  - Includes the log of a container that died in the window
  - Parameters:
    - `resource_name`: The exact name of the Kubernetes resource
    - `resource_type`: Either "pod" or "service"
    - `minutes`: How many minutes back to read (default: 5)
    - `important`: If true, keep only lines about errors, warnings, refused connections, timeouts (default: true)

### 🔗 **Service Dependencies & Graph**

- **`get_services_used_by(service)`**
  - Returns the services called by the given service, and the services that depend on it
  - Accepts databases and caches too

- **`get_dependencies(service)`**
  - Returns the databases and caches used by a service, and the services that depend on it

### 🧵 **Distributed Tracing**

- **`get_traces(service_name, only_errors=False, min_duration_ms=None, minutes=5)`**
  - Retrieves the most recent traces of a service from Jaeger, at most 20, grouped by what to look at
  - Parameters:
    - `service_name`: The name of the service, as Jaeger knows it (databases and caches are not traced)
    - `only_errors`: If true, return only traces where a span of this service failed (default: false)
    - `min_duration_ms`: If set, return only traces where a span of this service lasted at least this long: network faults often give slow traces and no errors
    - `minutes`: How many minutes back to search (default: 5)
  - Returns, for each group: number of traces, start of the newest one, latency, service sequence, error message, some trace IDs and `look_at`, the one call or service where the failure starts or where the time goes (caller, callee, operation, how long the caller waited, whether the callee was reached and how long it worked)

- **`get_trace(trace_id)`**
  - Retrieves one trace as a call tree, one line per span
  - Parameters:
    - `trace_id`: The unique trace ID to retrieve
  - Includes service, kind, operation, start offset, duration, status, errors, and the calls nobody answered

> With `DATA_START_US` (microseconds since 1970) `get_logs`, `get_traces` and `get_metrics_range` show nothing from before that instant, whatever `minutes` asks: errors of the installation do not pass for the incident. Unset, there is no limit.

### 🚨 **Anomaly Detection**

- **`get_anomalies(service=None)`**
  - What Orcrist, the anomaly detector, saw at its first alarm: the suspected services in order, what moved against the expected values, their neighbours, where failed requests start, new error lines; then the services that entered or left alarm since
  - Parameters:
    - `service`: only the part of the graph around it (default: the whole graph)
  - It reads the file named by `ANOMALY_SNAPSHOT`, written by the detector, a process apart (it needs torch and reads Prometheus and Jaeger every 30 s). Start it with the load: it writes the snapshot at the first new alarm after 5 minutes of settling, or 5 minutes later without one, then for 30 minutes (`--follow`) it adds who entered or left alarm since:

```bash
PYTHONPATH=. poetry run python -m anomaly.detector hotel --out snapshot.json   # or social
```

  - `python -m anomaly.replay hotel` runs the same detector on the recorded dev runs and compares it with the offline evaluation (`results/online`)

## Dataset

- 🗂️ The anomaly-detection dataset that `anomaly/build.py` builds from the AIOpsLab Hotel Reservation and Social
  Network runs. 
  The dataset is composed of 132 runs (63 Hotel & 45 Social) and contains metrics, logs and traces (sampled at 100% for Hotel, 60% for Social).
  [Keeevin16/AIOpsLab-app-collection-Hotel-Social](https://huggingface.co/datasets/Keeevin16/AIOpsLab-app-collection-Hotel-Social)
  (CC BY-NC 4.0).

## Notes

- Uses your default kubeconfig. Set TARGET_NAMESPACE in .env to scope queries.

- 🕸️ Service graph docs: see `service-graph/README.md` for how the Neo4j service graph is built (Jaeger CALLS + static USES), how to load it, and the result image.
