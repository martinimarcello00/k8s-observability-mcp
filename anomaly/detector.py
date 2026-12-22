"""Orcrist on a running app: every 30 s it reads Prometheus and Jaeger, and at the first new alarm it writes the
informative graph (anomaly/cards.py) the agents start from.

    PYTHONPATH=. python -m anomaly.detector hotel --out snapshot.json [--load-start UNIX_TIME]

Start it with the load. The namespace and the addresses come from the MCP server's variables (TARGET_NAMESPACE,
PROMETHEUS_SERVER_URL, JAEGER_URL). It watches from SETTLE_S after the load starts (the warm-up of evaluate.py) and gives
its snapshot at the first new alarm, or after WAIT_S without one: then the agents that start from it stop there, without a fault.

It then keeps watching for FOLLOW_S while the agents work. The snapshot stays as it was; the same file gains "since": the
services that entered or left alarm after it. Later alarms join the open investigation, they do not start another one.

With --latest it also writes, at every step after the settle, what it reads at that step: the ranking and the graph around
its first services, as a snapshot at the end of a wait would be. The MCP tool get_anomalies gives that reading to the agents
that ask for it, as an inference on demand at most one step old. Its values are compared with the normal window of the
first alarm, the one of the snapshot, kept for this; before any alarm, with the minutes before the reading. The normal
window starts STEP_S after the load starts.

A process apart from the MCP server, which starts again at every tool call and runs where torch is not installed. Whoever
reads the snapshot (the runner, the triage, the MCP tool) sees the same numbers.

The features, the model, the thresholds, the rules and the ranking are the functions of the offline evaluation. Only the
reading differs: the step that ends at t is read DELAY_S later, so a request still open then is not in it, and an offline
run knows how long it lasted. anomaly/replay.py measures what that changes on the dev runs.

When Prometheus or Jaeger does not answer, the step is not judged and the next one reads it again: a fault of the
monitoring must not look like a service that is gone.
"""
import argparse
import json
import logging
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests

from anomaly import build, cards, inputs, trace_channels, typed
from anomaly.models import evaluate as ev

logger = logging.getLogger(__name__)

STEP_S = 30
DELAY_S = 30  # cAdvisor is scraped every 15 s and the services send their spans in batches: by then the step is complete
SETTLE_S = ev.WARMUP_S
WAIT_S = 300
FOLLOW_S = 1800  # longer than an investigation; the runner stops the detector before, with the agents
STEPS = 10  # steps of metrics computed again at each step
EXACT = 5  # of these, the last ones are judged: the first have no step before them for changes, persistence and starts
KEEP_S = cards.LOOKBACK_S + cards.BASE_S + EXACT * STEP_S  # spans kept, for the graph's normal
MODEL = "orcrist-AC-TM"
SPECS = [f for f in build.FEATURES if f[0] in inputs.B0]
BASE = [f[0] for f in SPECS]
# the datagraph, the gateway the requests enter from, the share of them traced (experiments_runner/collect_dataset.py)
APPS = {"hotel": ("hotel-reservation-datagraph.txt", "frontend", 1.0), "social": ("social-network-datagraph.txt", "nginx-thrift", 0.6)}
BLOCK_S, MAX_TRACES = 10, 5000  # a Jaeger search, as the collector's: a longer one holds the store and loses spans


class NoData(Exception):
    """The monitoring does not answer, or answers with nothing."""


class Cluster:
    """The live app: what the detector reads, over HTTP and the Kubernetes API."""

    def __init__(self, entry):
        from api.config_manager import ConfigManager
        self.config, self.entry = ConfigManager().config, entry

    def get(self, url, params):
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()
        return response.json()["data"] or []

    def series(self, metric, start, now):
        """The samples of a metric with their real times, which are irregular: no query_range and no fixed step."""
        query = f'{metric}{{namespace="{self.config.target_namespace}"}}[{math.ceil(now - start)}s]'
        return self.get(f"{self.config.prometheus_url}/api/v1/query", {"query": query, "time": now})["result"]

    def traces(self, start, end):
        for a in range(int(start), int(end), BLOCK_S):
            found = self.get(f"{self.config.jaeger_url}/api/traces", {"service": self.entry, "limit": MAX_TRACES,
                                                                      "start": a * 10**6, "end": min(a + BLOCK_S, int(end)) * 10**6})
            if len(found) == MAX_TRACES:
                logger.warning("Jaeger block %s is full: its oldest traces are missing", a)
            yield from found

    def logs(self, start):
        from api.log_api import LogAPI
        api, since = LogAPI(self.config.target_namespace), math.ceil(time.time() - start)
        try:
            pods = api.k8s_client.list_namespaced_pod(api.namespace).items
        except Exception as e:  # without logs the graph would say that nobody logged an error: the next step tries again
            raise NoData(f"Kubernetes does not answer: {e}") from e

        def read(pod, container, **options):
            try:
                return [f"{t} {line}" for t, line in api.read_lines(pod, container, since_seconds=since, **options)]
            except Exception as e:  # a container that has not started has no log, a dead one may be gone
                logger.info("No log of %s: %s", pod, e)
                return []

        def containers():
            for pod in pods:
                for c in pod.status.container_statuses or []:
                    dead = read(pod.metadata.name, c.name, previous=True) if c.restart_count else []
                    lines = read(pod.metadata.name, c.name)
                    yield pod.metadata.name, c.name, True, dead
                    yield pod.metadata.name, c.name, False, [] if lines == dead else lines  # CrashLoopBackOff: the same log twice
        return typed.log_table(containers())


class Detector:
    """One app watched from its load's start. source gives series, traces and logs: a Cluster, or a recorded run."""

    def __init__(self, app, source, load_start, settle=SETTLE_S, wait=WAIT_S):
        from anomaly.models.orcrist.model import load
        graph, _, self.sampling = APPS[app]
        self.app, self.source, self.load_start = app, source, load_start
        self.after, self.until = load_start + settle, load_start + settle + wait
        self.graph = ev.REPO / "service-graph" / graph
        self.model, self.services, self.thr = load(ev.REPO / "results" / f"{MODEL}-B0" / app / "model.pt")
        assert self.services == build.datagraph_services(self.graph), f"{MODEL} was trained on other services"
        self.lag = np.concatenate([inputs.lags(self.services, store_delta=inputs.STORE_DELTA[app]),
                                   np.zeros((len(self.services), len(inputs.TRACE)), int)], 1)
        self.learned, self.served, self.called = {}, set(), set()  # who answers each operation, the nodes seen so far
        self.spans, self.x_trace, self.read = pd.DataFrame(columns=typed.SPAN_FIELDS), {}, None
        self.log_lines, self.logs_at, self.logs_failed = typed.log_table([]), None, None
        self.t_alarm, self.latest = None, None  # latest: where keep() writes each step's reading
        self.t_first, self.normal, self.normal_traces = None, None, set()  # the first alarm, also after the snapshot: see freeze

    def metrics(self, grid, now):
        series = {m: self.source.series(m, grid[0] - 3 * STEP_S, now) for _, m, *_ in SPECS}
        if not any(s for m, s in series.items() if m.startswith("container_")):
            raise NoData("Prometheus has no container series for the app")
        return build.channels(series.get, SPECS, self.services, grid, STEP_S)

    def traces(self, t):
        """Reads the requests that started since the last step read and computes its features. One still open is never read
        again: on the dev runs a second reading gave the same alarms and the same graphs, for twice the load on Jaeger."""
        start = max(self.read or t - STEP_S, t - KEEP_S)
        new = typed.span_table(self.source.traces(start, t))
        old = self.spans[(self.spans.start_us > (t - KEEP_S) * 1e6) & ~self.spans.trace.isin(new.trace.unique())]
        self.spans = pd.concat([d for d in (old, new) if len(d)] or [new], ignore_index=True)
        if not len(self.spans):
            raise NoData(f"Jaeger has no request to {APPS[self.app][1]}")
        steps = np.arange(start + STEP_S, t + 1, STEP_S)
        s = typed.add_callees(self.spans[self.spans.start_us > start * 1e6], self.graph, self.learned)
        client = s[(s.kind == "client") & (s.callee != "")]
        self.learned |= client.drop_duplicates(["service", "operation"]).set_index(["service", "operation"]).callee.to_dict()
        self.served |= set(s.service[(s.kind == "server") | (s.parent == "")])
        self.called |= set(client.callee)
        x = np.full((len(steps), len(self.services), len(inputs.TRACE)), np.nan)
        if len(s):
            x = trace_channels.features(s, steps, STEP_S, self.sampling, self.services)
        for feature, known in (("rps", self.served), ("calls_in", self.called)):  # no request at a node seen before: 0, not a gap
            c = x[:, :, inputs.TRACE.index(feature)]
            c[np.isnan(c) & np.isin(self.services, list(known))[None]] = 0
        self.x_trace |= dict(zip(steps, x))
        self.read = t

    def logs(self, now):
        """Reads the pods' log lines written since the last read and keeps the error ones, the only ones the graph shows.
        Kubernetes keeps only the last dead instance of a container: read once at the snapshot, a container in a crash loop
        has lost the lines of its earlier crashes, and its last one often comes after the snapshot (live, 21/12)."""
        start = self.load_start if self.logs_at is None else self.logs_at - STEP_S  # overlap: a line written during the last read
        try:
            new = self.source.logs(start)
        except NoData as e:  # the next read starts from the last good one; a snapshot waits for it
            self.logs_failed = str(e)
            return
        new = new[new.level.isin(cards.BAD)]
        # a line read while its instance lived and again once it died is the same line
        self.log_lines = pd.concat([d for d in (self.log_lines, new) if len(d)] or [new], ignore_index=True).drop_duplicates(
            ["pod", "container", "t", "message"])
        self.logs_at, self.logs_failed = now, None

    def observe(self, t, now):
        """Reads the step that ends at t and judges the last STEPS: a run of evaluate.py, its scores and alarms included."""
        self.traces(t)
        grid = np.arange(t - (STEPS - 1) * STEP_S, t + 1, STEP_S, dtype=float)
        x, every = self.metrics(grid, now), np.ones((len(self.services), len(BASE)), bool)  # training has every cell of B0
        unread = np.full((len(self.services), len(inputs.TRACE)), np.nan)
        xt = np.stack([self.x_trace.get(g, unread) for g in grid])
        r = SimpleNamespace(id=self.app, t=grid, services=self.services, targets=[], t_inject=None, lag=self.lag,
                            X=np.concatenate([inputs.prepare(x, BASE, exists=every, lag=self.lag[:, :len(inputs.B0)]),
                                              inputs.prepare_traces(xt, list(inputs.TRACE))], 2), absent=ev.absent(x, BASE, every))
        ev.score_runs(self.model, [r])
        r.state = None  # its healthy maximum is not in the model's file, and the graph does not show it
        ev.set_alarms([r], *self.thr)
        return r

    def step(self, t, now):
        """The snapshot once there is one to give: RANK_STEPS into the first alarm that begins after the settle, as
        evaluate.py ranks it, or at the end of the wait. None before. An alarm already on at the end of the settle is old."""
        r = self.observe(t, now)
        self.logs(now)
        if self.t_alarm is None:
            new = ev.starts(r.alarm[ev.VARIANTS[-1]]).any(1) & (r.t > max(self.after, t - EXACT * STEP_S))
            if new.any():
                self.t_alarm = float(r.t[new.argmax()])
                self.freeze(self.t_alarm)
        self.keep(r, t)
        if self.t_alarm is None:
            return self.snapshot(r, len(r.t) - ev.RANK_STEPS, t) if t >= self.until else None
        a = max(0, int(round((self.t_alarm - r.t[0]) / STEP_S)))  # below 0: nothing read for minutes after the alarm
        return self.snapshot(r, a, self.t_alarm) if len(r.t) - a >= ev.RANK_STEPS else None

    def freeze(self, t_alarm):
        """Keeps the requests of the normal window of the first alarm, which the spans kept (KEEP_S) would lose: after the
        alarm a reading compares with the time before the fault, not with the minutes before it (live, 22/12: a p95 of
        603 ms read against a normal of 603 ms). An alarm EXACT steps old still has its whole window in the spans."""
        if self.t_first is not None:
            return
        start = self.spans.groupby("trace").start_us.transform("min") / 1e6
        t0 = t_alarm - cards.LOOKBACK_S
        self.t_first, self.normal = t_alarm, self.spans[(start > t0 - cards.BASE_S) & (start <= t0)]
        self.normal_traces = set(self.normal.trace)

    def keep(self, r, t):
        """Writes the reading of the step that ends at t, for get_anomalies: the last step against the normal of the first
        alarm, or before any alarm against the minutes before it. A step without logs keeps the last reading."""
        if self.latest is None or t < self.after:  # in the settle the model is still warming up
            return
        try:
            found = self.snapshot(r, len(r.t) - ev.RANK_STEPS, t if self.t_first is None else self.t_first)
        except NoData as e:
            logger.warning("Reading %s not kept: %s", t, e)
            return
        found["graph"]["alarm"] = any(x["in_alarm"] for x in found["ranking"])  # now, not since the settle
        save(found | {"t": t}, self.latest)

    def snapshot(self, r, a, t_alarm):
        if self.logs_failed:  # without logs the graph would say that nobody logged an error: the next step tries again
            raise NoData(self.logs_failed)
        t = float(r.t[a + ev.RANK_STEPS - 1])
        spans = self.spans if self.normal is None else pd.concat([self.normal, self.spans[~self.spans.trace.isin(self.normal_traces)]], ignore_index=True)
        spans = typed.add_callees(spans, self.graph, self.learned)
        ranking = ev.ranking(r, a, self.model.features, len(self.services))
        # normal from STEP_S after the load starts: on a healthy Social run the first step was faster (home-timeline p95 1.7 ms, then 3.3)
        g = cards.graph(ranking, spans, self.log_lines, self.graph, float(t_alarm), t, self.sampling, self.load_start + STEP_S)
        g["alarm"] = self.t_alarm is not None  # at the end of the wait a service may still be in an old alarm
        return {"app": self.app, "ranking": ranking, "graph": g, "text": cards.render(g)}


def watch(detector, clock=time.time, sleep=time.sleep):
    """Steps the detector through time until it gives a snapshot; one without a graph when the monitoring never answered."""
    t = math.ceil(detector.load_start / STEP_S + 1) * STEP_S
    while True:
        sleep(max(0.0, t + DELAY_S - clock()))
        try:
            found = detector.step(t, clock())
        except (requests.RequestException, NoData) as e:
            logger.warning("Step %s not read: %s", t, e)
            found = {"app": detector.app, "graph": None, "text": f"The detector has no data: {e}"} if t >= detector.until + 2 * STEP_S else None
        if found:
            return found
        t += STEP_S


def follow(detector, found, until, clock=time.time, sleep=time.sleep):
    """Steps on after the snapshot and yields it at each step with "since": who entered or left alarm (the text), and the
    degrees of who is in alarm now (for the analysis). A step the monitoring does not answer is read with the next one."""
    last, changes = found["graph"]["t_snap"], []
    on = {r["service"] for r in found["ranking"] if r["in_alarm"]}
    for t in range(int(detector.read) + STEP_S, int(until) + 1, STEP_S):
        sleep(max(0.0, t + DELAY_S - clock()))
        try:
            r = detector.observe(t, clock())
        except (requests.RequestException, NoData) as e:
            logger.warning("Step %s not read: %s", t, e)
            continue
        detector.logs(clock())
        alarm = r.alarm[ev.VARIANTS[-1]]
        for k in np.where(r.t > max(last, t - EXACT * STEP_S))[0]:
            now = {s for s, a in zip(r.services, alarm[k]) if a}
            changes += [{"service": s, "t": float(r.t[k]), "in_alarm": s in now} for s in sorted(now ^ on)]
            if now - on:  # an alarm after a snapshot without one: from here readings compare with the time before it
                detector.freeze(float(r.t[k]))
            on = now
        detector.keep(r, t)
        last = t
        degrees = {s: round(float(n), 2) for s, n, a in zip(r.services, r.norm[-1], alarm[-1]) if a}
        yield found | {"since": {"t": t, "changes": list(changes), "in_alarm": degrees, "text": cards.render_since(t, changes)}}


def save(found, path):
    part = path.with_name(path.name + ".part")  # whoever reads the file never gets half of it
    part.write_text(json.dumps(found, indent=1))
    os.replace(part, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("app", choices=APPS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--load-start", type=float, default=time.time(), help="when the load started, unix seconds (default: now)")
    p.add_argument("--settle", type=float, default=SETTLE_S)
    p.add_argument("--wait", type=float, default=WAIT_S)
    p.add_argument("--follow", type=float, default=FOLLOW_S, help="seconds watched after the snapshot (0: end there)")
    p.add_argument("--latest", type=Path, help="where to write each step's reading, for get_anomalies")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    detector = Detector(a.app, Cluster(APPS[a.app][1]), a.load_start, a.settle, a.wait)
    detector.latest = a.latest
    found = watch(detector)
    save(found, a.out)
    print(found["text"], flush=True)
    if found["graph"]:
        for found in follow(detector, found, detector.read + a.follow):
            save(found, a.out)


if __name__ == "__main__":
    main()
