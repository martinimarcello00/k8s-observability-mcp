"""Does the detector see live what the evaluation saw offline? It replays recorded runs through anomaly/detector.py.

    PYTHONPATH=. python -m anomaly.replay hotel [--runs dev/net_delay_search_hotel_res__r1 ...] [--workers 8] [--out results/online]

The detector runs on a fake clock over the raw files of the collector, which give at each instant only what existed then:
a sample SCRAPE_S after its time, a span BATCH_S after its end, and a request only once its gateway span is stored,
because Jaeger finds a request by the service searched. The reference is the protocol of evaluate.py on the built dataset.
By default the dev faults and one healthy val session: the test is never read.

Written to OUT/<app>.csv, one row per run: the first new alarm after the injection, offline and online (minutes), the
first 3 of the ranking RANK_STEPS into it, whether a target is there, the graph given to the agents, and the share of
model inputs that differ.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from anomaly import build, detector, inputs
from anomaly.models import evaluate as ev

SCRAPE_S, BATCH_S = 15, 5
OFF = 1e-3  # two inputs (log1p units) further apart than this differ


class Recorded:
    """A run of the collector, read as detector.Cluster reads the live app. now: the instant it stands at."""

    def __init__(self, raw, built, entry):
        self.raw, self.entry, self.now = Path(raw), entry, 0.0
        self.blocks = {int(p.name.split(".")[0]): p for p in (self.raw / "jaeger").glob("*.json.gz")}
        self.series_of = lru_cache(None)(partial(build.exported, self.raw))
        self.block = lru_cache(12)(lambda a: json.loads(gzip.open(self.blocks[a]).read()))
        self.lines = pd.read_csv(f"{built}.logs.csv.gz", keep_default_na=False)

    def series(self, metric, start, now):
        cut = [{"metric": s["metric"], "values": [v for v in s["values"] if start < float(v[0]) <= self.now - SCRAPE_S]}
               for s in self.series_of(metric) or []]
        return [s for s in cut if s["values"]]

    def traces(self, start, end):
        for a in sorted(self.blocks):
            if start - detector.BLOCK_S < a < end:
                for t in self.block(a):
                    stored = [s for s in t["spans"] if s["startTime"] + s["duration"] <= (self.now - BATCH_S) * 1e6]
                    if any(start * 1e6 <= s["startTime"] <= end * 1e6 and t["processes"][s["processID"]]["serviceName"] == self.entry
                           for s in stored):
                        yield {**t, "spans": stored}

    def logs(self, start):
        return self.lines[(self.lines["t"] >= start) & (self.lines["t"] <= self.now)]


def differ(a, b):
    """Share of the cells that differ, a gap against a value included."""
    return float(((np.isnan(a) != np.isnan(b)) | (np.abs(np.nan_to_num(a - b)) > OFF)).mean())


def replay(app, data, off):
    """One run. off: the same run from evaluate.load, scored, with its alarms."""
    import torch
    torch.set_num_threads(1)
    run, v, n = "/".join(off.id.split("/")[-2:]), ev.VARIANTS[-1], len(inputs.B0)
    built = data / "built" / app / run
    t_load = json.loads(Path(f"{built}.json").read_text())["t_workload"]
    after = off.t_inject or t_load + detector.SETTLE_S
    source = Recorded(build.last_valid_attempt(data / "raw" / app / run), built, detector.APPS[app][1])
    d = detector.Detector(app, source, t_load, after - t_load, np.inf)
    last = {}
    d.observe = lambda t, now, real=d.observe: last.setdefault(t, real(t, now))
    found, rows = None, []
    for k, t in enumerate(off.t):
        source.now = t + detector.DELAY_S
        if found is None:
            found = d.step(t, source.now)
        else:
            d.observe(t, source.now)
        r = last.pop(t)
        if t > after:
            rows.append((differ(r.X[-1][:, :n], off.X[k][:, :n]), differ(r.X[-1][:, n:], off.X[k][:, n:]),
                         off.alarm[v][k].any(), r.alarm[v][-1].any()))
    new = ev.starts(off.alarm[v]).any(1) & (off.t > after)
    a, targets = int(new.argmax()), {off.services[i] for i in off.targets}
    offline = (off.t[a], [off.services[i] for i in ev.ranked_at(off, v, a)]) if new.any() else (np.nan, [])
    online = (found["graph"]["t_alarm"], [s["service"] for s in found["ranking"]]) if found else (np.nan, [])
    row = {"run": run, "targets": " ".join(sorted(targets))}
    for what, (t, order) in (("offline", offline), ("online", online)):
        row |= {f"{what} minutes": round((t - after) / 60, 1), f"{what} top 3": " ".join(order[:3]), f"{what} hit": int(bool(targets & set(order[:3])))}
    nodes = sorted(found["graph"]["nodes"]) if found else []
    row |= {"graph services": len(nodes), "target in the graph": int(bool(targets & set(nodes))), "graph": " ".join(nodes)}
    metrics, traces, was, now = np.array(rows, float).T
    return row | {"metrics differ %": round(100 * metrics.mean(), 2), "traces differ %": round(100 * traces.mean(), 2),
                  "traces differ %, worst step": round(100 * traces.max(), 1), "steps": len(rows), "offline steps in alarm": int(was.sum()),
                  "online steps in alarm": int(now.sum()), "same verdict %": round(100 * (was == now).mean(), 1)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("app", choices=detector.APPS)
    p.add_argument("--runs", nargs="+", metavar="KIND/RUN")
    p.add_argument("--data", type=Path, default=build.DATASET)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=ev.REPO / "results" / "online")
    a = p.parse_args(argv)
    from anomaly.models.orcrist.model import load
    model, _, thr = load(ev.REPO / "results" / f"{detector.MODEL}-B0" / a.app / "model.pt")
    runs = ev.load(a.app, a.data / "built", test=False)
    if a.runs:
        runs = [r for r in runs if "/".join(r.id.split("/")[-2:]) in a.runs]
    else:
        runs = [r for r in runs if r.role == "fault-dev"] + [r for r in runs if r.role == "val"][:1]
    ev.score_runs(model, runs)
    ev.set_alarms(runs, *thr)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = []
        for row in pool.map(partial(replay, a.app, a.data), runs):
            rows.append(row)
            print(row, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / f"{a.app}.csv", index=False)


if __name__ == "__main__":
    main()
