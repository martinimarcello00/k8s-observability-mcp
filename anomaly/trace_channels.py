"""The trace features of built runs as arrays on the grid of their metrics, for the models.

    python -m anomaly.trace_channels BUILT_APP [OUT] [--folders clean dev] [--workers 1]

For every BUILT_APP/<folder>/<run>.spans.csv.gz, OUT/<folder>/traces/<run>.npz (OUT is BUILT_APP by default; a folder of
their own, since the metrics are read as <folder>/*.npz), skipped when newer than its spans:
  x_trace [T, S, F] float32   raw values on the t and services of the run's .npz; NaN where a feature does not exist at
                              that step and node, in the trace gaps of V5 included
  features_trace [F]          inputs.TRACE:
    rps                       requests served per second of real traffic (the sampling scaled out)
    calls_in                  calls received per second, likewise: the only traffic of databases and caches
    calls_per_request, self_*_ms, net_*_ms    typed.time_features; the call graph is used there and nowhere else
    no_span_share             share of the calls received that have no span of the callee
A step apart from the builder: it reads only what the builder wrote, so changing a feature needs no rebuild from raw.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from anomaly import inputs, typed

COLUMNS = ["trace", "span", "parent", "start_us", "duration_us", "service", "kind", "error", "callee", "datastore"]


def features(spans, grid, step, sampling, services, gaps=()):
    """[T, S, len(inputs.TRACE)] from the spans through add_callees."""
    f = (typed.span_features(spans, grid, step, sampling, gaps=gaps).set_index(["t", "service"])
         .join(typed.time_features(spans, grid, step, gaps=gaps).set_index(["t", "service"]), how="outer"))
    f["calls_in"] = f.calls_in / step / sampling
    f["no_span_share"] = f.unanswered_share
    return np.stack([f[c].unstack("service").reindex(index=grid, columns=services).to_numpy(np.float32) for c in inputs.TRACE], axis=2)


def channels(run):
    """The same of one built run (its path without extension)."""
    L, z = json.loads(Path(f"{run}.json").read_text()), np.load(f"{run}.npz")
    spans = pd.read_csv(f"{run}.spans.csv.gz", keep_default_na=False, usecols=COLUMNS,
                        dtype={c: str for c in ("trace", "span", "parent", "callee")})
    gaps = (L.get("V5_traces") or [None, {}])[1].get("trace_gaps") or ()
    return features(spans, z["t"], L["step"], L["trace_sampling"], [str(s) for s in z["services"]], gaps)


def write(out, run):
    target = Path(out, run.parent.name, "traces", f"{run.name}.npz")
    if target.exists() and target.stat().st_mtime > Path(f"{run}.spans.csv.gz").stat().st_mtime:
        return f"{run.parent.name}/{run.name}: up to date"
    x = channels(run)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, x_trace=x, features_trace=np.array(inputs.TRACE))
    return f"{run.parent.name}/{run.name}: {x.shape}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("built", type=Path, help="built/<app>")
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--folders", nargs="+", default=["clean", "dev", "test"])
    p.add_argument("--workers", type=int, default=1, help="a Social clean session holds ~10M spans: a few GB per worker")
    a = p.parse_args(argv)
    runs = [Path(str(f).removesuffix(".spans.csv.gz")) for k in a.folders for f in sorted((a.built / k).glob("*.spans.csv.gz"))]
    with ProcessPoolExecutor(a.workers) as pool:
        for line in pool.map(partial(write, a.out or a.built), runs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
