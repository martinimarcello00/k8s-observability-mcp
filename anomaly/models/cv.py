"""Cross-validation of a model on the healthy sessions of train + val, and its tuning with Optuna (also step by step, in
anomaly/notebooks/train-pca-B0.ipynb and train-orcrist-A.ipynb).

    PYTHONPATH=. python -m anomaly.models.cv pca|orcrist-AA|... hotel [--k 5]   (the CV of the default parameters)
    PYTHONPATH=. python -m anomaly.models.cv tune pca|orcrist-AA|... hotel [--trials 100]   (search, confirm, choose)
    python -m anomaly.models.cv worker <spec.json> <i>   (a background worker, started by launch())

Why: in the protocol of evaluate.py the val sessions set the threshold, so their false alarms are 0 by construction, and
the dev fold has no healthy inference, so precision and F1 cannot be measured on dev. Here every clean train and val
session is held out once, out of both the fit and the threshold.

- Folds: the clean train and val sessions, whole (steps next to each other are near copies, a random split would leak),
  in k folds balanced by loaded steps: longest first, each to the fold with the fewest steps.
- Fold i, with the roles of the final protocol: fold i is measured and nothing else; fold i+1 is the val, it may stop the
  training (Orcrist's early stopping; the PCA ignores it); the other folds are the fit. Thresholds per service = the
  largest persistent and the largest single-step score over fit and val (the spike rule of evaluate.py). Then the
  model scores fold i (healthy steps: false alarms) and every dev fault (no model trains on a fault, so each model
  scores them all). Test, test-unseen, noop and the test faults are
  never loaded: they stay for the report. Warm-up, persistence, rules, variants and top@k are those of evaluate.py.
- Pooled, every inference counts once: FP and TN summed over the folds (each healthy step is held out once), TP and FN
  averaged over the k models (each dev fault step is scored k times); found, minutes and top@k averaged over the models.
  The objectives of the tuning are F1 and top@3 of the reference system (model+restart+absence).

The faults only choose the parameters, never the weights: the models stay trained on healthy steps only.

tune() on one model and app:
1. search: Optuna on SPACES, one seed per trial, the default parameters (the reference) first;
2. confirm: the CANDIDATES best trials, reference included, again as ensembles of SEEDS, as the final model will be;
3. choose (decide): among those not worse than the reference by more than the noise (GAIN of F1, TOLERANCE points of
   top@3), the largest F1 within TOLERANCE points of the best top@3; the reference stays unless it is beaten by more than
   the noise on one of the two;
4. leave_one_out: the same choice made without one dev scenario at a time and measured on that scenario. The search sees
   about ten fault scenarios: what is lost here is how much the choice fits them in particular.
"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from anomaly import build
from anomaly.models import evaluate as ev

K_FOLDS = 5
VARIANT = ev.VARIANTS[-1]  # the reference system
OBJECTIVES = ("F1", "top@3 %")  # both maximized
TOLERANCE = 4  # points of top@3 the choice may give up for F1: about one dev fault
GAIN = 0.02  # F1 a choice must gain over the reference to replace it: about the deviation across seeds (4/12, AC-TM)
SEEDS = (0, 1, 2, 3, 4)  # the networks of a confirmed candidate and of the final model
CANDIDATES = 10  # trials confirmed with SEEDS, the reference included
# The search spaces, over the default parameters of the model. MAX_EPOCHS, PATIENCE and the cells of the model stay fixed
SPACES = {
    "pca": {"VAR": [0.80, 0.85, 0.90, 0.95, 0.97, 0.99], "SD_FLOOR": [0.0, 0.05, 0.1, 0.2, 0.3]},
    "orcrist": {"D": [2, 4, 8], "H": [16, 32, 64, 128, 256], "LAYERS": [1, 2, 3], "K": [2, 3, 4, 6, 8],
                "SIGMA_MIN": (0.02, 0.4, "log"), "BETA": (0.1, 2.0, "log"), "INSTANCE_DROPOUT": (0.0, 0.5),
                "DROPOUT": (0.0, 0.3), "NORM": ["none", "layer", "batch"], "WEIGHT_DECAY": [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
                "LR": (3e-4, 1e-2, "log"), "BATCH": [256, 512, 1024, 2048]}}
OUT = ev.REPO / "results" / "tuning"
COLLECTION = "collect_clean.sh"  # the collection of clean sessions; its lock is never taken (flock -n would skip it)
# While it runs, the workers are fewer and lighter, so that the collected data stay those of a quiet machine. V6
# (anomaly/hostcheck.py) checks every session after it is collected and has a slowed one collected again.
COLLECTING_WORKERS, COLLECTING_THREADS = 2, 2
MAX_WORKERS, THREADS = 10, 2  # background workers on the machine, all studies together, and torch threads of each. Orcrist
# trains on the GPU when there is one: 10 workers take 6 of its 8 GB and keep it full, about 85 CVs per hour


def folds(runs, k=K_FOLDS):
    """The clean train and val sessions in k lists of whole sessions, balanced by loaded steps."""
    out, steps = [[] for _ in range(k)], np.zeros(k, int)
    for r in sorted((r for r in runs if r.role in ("train", "val")), key=lambda r: (-int(r.on.sum()), r.id)):
        i = int(np.argmin(steps))
        out[i].append(r)
        steps[i] += int(r.on.sum())
    return out


def fold_metrics(held, dev, faults, v):
    tp, fn = np.sum([ev.counts(r.alarm[v].any(1), r.fault, r.healthy)[:2] for r in dev], 0)
    fp, tn = np.sum([ev.counts(r.alarm[v].any(1), np.zeros_like(r.on), r.on)[2:] for r in held], 0)
    row = {"variant": v, "TP": tp, "FN": fn, "FP": fp, "TN": tn, "healthy in alarm %": 100 * fp / max(fp + tn, 1),
           "recall": tp / max(tp + fn, 1), "faults found %": 100 * faults[f"{v} found"].mean(),
           "minutes to alarm, median": faults[f"{v} minutes"].median()}
    return row | {f"top@{n} %": 100 * faults[f"{v} top@{n}"].mean() for n in ev.TOP}


def pooled(table):
    """One row per variant: FP, TN summed over the folds, TP, FN averaged; precision, recall and F1 from them; the
    rest averaged over the folds, with the deviation across folds of the main ones."""
    rows = []
    for v, t in table.groupby("variant", sort=False):
        tp, fn, fp, tn = t.TP.mean(), t.FN.mean(), t.FP.sum(), t.TN.sum()
        p, rc = tp / max(tp + fp, 1e-9), tp / max(tp + fn, 1e-9)
        row = {"variant": v, "TP": tp, "FN": fn, "FP": fp, "TN": tn, "precision": p, "recall": rc,
               "F1": ev.fbeta(p, rc, 1), "healthy in alarm %": 100 * fp / max(fp + tn, 1)}
        row |= t[["faults found %", "minutes to alarm, median", *(f"top@{n} %" for n in ev.TOP)]].mean().to_dict()
        row |= {f"{c} sd": t[c].std() for c in ("healthy in alarm %", "recall", "faults found %", "top@3 %")}
        rows.append(row)
    return pd.DataFrame(rows).set_index("variant")


def cross_validate(name, runs, hp=None, k=K_FOLDS, on_epoch=None):
    """The CV of model `name` (a key of evaluate.MODELS) with parameters hp (None: its defaults) on runs from
    evaluate.load; on_epoch(fold, row), when given, sees every epoch of a model that trains by epochs (Orcrist).
    -> SimpleNamespace(folds, table, pooled, faults):
    folds: per fold, the model, the thresholds [S] (thr persistent, thr1 single step), the ids of the fit and of the val
    sessions and copies of the held-out sessions and of the dev faults with their scores and alarms (the runs passed in
    are left untouched);
    table: one row per fold and variant; pooled: one row per variant; faults: one row per fold and dev fault."""
    fs, dev = folds(runs, k), [r for r in runs if r.role == "fault-dev"]
    out, rows = [], []
    for i, held in enumerate(fs):
        stop = (i + 1) % k
        train, val = [r for j, f in enumerate(fs) if j not in (i, stop) for r in f], fs[stop]
        start, model = time.time(), ev.MODELS[name](**(hp or {}))
        if on_epoch:
            model.on_epoch = lambda row, i=i: on_epoch(i, row)
        ev.fit(model, train, val)
        train_c, held_c, dev_c = ([copy.copy(r) for r in rs] for rs in (train + val, held, dev))  # arrays shared, scores not
        ev.score_runs(model, train_c + held_c + dev_c)
        thr, thr1 = ev.healthy_max(train_c, "score"), ev.healthy_max(train_c, "score1")
        ev.set_alarms(held_c + dev_c, thr, thr1)
        faults = pd.DataFrame([ev.fault_row(r) for r in dev_c if r.targets]).assign(cv_fold=i)  # as the protocol
        extra = {p: model.params[p] for p in ("epochs", "best_epoch") if p in model.params}
        for v in ev.VARIANTS:
            rows.append({"fold": i, "fit steps": sum(int(r.on.sum()) for r in train),
                         "held-out steps": sum(int(r.on.sum()) for r in held)} | fold_metrics(held_c, dev_c, faults, v)
                        | {"seconds": round(time.time() - start, 1)} | extra)
        out.append(SimpleNamespace(i=i, model=model, thr=thr, thr1=thr1, train=[r.id for r in train],
                                   val=[r.id for r in val], held=held_c, dev=dev_c,
                                   faults=faults))
    table = pd.DataFrame(rows)
    return SimpleNamespace(folds=out, table=table, pooled=pooled(table),
                           faults=pd.concat([f.faults for f in out], ignore_index=True))


def outcome(res):
    """What a choice needs of a CV (cross_validate's result), small enough to be kept in a trial: the false alarms and,
    per dev fault, its steps, the share of them in alarm, found and top@k, averaged over the folds."""
    f, steps = res.faults, {r.id: int(r.fault.sum()) for r in res.folds[0].dev}
    g = f.groupby("run", sort=False)
    t = pd.DataFrame({"scenario": g.scenario.first(), "steps": pd.Series(steps), "recall": g[f"{VARIANT} recall"].mean(),
                      "found": g[f"{VARIANT} found"].mean(), **{f"top@{n}": g[f"{VARIANT} top@{n}"].mean() for n in ev.TOP}})
    p = res.pooled.loc[VARIANT]
    return {"FP": float(p.FP), "TN": float(p.TN), "faults": t.rename_axis("run").reset_index().to_dict("records")}


def figures(fp, tn, faults):
    """F1 and the other figures of the pooled table from the false alarms and the faults (rows of outcome) given."""
    t = pd.DataFrame(faults)
    tp = float((t.steps * t.recall).sum())
    p, rc = tp / max(tp + fp, 1e-9), tp / max(float(t.steps.sum()), 1)
    return {"F1": ev.fbeta(p, rc, 1), "precision": p, "recall": rc, "healthy in alarm %": 100 * fp / max(fp + tn, 1),
            "faults found %": 100 * t.found.mean(), **{f"top@{n} %": 100 * t[f"top@{n}"].mean() for n in ev.TOP}}


def best(df, tol=TOLERANCE):
    """The rule: the largest F1 among the rows whose top@3 is within tol points of the best (the larger top@3 if equal).
    Such a row is always on the Pareto front of the two."""
    near = df[df["top@3 %"] >= df["top@3 %"].max() - tol]
    return near.sort_values(["F1", "top@3 %"], ascending=False).iloc[0]


def eligible(df, reference):
    """The rows of df not worse than the reference by more than the noise, on both objectives (the reference is one)."""
    r = df.loc[reference]
    return (df["F1"] >= r["F1"] - GAIN) & (df["top@3 %"] >= r["top@3 %"] - TOLERANCE)


def decide(df, reference):
    """The label of the chosen row of df: best's among the eligible ones, if it beats the reference by more than the noise
    on one objective; the reference otherwise. Without eligible, one trial with a high top@3 and many false alarms would
    hide every trial better than the reference on both."""
    b, r = best(df[eligible(df, reference)]), df.loc[reference]
    return b.name if b["F1"] - r["F1"] >= GAIN or b["top@3 %"] - r["top@3 %"] >= TOLERANCE else reference


def leave_one_out(outcomes, reference):
    """The honest figures of the choice. outcomes: {label: outcome}. For each dev scenario, decide() without it; the faults
    of that scenario are then read from the choice made without them, the false alarms are the mean over the choices.
    -> (DataFrame: the choice on the faults that made it, the same left out, the reference; the choice of each scenario)."""
    scenarios = sorted({f["scenario"] for f in next(iter(outcomes.values()))["faults"]})
    table = lambda skip=None: pd.DataFrame({c: figures(o["FP"], o["TN"], [f for f in o["faults"] if f["scenario"] != skip])
                                            for c, o in outcomes.items()}).T
    made = {s: decide(table(s), reference) for s in scenarios}
    left = [f for s, c in made.items() for f in outcomes[c]["faults"] if f["scenario"] == s]
    fp, tn = (np.mean([outcomes[c][k] for c in made.values()]) for k in ("FP", "TN"))
    all_ = table()
    return pd.DataFrame({"chosen": all_.loc[decide(all_, reference)], "chosen, scenario left out": pd.Series(figures(fp, tn, left)),
                         "reference": all_.loc[reference]}).T, made


# --- Optuna ----------------------------------------------------------------------------------------------------------

def space_of(name):
    """The search space of a model: every parameter, the fixed ones at their default."""
    from anomaly.models import orcrist, pca
    if name.startswith("pca"):
        return {**pca.HP, **SPACES["pca"]}
    from anomaly.models.orcrist.model import HP
    v = orcrist.VERSIONS[name.removeprefix("orcrist-")]
    s, condition = {**HP, **SPACES["orcrist"]}, v["condition"]
    if v.get("fusion"):
        s["MODALITY_DROPOUT"] = [0.0, 0.1, 0.2, 0.3]  # HELVAE trains without it: the tuning decides
    else:
        del s["MODALITY_DROPOUT"]  # no experts to drop; and the space of the versions tuned before it stays the same
    if condition == "onehot":
        s["D"] = HP["D"]  # a one-hot has no embedding
    if condition != "type+instance":
        s["INSTANCE_DROPOUT"] = HP["INSTANCE_DROPOUT"]  # nothing to drop
    return s


def suggest(trial, space):
    """hp from a search space {parameter: spec}: a list is a choice; (lo, hi) a range, of integers when both are int;
    (lo, hi, "log") a range in log scale; any other value is fixed."""
    hp = {}
    for p, s in space.items():
        if isinstance(s, list):
            hp[p] = trial.suggest_categorical(p, s)
        elif isinstance(s, tuple):
            lo, hi, *scale = s
            assert scale in ([], ["log"]), f"{p}: a range is (lo, hi) or (lo, hi, 'log'), not {s}"
            integer = all(isinstance(x, int) and not isinstance(x, bool) for x in (lo, hi))
            hp[p] = (trial.suggest_int if integer else trial.suggest_float)(p, lo, hi, log=bool(scale))
        else:
            hp[p] = s
    return hp


def in_space(value, s):
    return value in s if isinstance(s, list) else s[0] <= value <= s[1] if isinstance(s, tuple) else value == s


def study(name, app, runs, space, study_name, sampler="tpe", k=K_FOLDS, seed=0, out=OUT):
    """The Optuna study `study_name` of model `name` on `app`, kept in out/<name>-B0/<app>/study.journal, so it can be
    resumed. It remembers its space, its folds and its dev faults, and refuses other ones: a new space or new data is a
    new study_name. sampler: "tpe", "random" or "grid" (every value of the lists, the space must have no range).
    A new tpe or random study starts with the default parameters (the reference), when they are in the space; a grid
    has them when its lists hold them."""
    import optuna
    d = Path(out, f"{name}-B0", app)
    d.mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(d / "study.journal")))
    if sampler == "grid":
        assert not any(isinstance(s, tuple) for s in space.values()), "a grid takes lists, not ranges"
        smp = optuna.samplers.GridSampler({p: s for p, s in space.items() if isinstance(s, list)}, seed=seed)
    else:
        # tpe: the parameters together, 25 random trials first, and the trials running on the other workers counted as bad
        smp = (optuna.samplers.TPESampler(seed=seed, multivariate=True, constant_liar=True, n_startup_trials=25)
               if sampler == "tpe" else optuna.samplers.RandomSampler(seed=seed))
    s = optuna.create_study(study_name=study_name, storage=storage, sampler=smp, directions=["maximize"] * 2,
                            load_if_exists=True)
    key = {"space": repr(space), "sampler": sampler, "folds": [[[r.id, int(r.on.sum())] for r in f] for f in folds(runs, k)],
           "dev": sorted(r.id for r in runs if r.role == "fault-dev")}
    if s.user_attrs:
        for a in key:
            assert s.user_attrs[a] == key[a], f"study {study_name} was made with another {a}: give a new study_name"
        return s
    for a, v in key.items():
        s.set_user_attr(a, v)
    if sampler != "grid":
        enqueue_reference(s, name, space)
    return s


def enqueue_reference(s, name, space):
    """The default parameters as the next trial, when they are in the space."""
    default = ev.MODELS[name]().params
    if all(in_space(default[p], v) for p, v in space.items() if p in default):
        s.enqueue_trial({p: default[p] for p, v in space.items() if isinstance(v, (list, tuple))})


def collecting():
    return subprocess.run(["pgrep", "-f", COLLECTION], capture_output=True).returncode == 0


def optimize(s, name, runs, space, n_trials=None, timeout_h=None, k=K_FOLDS):
    """Run trials of study s: each is a CV, its objectives F1 and top@3 of the reference system; every pooled metric
    and the full parameters are kept in the trial. One line per trial. Stops when the study has n_trials complete
    trials (all workers together; the trials running then end first), after timeout_h hours, or when a grid is done.
    A trial that fails (an error in the fit) is logged and skipped."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    grid = isinstance(s.sampler, optuna.samplers.GridSampler)
    assert grid or n_trials or timeout_h, "tpe and random run until n_trials or timeout_h: give one"
    done = sum(t.state.name == "COMPLETE" for t in s.trials)
    if grid and done >= np.prod([len(v) for v in space.values() if isinstance(v, list)]) or n_trials and done >= n_trials:
        print(f"study {s.study_name} is done: {done} complete trials")
        return
    default = ev.MODELS[name]().params

    def objective(trial):
        hp = suggest(trial, space)
        res = cross_validate(name, runs, hp, k)
        row = res.pooled.loc[VARIANT]
        trial.set_user_attr("hp", hp)
        trial.set_user_attr("outcome", outcome(res))
        trial.set_user_attr("reference", all(default[p] == v for p, v in hp.items() if p in default))
        trial.set_user_attr("device", hp.get("DEVICE", default.get("DEVICE", "cpu")))  # CPU and GPU numbers differ
        for c, v in row.items():
            trial.set_user_attr(c, float(v))
        return tuple(float(np.nan_to_num(row[o])) for o in OBJECTIVES)

    def say(study, t):
        if t.values:
            a = t.user_attrs
            print(f"trial {t.number:>3}{' (reference)' if a.get('reference') else ''}: F1 {t.values[0]:.3f}, top@3 "
                  f"{t.values[1]:.0f}%, healthy in alarm {a['healthy in alarm %']:.2f}%, recall {a['recall']:.3f}, "
                  f"found {a['faults found %']:.0f}%  {t.params}  ({(t.datetime_complete - t.datetime_start).seconds} s)",
                  flush=True)

    stop = [optuna.study.MaxTrialsCallback(n_trials, states=(optuna.trial.TrialState.COMPLETE,))] if n_trials else []
    s.optimize(objective, timeout=timeout_h * 3600 if timeout_h else None, callbacks=[say, *stop], gc_after_trial=True,
               catch=(Exception,))


def launch(s, name, app, space, sampler, n_trials=None, timeout_h=None, k=K_FOLDS, workers=MAX_WORKERS,
           data=build.DATASET / "built", out=OUT):
    """Run study s in `workers` background processes, detached from the notebook (they go on if its kernel stops),
    each with its own sampler seed. Logs: out/<name>-B0/<app>/<study>.worker<i>.log. At most MAX_WORKERS run on the
    machine, all studies together. Follow them with workers(), stop them with stop()."""
    running = int(subprocess.run(["pgrep", "-fc", "anomaly.models.cv worker"], capture_output=True, text=True).stdout or 0)
    cap, threads = (COLLECTING_WORKERS, COLLECTING_THREADS) if collecting() else (MAX_WORKERS, THREADS)
    assert running + workers <= cap, f"{running} workers already run: at most {cap} on the machine" + (
        " while the collection runs" if cap < MAX_WORKERS else "")
    d = Path(out, f"{name}-B0", app)
    spec = d / f"{s.study_name}.json"
    spec.write_text(json.dumps({"name": name, "app": app, "data": str(data), "space": repr(space), "study": s.study_name,
                                "sampler": sampler, "k": k, "n_trials": n_trials, "timeout_h": timeout_h,
                                "out": str(out)}, indent=1))
    env = os.environ | {"PYTHONPATH": str(ev.REPO), "OMP_NUM_THREADS": str(threads)}
    pids = []
    for w in range(workers):
        with open(d / f"{s.study_name}.worker{w}.log", "a") as log:
            pids.append(subprocess.Popen([sys.executable, "-m", "anomaly.models.cv", "worker", str(spec), str(w)],
                                         cwd=ev.REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True).pid)
    spec.with_suffix(".pids").write_text(json.dumps(pids))
    print(f"{workers} workers started on {s.study_name}: {pids}")


def alive(pid):
    """A worker process that runs (not gone, not a zombie, still a worker)."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z" and b"anomaly.models.cv" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except (FileNotFoundError, IndexError):
        return False


def workers(s, name, app, out=OUT, lines=2):
    """The background workers of study s: whether each runs and the last lines of its log; the complete trials."""
    d = Path(out, f"{name}-B0", app)
    pids = json.loads((d / f"{s.study_name}.pids").read_text())
    for w, pid in enumerate(pids):
        log = (d / f"{s.study_name}.worker{w}.log").read_text().splitlines()
        print(f"worker {w} (pid {pid}): {'running' if alive(pid) else 'ended'}", *log[-lines:], sep="\n    ")
    states = pd.Series([t.state.name for t in s.trials]).value_counts().to_dict()
    print(f"trials: {states} (RUNNING includes any left by a stopped worker)")


def stop(s, name, app, out=OUT):
    """Stop the background workers of study s; their running trials are lost (the complete ones stay)."""
    for pid in json.loads(Path(out, f"{name}-B0", app, f"{s.study_name}.pids").read_text()):
        if alive(pid):
            os.kill(pid, signal.SIGTERM)


def work(spec, w):
    """A background worker: the study of spec (made before by study()), sampler seed w."""
    a = json.loads(Path(spec).read_text())
    space = ast.literal_eval(a["space"])
    runs = ev.load(a["app"], a["data"], test=False)
    s = study(a["name"], a["app"], runs, space, a["study"], a["sampler"], a["k"], seed=w, out=a["out"])
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC: worker {w} on {a['study']}", flush=True)
    optimize(s, a["name"], runs, space, a["n_trials"], a["timeout_h"], a["k"])
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC: worker {w} done", flush=True)


def trials(s):
    """One row per complete trial: its full parameters, the pooled metrics of the reference system, whether it is on
    the Pareto front of F1 and top@3 and whether it is the reference (the default parameters)."""
    front = {t.number for t in s.best_trials} if any(t.state.name == "COMPLETE" for t in s.trials) else set()
    return pd.DataFrame(columns=["trial"]).set_index("trial") if not front else pd.DataFrame([{"trial": t.number, **t.user_attrs["hp"],
                          **{c: v for c, v in t.user_attrs.items() if c not in ("hp", "reference", "outcome")},
                          "pareto": t.number in front, "reference": bool(t.user_attrs.get("reference"))}
                         for t in s.trials if t.state.name == "COMPLETE"]).set_index("trial")


def candidates(df, n=CANDIDATES):
    """The trials to confirm: the reference, then the n - 1 best, the eligible ones first, by F1 + top@3 (as a share)."""
    ref = df.index[df.reference][0]
    order = df.assign(eligible=eligible(df, ref), sum=df["F1"] + df["top@3 %"] / 100).sort_values(["eligible", "sum"], ascending=False).index
    return [ref, *(t for t in order if t != ref)][:n]


def _confirm(name, app, data, hp, k):
    return outcome(cross_validate(name, ev.load(app, data, test=False), hp, k))


def confirm(s, name, app, data=build.DATASET / "built", k=K_FOLDS, workers=MAX_WORKERS, n=CANDIDATES):
    """{trial: outcome of its CV as an ensemble of SEEDS} for the candidates of the study, in parallel."""
    hps = {int(t): s.trials[t].user_attrs["hp"] for t in candidates(trials(s), n)}
    hps = {t: {p: v for p, v in hp.items() if p != "SEED"} | {"SEEDS": list(SEEDS)} for t, hp in hps.items()}
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    with ProcessPoolExecutor(min(workers, len(hps)), mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {t: pool.submit(_confirm, name, app, data, hp, k) for t, hp in hps.items()}
        return {t: j.result() for t, j in jobs.items()}


def save(s, name, app, outcomes=None, out=OUT):
    """Apply the rule and write, next to the study: trials.csv; confirm.csv, the figures of the confirmed candidates;
    choice.json, with the parameters of the final model (hp), the choice, its honest figures and the reference, the rule,
    the folds, the data and the code. outcomes: confirm's; None, for a model without seeds (the PCA): the trials' own."""
    d, df = Path(out, f"{name}-B0", app), trials(s)
    seeds = outcomes is not None
    outcomes = outcomes or {t.number: t.user_attrs["outcome"] for t in s.trials if t.state.name == "COMPLETE"}
    ref = int(df.index[df.reference][0])
    table = pd.DataFrame({t: figures(o["FP"], o["TN"], o["faults"]) for t, o in outcomes.items()}).T.rename_axis("trial")
    chosen = int(decide(table, ref))
    loo, made = leave_one_out(outcomes, ref)
    df.to_csv(d / "trials.csv")
    table.assign(chosen=table.index == chosen, reference=table.index == ref).to_csv(d / "confirm.csv")
    hp = dict(s.trials[chosen].user_attrs["hp"])
    if seeds:
        hp = {p: v for p, v in hp.items() if p != "SEED"} | {"SEEDS": list(SEEDS)}
    choice = {"model": name, "app": app, "study": s.study_name, "trials": len(df), "hp": hp, "trial": chosen,
              "is_reference": chosen == ref, "figures": loo.round(4).to_dict("index"), "chosen_without": made,
              "rule": f"{VARIANT}: among the candidates not worse than the reference (the default parameters) by {GAIN} of F1 "
                      f"or {TOLERANCE} points of top@3, the largest F1 within {TOLERANCE} points of the best top@3; the reference "
                      "unless it is beaten by as much on one of the two",
              "confirmed_with_seeds": list(SEEDS) if seeds else None,
              "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code": ev.git_state(), **s.user_attrs}
    (d / "choice.json").write_text(json.dumps(choice, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return choice


def tune(name, app, n_trials=100, data=build.DATASET / "built", out=OUT, workers_=MAX_WORKERS, k=K_FOLDS):
    """Search, confirm, choose, write (see the top of the file). It resumes a study left half done."""
    runs, space = ev.load(app, data, test=False), space_of(name)
    net = name.startswith("orcrist")
    sampler = "tpe" if net else "grid"
    s = study(name, app, runs, space, f"{name}-{app}", sampler, k, out=out)
    if net:
        from optuna.trial import TrialState
        left = s.get_trials(states=(TrialState.RUNNING,))  # of workers that were stopped: no worker of this study runs now
        for t in left:
            s.tell(t.number, state=TrialState.FAIL)
        if left and not any(t.user_attrs.get("reference") for t in s.get_trials(states=(TrialState.COMPLETE,))):
            enqueue_reference(s, name, space)
        launch(s, name, app, space, sampler, n_trials, None, k, workers_, data, out)
        pids = json.loads(Path(out, f"{name}-B0", app, f"{s.study_name}.pids").read_text())
        while any(alive(p) for p in pids):
            time.sleep(10)
        done = sum(t.state.name == "COMPLETE" for t in s.trials)
        if done < n_trials:
            raise RuntimeError(f"{s.study_name}: {done} complete trials of {n_trials}, see the logs of the workers")
    else:
        optimize(s, name, runs, space, k=k)
    outcomes = confirm(s, name, app, data, k, workers_) if net else None
    if net:  # every fault of every candidate, for the analyses per family
        Path(out, f"{name}-B0", app, "confirm.json").write_text(json.dumps(outcomes, indent=1))
    return save(s, name, app, outcomes, out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        work(sys.argv[2], int(sys.argv[3]))
        sys.exit()
    if sys.argv[1:2] == ["tune"]:
        ap = argparse.ArgumentParser(prog="cv tune")
        ap.add_argument("model", choices=ev.MODELS)
        ap.add_argument("app", choices=("hotel", "social"))
        ap.add_argument("--trials", type=int, default=100)
        ap.add_argument("--workers", type=int, default=MAX_WORKERS)
        ap.add_argument("--data", default=build.DATASET / "built")
        ap.add_argument("--out", default=OUT)
        a = ap.parse_args(sys.argv[2:])
        c = tune(a.model, a.app, a.trials, a.data, a.out, a.workers)
        print(f"{a.model}, {a.app}: trial {c['trial']}{' (the reference)' if c['is_reference'] else ''}, {c['hp']}")
        print(pd.DataFrame(c["figures"]).T.round(3).to_string())
        sys.exit()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=ev.MODELS)
    ap.add_argument("app", choices=("hotel", "social"))
    ap.add_argument("--k", type=int, default=K_FOLDS)
    ap.add_argument("--data", default=build.DATASET / "built")
    a = ap.parse_args()
    res = cross_validate(a.model, ev.load(a.app, a.data, test=False), k=a.k)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(res.table[res.table.variant == VARIANT].round(3).to_string(index=False), "\n")
    print(res.pooled.round(3).T)
