# Run from the repo root: PYTHONPATH=. python tests/test_train_groups.py  (no cluster, no data needed)
import json
from pathlib import Path
import tempfile

import numpy as np

from anomaly.models import evaluate as ev

# --- a training set names groups of evaluate.TRAIN_GROUPS, all of a group or only some of its sessions
base = {*range(1, 7), *range(13, 22)}
assert ev.train_reps("hotel", "base") == base
assert ev.train_reps("hotel", "base+load240") == base | {*range(34, 40)}
assert ev.train_reps("hotel", "base+load240[36,38]") == base | {36, 38}
assert ev.train_reps("social", "load240[33]") == {33}
for bad in ("base+load240[33]", "base+other"):  # Social's r33 is not a Hotel session; no group "other"
    try:
        ev.train_reps("hotel", bad)
        raise AssertionError(bad)
    except (ValueError, KeyError):
        pass

# --- a train session in no group stops the loading: it never enters a training unasked
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp, "hotel", "clean")
    d.mkdir(parents=True)
    np.savez(d / "noop_hotel_res__r99.npz", x=np.zeros(1))
    (d / "noop_hotel_res__r99.json").write_text(json.dumps({"id": "clean/noop_hotel_res__r99", "split": "train", "rep": 99}))
    try:
        ev.load("hotel", tmp, test=False)
        raise AssertionError("r99 loaded")
    except ValueError as e:
        assert "no group" in str(e)
print("ok")
