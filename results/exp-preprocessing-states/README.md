# Experiment: store threads as a change (2026-11-26)

Question: Social's healthy sessions alarm when the threads of a store (MongoDB, Redis, memcached) jump to a new level and
stay there. Does reading those threads as a change, instead of a level, remove the false alarms without losing faults?

Answer (`report.html`, in Italian): yes on Social, reading only the stores' threads as a change over 1 step (false
alarms of the cross-validation 10.9% -> 6.8%, no dev fault lost); not on Hotel, whose store threads move only in faults;
never in every service, where threads rise in most dev faults (top@3 -9 to -11 points). This choice is
`inputs.STORE_DELTA`. Test, test-unseen, noop and the test faults were not read.

Data: `built/` of 2026-11-25 (Hotel 21 clean sessions, Social 19), the cross-validation of `anomaly/models/cv.py`.

Code: the scripts ran on the branch exp/preprocessing-states, whose `inputs.prepare(..., delta=...)` read a feature as a
change in every service and selected the stores in the scripts. Main replaced it with `inputs.lags(services,
store_delta=...)` and `prepare(..., lag=...)`, so the scripts do not run on main as they are. On main, with the same data,
the cross-validation of the chosen configurations gives the numbers of the report: Social (lag 1, VAR 0.995, SD_FLOOR
0.2) false alarms 6.8%, found 92.0%, top@3 82.4%; Hotel (level, VAR 0.995, SD_FLOOR 0.05) 2.3%, 92.2%, 70.4%.

- `pca_grid.csv`: every variant x VAR x SD_FLOOR, pooled cross-validation; `pca_fixed_hp.csv`: the variants at the B0
  parameters; `pca_numbers.json`: the numbers of the report; `orcrist_AA.csv`: Orcrist AA, B0 against store threads at
  lag 10, 3 seeds.
- `diag.py` (what drives the false alarms), `grid_job.py`, `exp_job.py`, `analyse_pca.py`, `r7_series.py`.
