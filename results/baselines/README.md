# Our models against external methods

When a fault happens, which service is to blame? This page compares our three best models with two published methods, on the faults of the test set.

**In short**
- Our main model, Orcrist AC-TM, names the right service first much more often than both external methods, on Hotel and on Social.
- On Social the simplest of our models, pca-TM, is better than Orcrist.
- BARO is a strong rival on Hotel: the right service is almost always in its first three.

## 1. What is compared

| method | how it chooses the service |
|---|---|
| SimpleRCA (2026) | counts the alerts of each service: the one with most is to blame |
| BARO (2024) | takes the service that moved furthest from its healthy values |
| **Orcrist AC-TM** (ours, main) | a neural network learns how each service behaves when healthy, and blames the one it recognises least |
| Orcrist AC-TM-PoE (ours) | the same network, with metrics and traces combined in another way |
| pca-TM (ours) | the same idea with a PCA, a much simpler model |

All of them know the same healthy sessions and read the same metrics and traces; SimpleRCA also reads the logs. Each gives a ranking of the services. **top@1** is the share of faults where the right service is first, **top@3** where it is among the first three.

## 2. Who finds the right service when the alarm rings?

This is the case that matters in operation: the ranking is read in the first minute of the first alarm.

| method | Hotel top@1 % | Hotel top@3 % | Social top@1 % | Social top@3 % |
| --- | --- | --- | --- | --- |
| SimpleRCA | 63 | 84 | 3 | 17 |
| BARO | 67 | 96 | 10 | 60 |
| Orcrist AC-TM | 94 | 98 | 77 | **100** |
| Orcrist AC-TM-PoE | **98** | **100** | 73 | **100** |
| pca-TM | 92 | 96 | **97** | 97 |

Orcrist AC-TM beats both external methods at top@1, by more than chance can explain. The gaps, with their 95% interval:
- Hotel: +31 points (16 to 45) over SimpleRCA, +27 points (10 to 43) over BARO;
- Social: +73 points (57 to 87) over SimpleRCA, +67 points (50 to 83) over BARO.

Each of our models is read at its own alarm, SimpleRCA and BARO at the alarm of Orcrist AC-TM. At the alarm of the other two models their top@1 changes by less than 4 points.

## 3. Does waiting help?

The same ranking, read on all the 15 minutes after the fault.

| method | Hotel top@1 % | Hotel top@3 % | Social top@1 % | Social top@3 % |
| --- | --- | --- | --- | --- |
| SimpleRCA | 36 | 82 | 17 | 20 |
| BARO | 46 | **100** | 13 | 17 |
| Orcrist AC-TM | 90 | 94 | 50 | 57 |
| Orcrist AC-TM-PoE | **92** | 94 | 50 | 57 |
| pca-TM | 90 | 90 | **93** | **100** |

No, not for naming the right service first. On Hotel SimpleRCA and BARO get worse at top@1, though BARO always has the right service in its first three. On Social they stay low, and Orcrist drops too: with time other services, most often `nginx-thrift`, which only suffers from the fault, look worse than the one that causes it. pca-TM does not have this problem.

## 4. On which faults?

top@1 %, read at the alarm as in section 2.

| app | kind of fault | faults | SimpleRCA | BARO | Orcrist AC-TM | Orcrist AC-TM-PoE | pca-TM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hotel | configuration | 30 | 80 | 73 | **100** | **100** | **100** |
| Hotel | service gone | 10 | 33 | 44 | **100** | **100** | **100** |
| Hotel | network | 10 | 40 | 70 | 70 | **90** | 56 |
| Social | configuration | 20 | 5 | 15 | 65 | 65 | **95** |
| Social | service gone | 10 | 0 | 0 | **100** | 90 | **100** |

- **A service that disappears** is hard for the external methods: they look for values that rise, and here they fall to nothing.
- **Configuration faults on Social** are the hardest, except for pca-TM. With a wrong port the guilty service shows one sign only, calls without an answer, while the services that depend on it show many. SimpleRCA and BARO blame those, and Orcrist does it sometimes.
- **Network faults** are where BARO does best: at the alarm it equals Orcrist AC-TM, and over 15 minutes it beats all our models (100% against 50-60%).

## 5. What changes with more training?

Our models were trained twice: on healthy sessions up to 160 requests per second, then adding 6 sessions up to 240. Each cell shows before → after. **F1** says how well a model tells faults from healthy moments; **false alarms** is the share of healthy moments in alarm, on sessions with load up to 240.

| app | model | F1 | false alarms % | top@1 % |
| --- | --- | --- | --- | --- |
| Hotel | Orcrist AC-TM | 0.756 → 0.912 | 34 → 1 | 94 → 90 |
| Hotel | Orcrist AC-TM-PoE | 0.810 → 0.929 | 25 → 1 | 98 → 98 |
| Hotel | pca-TM | 0.855 → 0.846 | 0 → 0 | 92 → 94 |
| Social | Orcrist AC-TM | 0.712 → 0.859 | 34 → 11 | 77 → 70 |
| Social | Orcrist AC-TM-PoE | 0.664 → 0.907 | 43 → 6 | 73 → 67 |
| Social | pca-TM | 0.890 → 0.963 | 8 → 1 | 97 → 100 |

The new sessions remove most of Orcrist's false alarms, so its F1 rises. They do not help to find the right service: top@1 moves by two faults at most. The same holds for SimpleRCA and BARO, which are not in the table because here they only rank the services: they raise no alarm, so they have no F1.

## 6. How far to trust these numbers

- The rules were fixed before reading the test, and SimpleRCA and BARO read it once.
- Our models were tuned on other faults (the dev set); the external methods were not tuned.
- Our BARO gives the same rankings as the original code. SimpleRCA follows the general rule of its paper, because the authors' scripts only fit their own datasets.
- The test has 50 faults on Hotel and 30 on Social. In section 2 Orcrist AC-TM and pca-TM count 49 on Hotel: each misses one, and a fault without an alarm has no ranking.
- Social has only 6 kinds of fault, 3 of them almost the same (a wrong port), so its intervals are a little optimistic.

The result of every single fault is in `<app>/test.csv`. The code is `anomaly/models/baselines.py`. All our models are in [`../README.md`](../README.md).
