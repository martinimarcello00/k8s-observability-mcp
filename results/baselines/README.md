# Our models against external methods

When a fault happens, does the model notice it, and does it name the right service? This page compares our three best models with three published methods, on the whole test set.

**In short**
- **SimpleRCA and BARO** name the right service first much less often than our models, on both apps.
- **ART**, the published method most like ours, is a much closer rival, and the outcome depends on the app. On Hotel Orcrist tells faults from healthy moments better. On Social ART names the right service first more often than Orcrist.
- **Orcrist's weak point on Social is one kind of fault**, a service called on the wrong port. On all the others it is never wrong there.
- **ART's weak point is the quiet faults**: it almost never raises a false alarm, but it misses the network delays of the test, and the CPU stresses of the dev set.
- **pca-TM**, the simplest of our models, has a better F1 than ART on both apps and names the right service at least as often.

## 1. What is compared

| method | how it chooses the service |
|---|---|
| SimpleRCA (2026) | counts the alerts of each service: the one with most is to blame |
| BARO (2024) | takes the service that moved furthest from its healthy values |
| ART (2024) | a neural network learns to predict the next moment of a healthy system, and blames the service whose error looks most like the error of the whole system |
| **Orcrist AC-TM** (ours, main) | a neural network learns how each service behaves when healthy, and blames the one it recognises least |
| Orcrist AC-TM-PoE (ours) | the same network, with metrics and traces combined in another way |
| pca-TM (ours) | the same idea with a PCA, a much simpler model |

All of them learn from the same healthy sessions, with load up to 240 requests per second, and read the same metrics and traces; SimpleRCA also reads the logs. Section 7 shows what changes with the first training, which stopped at 160.

Each method gives a ranking of the services. **top@1** is the share of faults where the right service is first, **top@3** where it is among the first three.

## 2. Who finds the fault and names the right service?

Only ART works like our models: it raises the alarm by itself and then ranks the services. So the four are judged in the same way, on the same 50 faults of Hotel and 30 of Social and on the same healthy sessions. Each is read in the first minute of its own first alarm, and a fault it does not find counts as wrong.

**F1** says how well a model tells faults from healthy moments. **False alarms** is the share of healthy moments in alarm on the sessions with load from 30 to 240 requests per second.

| app | model | F1 | faults found | top@1 % | top@3 % | false alarms % |
| --- | --- | --- | --- | --- | --- | --- |
| Hotel | ART | 0.820 | 44 | 84 | 84 | 0.1 |
| Hotel | Orcrist AC-TM | 0.912 | 49 | 88 | 94 | 1.1 |
| Hotel | Orcrist AC-TM-PoE | **0.929** | **50** | **98** | **100** | 1.2 |
| Hotel | pca-TM | 0.846 | 49 | 92 | 94 | 0.2 |
| Social | ART | 0.951 | **30** | 97 | 97 | 0.4 |
| Social | Orcrist AC-TM | 0.859 | **30** | 70 | **100** | 11.0 |
| Social | Orcrist AC-TM-PoE | 0.907 | **30** | 67 | **100** | 5.7 |
| Social | pca-TM | **0.963** | **30** | **100** | **100** | 0.7 |

How far each of our models is ahead of ART, with the 95% interval (top@1 in points):

| model | Hotel F1 | Hotel top@1 | Social F1 | Social top@1 |
| --- | --- | --- | --- | --- |
| Orcrist AC-TM | +0.09 (0.04 to 0.16) | +4 (-4 to 12) | -0.09 (-0.23 to 0.01) | -27 (-43 to -13) |
| Orcrist AC-TM-PoE | +0.11 (0.05 to 0.18) | +14 (6 to 24) | -0.04 (-0.12 to 0.00) | -30 (-47 to -13) |
| pca-TM | +0.03 (0.01 to 0.04) | +8 (2 to 16) | +0.01 (0.01 to 0.02) | +3 (0 to 10) |

An interval that contains 0 means that the difference may be chance.

- **On Hotel** both Orcrist models have a better F1, because ART stays silent during a larger part of the faults. AC-TM-PoE also names the right service more often; for AC-TM that difference may be chance.
- **On Social** every model finds every fault. ART names the right service first more often than both Orcrist models, which always have it in the first three. Its better F1 may be chance.
- **pca-TM** is ahead of ART on F1 in both apps.

## 3. And the methods that only rank?

SimpleRCA and BARO do not raise an alarm: they must be told when to look. Here they look at the same minute as each of our models, the first of its alarm. Each cell is top@1 / top@3 %.

| app | at the alarm of | faults | SimpleRCA | BARO | our model |
| --- | --- | --- | --- | --- | --- |
| Hotel | Orcrist AC-TM | 49 | 59 / 84 | 67 / 96 | 90 / 96 |
| Hotel | Orcrist AC-TM-PoE | 50 | 62 / 82 | 66 / 94 | 98 / 100 |
| Hotel | pca-TM | 49 | 65 / 88 | 71 / 98 | 94 / 96 |
| Social | Orcrist AC-TM | 30 | 3 / 27 | 17 / 60 | 70 / 100 |
| Social | Orcrist AC-TM-PoE | 30 | 3 / 20 | 17 / 57 | 67 / 100 |
| Social | pca-TM | 30 | 3 / 33 | 20 / 63 | 100 / 100 |

Our models are ahead at top@1 in every row, by more than chance would explain. The closest is BARO on Hotel, 22 points behind Orcrist AC-TM (6 to 39): there it almost always has the right service in its first three.

## 4. On which faults?

top@1 %, with our models and ART read as in section 2, SimpleRCA and BARO at the alarm of Orcrist AC-TM.

| app | kind of fault | faults | SimpleRCA | BARO | ART | Orcrist AC-TM | Orcrist AC-TM-PoE | pca-TM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hotel | configuration | 30 | 77 | 73 | **100** | **100** | **100** | **100** |
| Hotel | service gone | 10 | 33 | 44 | **100** | 90 | **100** | **100** |
| Hotel | network | 10 | 30 | 70 | 20 | 50 | **90** | 60 |
| Social | wrong port | 15 | 0 | 0 | 93 | 40 | 33 | **100** |
| Social | other configuration | 5 | 20 | 80 | **100** | **100** | **100** | **100** |
| Social | service gone | 10 | 0 | 10 | **100** | **100** | **100** | **100** |

- **Wrong port, on Social,** is where Orcrist loses to ART. The guilty service shows one sign only, calls without an answer, while the services around it show many. These are half of the faults of Social: on the other half Orcrist is always right.
- **Network faults, on Hotel,** are where ART is weakest: it finds none of the 5 delays, and often blames the database of the slow service.
- **A service that disappears** is hard for SimpleRCA and BARO: they look for values that rise, and here they fall to nothing.

## 5. Does waiting help?

The same ranking, read on all the 15 minutes after the fault instead of the first minute of the alarm. It is an extra reading, not the way our models are used.

| method | Hotel top@1 % | Hotel top@3 % | Social top@1 % | Social top@3 % |
| --- | --- | --- | --- | --- |
| SimpleRCA | 34 | 80 | 17 | 20 |
| BARO | 46 | **100** | 13 | 17 |
| ART | 80 | 92 | **97** | **100** |
| Orcrist AC-TM | 90 | 90 | 50 | 57 |
| Orcrist AC-TM-PoE | **92** | 94 | 50 | 57 |
| pca-TM | 90 | 92 | 93 | **100** |

- **On Hotel** the ranking changes little for our models, while SimpleRCA and BARO get worse at top@1. BARO, though, always has the right service in its first three.
- **On Social** Orcrist falls to 50%, and again it is the wrong port: it misses all 15 of them and none of the other 15. With a wrong port the application stops, so after a minute services like `social-graph-redis` and `user-memcached` receive no traffic at all. Orcrist has never seen them silent and puts them before the guilty one. In one of these faults the traffic of `social-graph-redis` goes from 1621 to 0 bytes per second and its score is 343, that of the guilty service 99.
- **This depends on the faults.** On the dev set, which has other faults, Orcrist AC-TM reaches 86% on Hotel and 81% on Social over the same 15 minutes, ART 66% and 55%. Our models were tuned there, though, and ART was not.

## 6. What does ART miss?

ART has one threshold for the whole system, set by its noisiest service, so a quiet fault stays below it. The test has few quiet faults; the dev set has more. Faults found on the dev set:

| kind of fault | faults | ART | Orcrist AC-TM | pca-TM |
| --- | --- | --- | --- | --- |
| CPU stress | 12 | 0 | 12 | 12 |
| service killed, then restarted | 6 | 1 | 6 | 6 |
| all the others | 42 | 38 | 40 | 38 |

ART finds 39 faults of 60, Orcrist 58. Our models were tuned on these faults, so this table favours them; but the test shows the same with the network delay of Hotel: ART finds it 0 times out of 5, Orcrist 5, pca-TM 4.

## 7. What changes with the first training?

The models were trained twice: on healthy sessions up to 160 requests per second, then adding 6 sessions up to 240. The test has loads up to 240, so only the first training shows what happens with a load never seen. Arrows show first → second training.

| app | model | F1 | top@1 % | false alarms % |
| --- | --- | --- | --- | --- |
| Hotel | ART | 0.822 → 0.820 | 86 → 84 | 0 → 0 |
| Hotel | Orcrist AC-TM | 0.756 → 0.912 | 92 → 88 | 34 → 1 |
| Hotel | Orcrist AC-TM-PoE | 0.810 → 0.929 | 98 → 98 | 25 → 1 |
| Hotel | pca-TM | 0.855 → 0.846 | 90 → 92 | 0 → 0 |
| Social | ART | 0.951 → 0.951 | 97 → 97 | 0 → 0 |
| Social | Orcrist AC-TM | 0.712 → 0.859 | 77 → 70 | 34 → 11 |
| Social | Orcrist AC-TM-PoE | 0.664 → 0.907 | 73 → 67 | 43 → 6 |
| Social | pca-TM | 0.890 → 0.963 | 97 → 100 | 8 → 1 |

- **With a load it has never seen** Orcrist raises many false alarms, ART almost none, and ART has the better F1: clearly on Social, while on Hotel the difference may be chance.
- **The 6 extra sessions** remove most of these false alarms. They do not help to name the right service: top@1 stays about the same.

The comparison planned before the test used the first training, with ART ranking as its authors do, at the alarm of Orcrist AC-TM: top@1 is 86% for ART and 94% for Orcrist on Hotel, 80% and 77% on Social. Over 15 minutes it is 76% and 90% on Hotel, 97% and 50% on Social. The second training became the main one after the results were known, so both are shown.

## 8. How far to trust these numbers

- Each external method read the test once, with its rules fixed before. None was tuned; our models were tuned on other faults (the dev set).
- The test has few kinds of fault, each repeated 5 times: 10 on Hotel and 6 on Social, 3 of them a wrong port. The intervals treat every fault as independent, so they are a little optimistic. Drawing whole kinds of fault instead, two results of Hotel become uncertain: AC-TM-PoE over ART at top@1 (0 to 34 points) and AC-TM over BARO (-10 to 50).
- In sections 2 to 6 a service that restarts or disappears goes first, for ART as for our models. With the ranking of its authors alone, ART has a top@1 of 80% on Hotel and 83% on Social in section 2.
- The alarm of ART uses our threshold. With the authors' own it is always in alarm on Hotel, and its F1 falls to 0.47 there and 0.72 on Social.
- Our ART gives the same numbers as the original code with the same weights, and on the authors' data the original code comes close to its published results. That code has two defects: a part of the network is never trained, and another compares the wrong things. We corrected both; on the dev set the two versions name the right service equally often.
- Our BARO gives the same rankings as the original code. SimpleRCA follows the general rule of its paper, because the authors' scripts only fit their own datasets.
- In section 3 Orcrist AC-TM and pca-TM count 49 faults on Hotel: each misses one, and a fault without an alarm has no ranking.

The result of every single fault is in `<app>/test.csv` and `<app>/art_test.csv`. The code is `anomaly/models/baselines.py` and `anomaly/models/art.py`. The results of all our models are in [`../README.md`](../README.md).
