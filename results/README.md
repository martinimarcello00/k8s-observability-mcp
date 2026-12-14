# Results

Written by `python -m anomaly.models.overview` from the files of this folder: do not edit by hand. The test reads are also in `overview.csv`, with the training sets, the code commit (+: uncommitted changes) and the time.

## Test reads

Test fold, variant model + restart + absence. *first read*: trained on the base sessions, load up to 160 req/s. *kN-X*: experiment 2, the base sessions plus the first N new sessions (load up to 240) of orders X. *alarm %*: healthy steps in alarm, on the clean test sessions, on the sessions loaded at 30-240 req/s, on these split in three stretches (at 160 or less before the first step above 160, at 160 or less after it, above 160), on the noop runs. *F1 cut*: F1 counting, in the 30-240 sessions, only the steps before the first one above 160.

### hotel

| set | model | new sessions | minutes at 240 | F1 | F1 cut | top@1 % | top@3 % | alarm % test | alarm % 30-240 | alarm % before 240 | alarm % after 240 | alarm % at 240 | alarm % noop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first read | pca | 0 | 0 | 0.832 | 0.834 | 70 | 80 | 0.3 | 0.4 | 0.5 | 0.5 | 0 | 0.8 |
| first read | pca-TM | 0 | 0 | 0.855 | 0.857 | 90 | 94 | 0.1 | 0.3 | 0 | 0.5 | 0 | 0.6 |
| first read | AA | 0 | 0 | 0.688 | 0.918 | 92 | 100 | 5.5 | 55.3 | 1 | 56.8 | 75 | 6.2 |
| first read | AB | 0 | 0 | 0.813 | 0.909 | 88 | 98 | 2.3 | 19.2 | 2.1 | 3.7 | 66.7 | 6.6 |
| first read | AC | 0 | 0 | 0.833 | 0.917 | 88 | 96 | 1.2 | 16.3 | 1 | 4.3 | 54 | 6.6 |
| first read | AD | 0 | 0 | 0.715 | 0.913 | 88 | 100 | 5.4 | 45.6 | 0.5 | 35.8 | 90.4 | 9.4 |
| first read | AE | 0 | 0 | 0.723 | 0.902 | 82 | 96 | 3 | 39.6 | 1 | 27.9 | 86.8 | 8.2 |
| first read | AC-TM | 0 | 0 | 0.756 | 0.917 | 92 | 96 | 2.9 | 34.2 | 0 | 19.6 | 86.8 | 5.3 |
| first read | AC-TM-HEL | 0 | 0 | 0.807 | 0.929 | 90 | 96 | 1.8 | 24.5 | 1.5 | 4.1 | 87.3 | 3.1 |
| first read | AC-TM-PoE | 0 | 0 | 0.81 | 0.934 | 98 | 100 | 1.4 | 24.7 | 1 | 4.9 | 86.2 | 2.9 |

### social

| set | model | new sessions | minutes at 240 | F1 | F1 cut | top@1 % | top@3 % | alarm % test | alarm % 30-240 | alarm % before 240 | alarm % after 240 | alarm % at 240 | alarm % noop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first read | pca | 0 | 0 | 0.846 | 0.952 | 43.3 | 50 | 0.9 | 12.8 | 2.9 | 10.9 | 20.7 | 1.6 |
| first read | pca-TM | 0 | 0 | 0.89 | 0.959 | 96.7 | 96.7 | 1.9 | 8.1 | 2.9 | 4.5 | 19 | 1.4 |
| first read | AA | 0 | 0 | 0.723 | 0.929 | 50 | 56.7 | 0.6 | 30.2 | 13 | 32.1 | 30.7 | 7.3 |
| first read | AB | 0 | 0 | 0.757 | 0.926 | 50 | 53.3 | 0.9 | 24 | 13.8 | 23.6 | 28.1 | 6.9 |
| first read | AC | 0 | 0 | 0.789 | 0.926 | 53.3 | 90 | 0.8 | 18.5 | 11.6 | 19.2 | 18.8 | 6.7 |
| first read | AD | 0 | 0 | 0.73 | 0.93 | 50 | 60 | 0.7 | 29 | 13 | 30.9 | 28.7 | 6.9 |
| first read | AE | 0 | 0 | 0.667 | 0.927 | 46.7 | 56.7 | 1 | 41.1 | 12.3 | 32.2 | 72.6 | 7.3 |
| first read | AC-TM | 0 | 0 | 0.712 | 0.943 | 76.7 | 100 | 0.6 | 34.4 | 11.6 | 22.2 | 72.8 | 6.9 |
| first read | AC-TM-HEL | 0 | 0 | 0.678 | 0.934 | 80 | 100 | 1.2 | 39.9 | 11.6 | 30 | 74.1 | 7.1 |
| first read | AC-TM-PoE | 0 | 0 | 0.664 | 0.934 | 73.3 | 100 | 1.2 | 42.8 | 10.9 | 30.8 | 83.4 | 7.3 |

## Cross-validation of the tuning

What the tuning chose, on the train and val sessions and the dev faults; the test is not read.

### hotel

| model | F1 | F1, scenario left out | alarm % | top@1 % | top@3 % | code |
|---|---|---|---|---|---|---|
| pca | 0.671 | 0.66 | 2.7 | 62.8 | 74.5 | cb1622f |
| pca-TM | 0.757 | 0.705 | 1.3 | 69 | 73.1 | cb1622f |
| AA | 0.824 | 0.824 | 3.5 | 74.5 | 83.4 | d7428f8 |
| AB | 0.788 | 0.788 | 2.4 | 69 | 75.2 | d7428f8 |
| AC | 0.794 | 0.785 | 2.4 | 66.2 | 77.9 | d7428f8 |
| AD | 0.818 | 0.818 | 2.9 | 71 | 84.1 | d7428f8 |
| AE | 0.803 | 0.802 | 2.1 | 68.3 | 72.4 | d7428f8 |
| AC-TM | 0.812 | 0.801 | 1.8 | 71 | 80.7 | d7428f8 |
| AC-TM-HEL | 0.802 | 0.783 | 2.7 | 77.9 | 89.7 | e39e077 |
| AC-TM-PoE | 0.848 | 0.842 | 1.5 | 73.8 | 82.8 | e39e077 |

### social

| model | F1 | F1, scenario left out | alarm % | top@1 % | top@3 % | code |
|---|---|---|---|---|---|---|
| pca | 0.728 | 0.684 | 1.9 | 55.5 | 67.7 | cb1622f |
| pca-TM | 0.759 | 0.744 | 2.4 | 71.6 | 77.4 | cb1622f |
| AA | 0.704 | 0.725 | 6.3 | 63.2 | 75.5 | d7428f8 |
| AB | 0.721 | 0.721 | 4.4 | 63.9 | 74.2 | d7428f8 |
| AC | 0.722 | 0.722 | 2.1 | 68.4 | 74.8 | d7428f8 |
| AD | 0.736 | 0.736 | 2.3 | 63.2 | 73.5 | cb1622f |
| AE | 0.717 | 0.719 | 2.5 | 65.2 | 72.9 | d7428f8 |
| AC-TM | 0.745 | 0.745 | 2.1 | 76.1 | 82.6 | d7428f8 |
| AC-TM-HEL | 0.754 | 0.754 | 2.1 | 67.7 | 83.9 | e39e077 |
| AC-TM-PoE | 0.757 | 0.757 | 2 | 66.5 | 83.9 | e39e077 |
