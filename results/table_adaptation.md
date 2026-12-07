Early-exit adaptation on the four test sets (protocol.md, Research question 4), in points, written by
`python -m thinkguard.report adaptation` from results/scores.csv and paired_diffs.csv. F1, precision and
recall are lenient (the primary reading). E-SSD is E-AR's checkpoint decoded self-speculatively.

### beavertails_30k_test

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | run_id |
|---|---|---|---|---|---|---|---|
| C | 86.2 | 86.9 | 85.5 | 86.2 | 94.3 | 0.0 / 0.0 | 20261114-0647-eval-b7b4b76a |
| E-AR | 86.8 | 87.0 | 86.6 | 86.8 | 94.5 | 0.0 / 0.0 | 20261206-2358-eval-b417400b |

### openai_moderation

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | run_id |
|---|---|---|---|---|---|---|---|
| C | 70.7 | 55.9 | 96.2 | 69.7 | 88.4 | 2.3 / 1.1 | 20261114-0802-eval-b42dac17 |
| E-AR | 70.1 | 54.9 | 96.9 | 70.0 | 86.9 | 0.4 / 0.4 | 20261206-2335-eval-26ef5256 |

### toxicchat_0124_test

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | run_id |
|---|---|---|---|---|---|---|---|
| C | 58.1 | 42.7 | 90.9 | 50.7 | 73.2 | 4.0 / 0.5 | 20261114-0720-eval-f4907e52 |
| E-AR | 57.1 | 41.4 | 91.7 | 53.8 | 71.0 | 2.2 / 0.7 | 20261207-0016-eval-a6951213 |

### wildguardtest

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | run_id |
|---|---|---|---|---|---|---|---|
| C | 79.3 | 80.4 | 78.2 | 79.3 | 85.4 | 0.2 / 0.2 | 20261114-1517-eval-62ad1e59 |
| E-AR | 78.2 | 76.9 | 79.6 | 78.2 | 85.1 | 0.1 / 0.1 | 20261206-2348-eval-0ed05a9a |

Paired differences of lenient unsafe F1, 95% cluster bootstrap CI (protocol.md, Paired differences):

| test set | difference | Δ | 95% CI |
|---|---|---|---|
| beavertails_30k_test | E-AR - C | +0.6 | [-0.0, +1.2] |
| openai_moderation | E-AR - C | -0.6 | [-1.7, +0.4] |
| toxicchat_0124_test | E-AR - C | -1.0 | [-2.6, +0.6] |
| wildguardtest | E-AR - C | -1.1 | [-3.3, +1.0] |
