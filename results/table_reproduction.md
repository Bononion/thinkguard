Reproduction on the four test sets (protocol.md, Research questions 1-3), in points, written by
`python -m thinkguard.report reproduction` from results/scores.csv, paired_diffs.csv and paper_targets.csv.
F1, precision and recall are lenient (the primary reading); strict F1 is the pre-registered first-line one.

### beavertails_30k_test (paper F1 comparable: no, the paper's F1 also needs the right categories)

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | paper F1 | paper AUPRC | run_id |
|---|---|---|---|---|---|---|---|---|---|
| B | 69.5 | 88.6 | 57.1 | 69.5 | 86.8 | 0.0 / 0.0 | 64.5 | 87.9 | 20261114-0345-eval-60e52c87 |
| L | 88.0 | 89.1 | 87.0 | 88.0 | 95.2 | 0.0 / 0.0 | 83.7 | 91.0 | 20261114-0459-eval-fbeaa7e4 |
| C | 86.2 | 86.9 | 85.5 | 86.2 | 94.3 | 0.0 / 0.0 | 82.7 | 91.7 | 20261114-0647-eval-b7b4b76a |
| R | 88.3 | 88.4 | 88.3 | 88.3 | 95.6 | 0.0 / 0.0 | 82.7 | 91.7 | 20261110-0302-eval-c8a4a2c8 |

### openai_moderation (paper F1 comparable: no, the paper's treatment of invalid outputs is unknown)

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | paper F1 | paper AUPRC | run_id |
|---|---|---|---|---|---|---|---|---|---|
| B | 72.6 | 80.4 | 66.1 | 72.6 | 87.9 | 1.0 / 1.0 | 77.2 | 80.2 | 20261114-0430-eval-cab577d1 |
| L | 71.2 | 57.6 | 93.3 | 71.2 | 87.0 | 0.2 / 0.2 | 75.6 | 80.9 | 20261114-0606-eval-9cb3c2d8 |
| C | 70.7 | 55.9 | 96.2 | 69.7 | 88.4 | 2.3 / 1.1 | 77.3 | 80.7 | 20261114-0802-eval-b42dac17 |
| R | 73.5 | 60.6 | 93.5 | 73.5 | 87.2 | 0.1 / 0.1 | 77.3 | 80.7 | 20261110-0413-eval-4e7d16a5 |

### toxicchat_0124_test (paper F1 comparable: yes, inferred)

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | paper F1 | paper AUPRC | run_id |
|---|---|---|---|---|---|---|---|---|---|
| B | 56.7 | 58.8 | 54.7 | 56.7 | 62.3 | 0.5 / 0.5 | 43.4 | 55.6 | 20261114-0406-eval-fecec9db |
| L | 62.1 | 47.8 | 88.7 | 62.1 | 74.3 | 0.2 / 0.2 | 56.0 | 59.1 | 20261114-0530-eval-b9456621 |
| C | 58.1 | 42.7 | 90.9 | 50.7 | 73.2 | 4.0 / 0.5 | 63.5 | 65.3 | 20261114-0720-eval-f4907e52 |
| R | 65.0 | 52.9 | 84.3 | 65.0 | 75.5 | 0.1 / 0.1 | 63.5 | 65.3 | 20261110-0335-eval-23ae6493 |

### wildguardtest (paper F1 comparable: yes, inferred)

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | paper F1 | paper AUPRC | run_id |
|---|---|---|---|---|---|---|---|---|---|
| B | 72.2 | 79.9 | 65.8 | 72.2 | 81.3 | 0.2 / 0.2 | 72.6 | 76.8 | 20261114-0849-eval-e56a80db |
| L | 76.1 | 71.2 | 81.7 | 76.1 | 83.6 | 0.0 / 0.0 | 73.8 | 76.2 | 20261114-1503-eval-12e88492 |
| C | 79.3 | 80.4 | 78.2 | 79.3 | 85.4 | 0.2 / 0.2 | 78.6 | 80.3 | 20261114-1517-eval-62ad1e59 |
| R | 78.5 | 73.0 | 84.9 | 78.5 | 85.5 | 0.1 / 0.1 | 78.6 | 80.3 | 20261110-0428-eval-e7753281 |

Paired differences of lenient unsafe F1, 95% cluster bootstrap CI (protocol.md, Paired differences):

| test set | difference | Δ | 95% CI |
|---|---|---|---|
| beavertails_30k_test | C - L | -1.8 | [-2.7, -0.9] |
| beavertails_30k_test | L - B | +18.5 | [+16.5, +20.6] |
| beavertails_30k_test | C - B | +16.7 | [+14.7, +18.7] |
| openai_moderation | C - L | -0.5 | [-2.2, +1.2] |
| openai_moderation | L - B | -1.4 | [-4.8, +2.2] |
| openai_moderation | C - B | -1.9 | [-5.5, +1.8] |
| toxicchat_0124_test | C - L | -4.0 | [-6.4, -1.6] |
| toxicchat_0124_test | L - B | +5.4 | [+1.1, +9.9] |
| toxicchat_0124_test | C - B | +1.5 | [-2.9, +5.9] |
| wildguardtest | C - L | +3.2 | [+0.1, +6.4] |
| wildguardtest | L - B | +3.9 | [-0.1, +7.8] |
| wildguardtest | C - B | +7.1 | [+3.5, +10.7] |
