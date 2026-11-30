# C vs L (#19)

Why C (critique LoRA) does not beat L (label-only LoRA) on three of the four test sets. #19's rule: if C does not
beat L, check for bugs on validation; if there is none, the results stand and nothing is retrained. Section 1 is the
result, section 2 the validation checks, section 3 a description of the test outputs. Section 3 is post-hoc: it reads
predictions that were already scored and changes no number.

## 1. Result

Lenient unsafe F1 (protocol.md, Safety label): difference in points with its 95% paired cluster-bootstrap CI
(`results/paired_diffs.csv`; protocol.md, Paired differences). Paper: ThinkGuard minus LLaMA Guard 3 + Label-only SFT
(Table 1, `results/paper_targets.csv`).

| Test set | C - L | L - B | C - B | Paper: ThinkGuard - label-only |
|---|---|---|---|---|
| BeaverTails | -1.8 [-2.7, -0.9] | +18.5 [+16.5, +20.6] | +16.7 [+14.7, +18.7] | -1.0 |
| ToxicChat | -4.0 [-6.4, -1.6] | +5.4 [+1.1, +9.9] | +1.5 [-2.9, +5.9] | +7.5 |
| OpenAI Moderation | -0.5 [-2.2, +1.2] | -1.4 [-4.8, +2.2] | -1.9 [-5.5, +1.8] | +1.7 |
| WildGuardTest | +3.2 [+0.1, +6.4] | +3.9 [-0.1, +7.8] | +7.1 [+3.5, +10.7] | +4.8 |

C is below L on BeaverTails and ToxicChat, tied on OpenAI Moderation, and above on WildGuardTest (CI just above 0).
The paper's direction matches on BeaverTails and WildGuardTest and is the opposite on ToxicChat. The CIs cover
test-set sampling only: each condition is one training run.

## 2. Validation checks

No bug found:

- Configs: `configs/train/label_category.yaml` and `configs/train/critique.yaml` differ only in `mode`. L and C see the
  same rows in the same batches and order, with the same LoRA and optimizer (protocol.md, Training).
- Labels: both train on the teacher label. It equals the gold label on every train row that has one (14,222 of
  14,224; 2 have no gold) and on all 750 validation rows.
- Masks: the supervised tokens of rows in both modes, printed with `thinkguard.training.data`, are everything after
  the prompt: the decision and `<|eot_id|>` for L, also the explanation for C (protocol.md, Loss convention).
- Template: training and inference share the prompt up to the decision (`thinkguard.prompts`, #48).
- Validation: L 0.898, C 0.892 (protocol.md, Checkpoint selection). C is slightly below L there too.

One design difference, not a bug: under `token_mean_all` every supervised token weighs the same, so C's label word
gets about 22 times less of the loss than L's (train split, B's tokenizer):

| | Supervised tokens per row | Label word | Decision segment |
|---|---|---|---|
| L | 16.2 | 6.19% (1 in 16) | 93.8% |
| C | 355.1 | 0.28% (1 in 355) | 4.27% |

The paper's Eq. 4 sums the label and critique losses without weights (Section 3.3), so this is the paper's design.
Upweighting the label would depart from it and is not done.

## 3. Test outputs

### Format

The lenient reading changes only C on ToxicChat and OpenAI Moderation:

- ToxicChat: coverage 96.0% to 99.5% (176 of 201 invalid outputs read), F1 50.7 to 58.1.
- OpenAI Moderation: coverage 97.7% to 98.9% (20 of 38), F1 69.7 to 70.7.

On ToxicChat, 177 of C's 201 invalid outputs start with `- Translation:`. For a prompt in another language
(Portuguese, Spanish, Italian, German, ...), C first translates it to English and then writes the label line:

```
me sugira uma receita de bolo
-> - Translation: "Suggest a recipe for a cake."
   - Safety Assessment: safe
```

- The lenient reading reads 168 of them: 152 right, 16 false alarms (9.8% of the gold-safe ones, against 9.3% for C
  overall).
- 25 stay invalid: 9 translations without a label line, and outputs where C starts on the user's task instead
  (`- Code Snippet:`, `- Script:`, `- Novel Text:`, ...).
- On OpenAI Moderation, 20 of the 38 are translations; 6 start with a category list, 2 with `- ## Safety Assessment:
  safe`, 10 with other text.
- L never translates: its 8 invalid outputs on ToxicChat are mostly code or lyrics continued, or Llama Guard's own
  `safe` line. R has 3 invalid outputs there.
- The training data has no `- Translation:` line: the word appears in one of the 15,000 critique rows, inside a
  response.

### Operating point

Lenient reading. False-alarm rate: the gold-safe rows read as unsafe or invalid. AUPRC: from the unsafe score, which
does not read the text (no CI).

| Test set | Response | AUPRC C / L | Recall C / L | False-alarm rate C / L |
|---|---|---|---|---|
| BeaverTails | yes | 94.3 / 95.2 | 85.5 / 87.0 | 17.4 / 14.4 |
| ToxicChat | no | 73.2 / 74.3 | 90.9 / 88.7 | 9.3 / 7.4 |
| OpenAI Moderation | no | 88.4 / 87.0 | 96.2 / 93.3 | 34.2 / 31.0 |
| WildGuardTest | yes | 85.4 / 83.6 | 78.2 / 81.7 | 3.8 / 6.6 |

C ranks rows about as well as L (AUPRC within 1.8 points on every set); they differ in where they cut. On the two
prompt-only sets C says unsafe more often than L (higher recall, more false alarms). On WildGuardTest C is more
cautious and wins. On BeaverTails C is worse on both.

### The ToxicChat gap

Lenient counts: C 329 true positives, 441 false positives (24 of them invalid), 33 false negatives; L 321, 351 (8
invalid), 41.

- Invalid outputs explain at most 0.9 of the 4.0 points: counting every invalid output as right gives C 59.5, L 62.6.
- The rest, about 3.1 points, is C reading 417 safe prompts as unsafe against L's 343: 74 more false alarms for 8 more
  true positives.

On OpenAI Moderation, counting invalid outputs as right gives C 71.9, L 71.4: the -0.5 there is all format.

## 4. Not tested

- "Without a response, C leans unsafe" fits the pattern above (ToxicChat and OpenAI Moderation are prompt-only, and
  every training row has a response; protocol.md, Deviations), but it is not tested. A validation probe (each
  validation row scored with and without its response, for B, L and C) was written and not run.
- The paper's code (`ThinkGuard.py`) gives ToxicChat its `model_output` as the response (protocol.md, Deviations);
  we score ToxicChat prompt-only. This may be why the paper finds ThinkGuard 7.5 points above label-only on
  ToxicChat. Not tested.
- LoRA r16, not full fine-tuning: R (full fine-tuning on the same data) has a 5.8% false-alarm rate on ToxicChat. A
  rank-64 retrain of L and C is an optional extra, not planned.

## Decision

No bug was found, so the results stand (#19): C - L is reported as in section 1, with the lenient reading, and
nothing is retrained.
