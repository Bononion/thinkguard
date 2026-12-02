# Deviations and limitations

Every difference from the ThinkGuard paper and every design limit of this project (#94). The rules are in
`protocol.md`; this table only points to them. "Not described" means the paper does not say.

| item | paper | ours | expected impact | documented |
|---|---|---|---|---|
| Fine-tuning | full fine-tuning | LoRA r 16, alpha 32 on all attention and MLP projections | C reproduces the method, not the weights; may score below the paper | protocol.md, Deviations |
| Learning rate | 2e-5 | 2e-4 (LoRA's best lr is about 10x full fine-tuning's) | none intended; tuned for LoRA | protocol.md, Deviations |
| Loss normalization | not described | `token_mean_all`, no pilot comparison with `segment_mean` (#62) | the critique's long tokens may outweigh the label | protocol.md, Deviations |
| Training prompt | not given | LLaMA-Factory's llama3 template, assumed from the release | a template mismatch would lower R and C alike | protocol.md, Deviations; reports/prompt_contract.md |
| Evaluation prompt | `ThinkGuard.py`'s Llama Guard 3 prompt (S1-S14) | the training contract for every condition | our numbers are not the release's own harness | protocol.md, Deviations |
| Prompt-only sets | ToxicChat passes `model_output` too | ToxicChat and OpenAI Moderation scored on the prompt only, which training never contains | lower scores on those two sets | protocol.md, Deviations |
| B's template and reading | LLaMA Guard 3 under its own template | B under the contract, read in Llama Guard's format (`safe` / `unsafe` + S1-S14); no category or `paper.*` metrics. The reading was chosen after B's scores were seen | B is not the paper's LLaMA Guard 3 row | protocol.md, Deviations |
| Primary F1 | first-line F1, invalid outputs not described | lenient unsafe F1 (first valid label line anywhere), chosen after test scores were seen (#124); strict F1 kept for selection | a post-hoc choice; both readings are reported | protocol.md, Metrics; results/table_reproduction.md |
| AUPRC | no code | scikit-learn average precision of `log p(unsafe) - log p(safe)` | not guaranteed equal to the paper's AUPRC | protocol.md, Unsafe score and AUPRC |
| BeaverTails F1 | an unsafe prediction needs the right categories; the exact rule is not described | four readings, the closest to the paper used only for the gate | gate only; never between our conditions | reports/paper_protocol.md; protocol.md, Harness gate |
| Paper targets | Table 1 and Table 3; Table 4 / Sec 4.2 give other ThinkGuard numbers | Table 1 and Table 3 only | about 1 point of slack in what "the paper" means | reports/paper_protocol.md |
| Category macro F1 | not defined | 14 BeaverTails categories, equal weight, over all scored rows | not comparable to the paper's macro F1 | protocol.md, Categories; results/table_categories.md |
| Training data | not described | duplicates, duplicate conflicts, teacher-human conflicts and test overlaps removed; validation split grouped by prompt | fewer training rows; no test leakage | protocol.md, Training data filtering; reports/data_audit.md |
| Evaluation code after the freeze | — | `forward_score` keeps only the last position's logits (out of memory on an L4) | none: same score | protocol.md, Harness gate fixes |
| Backbone and seed | one backbone | one backbone (Llama Guard 3-8B), one training run with one seed per condition | CIs cover test sampling only, not seed variance | protocol.md, Paired differences |
| Overfit check (#14) | — | on B, not Llama Guard 3-1B | none on results | protocol.md, Deviations |
| Early-exit training | LayerSkip: early-exit loss + layer dropout, all exits | early-exit loss only, one exit (16) fixed before diagnostics; pilot compares two weights | lower draft acceptance than LayerSkip may reach | protocol.md, Deviations |
| C-FT (#74) | — | cut | a change from C to E is not separated from training longer | protocol.md, Deviations |
| E pilots' batching | — | L4 at microbatch 1 x accumulation 32, not 8 x 4 | same loss per step, not bit-identical | protocol.md, Deviations |
| Self-speculative decoding | LayerSkip reuses the draft's layers when verifying | transformers' `assistant_early_exit` recomputes them | the measured speedup is a lower bound | protocol.md, Deviations |
| Compute | not described | Colab Pro: L4 and A100 40 GB, one session per run | limits epochs, pilots and seeds | reports/compute_plan.md; reports/compute_ledger.csv |
| Human review (#86-#88) | — | not yet run | explanation quality is unmeasured until it runs | #86, #87, #88 |
