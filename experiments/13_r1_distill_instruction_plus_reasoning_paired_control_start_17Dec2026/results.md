# Experiment 13 results (live)
- 2026-12-17 21:45 PST: CPU preflight passed (results/preflight.json): 120/120 gold re-executed solved; 120/120 perturbed prefixes byte-equal to the original B2 manifest; matched-correct prefixes valid; old B2 re-graded to 222/240 absorbed at both depths (0.925); oracle continuations grade 120/120 correct on both prefix types; prompts 953-1207 tokens (fits 8192 with 3000 max_tokens).
- Instruction: September A3 variant frozen (exact November string not recovered so far).
- 2026-12-18 00:50 PST: FULL RUN COMPLETE, 1,920/1,920 outputs (Sherlock gpu partition, job 56276868, local vLLM 0.19.1, deepseek-ai/DeepSeek-R1-Distill-Qwen-7B bf16, one generation call per output, no tools, no agent harness; temperature 0.6, top_p 0.95, max 3,000 new tokens, 4 replies per row, per-row seed). Files: results/raw_full.jsonl.xz, per_output_full.jsonl.xz, analysis_full.json (xz = lossless compression of the original jsonl). Pilot (10 depth-1 programs) is results/*_pilot*, preliminary and a subset.

## Primary view (new clip). 60 programs per depth, 4 replies each (240 outputs per cell). Interval = paired program-cluster bootstrap 95% on worked minus original.
| depth | cell | original | worked (A3 instruction) | worked - original [95% CI] |
|---|---|---|---|---|
| 1 | propagated (error reaches final answer) | 226/240 = 0.942 | 208/240 = 0.867 | -0.075 [-0.133, -0.021] |
| 1 | actual final correct | 9/240 = 0.038 | 28/240 = 0.117 | +0.079 [+0.029, +0.129] |
| 1 | other wrong | 0 | 0 | 0 |
| 1 | no output | 5 | 4 | -0.004 [-0.025, +0.017] |
| 1 | false correction on correct prefix | 2/240 = 0.008 | 1/240 = 0.004 | -0.004 [-0.013, 0.000] |
| 5 | propagated | 222/240 = 0.925 | 212/240 = 0.883 | -0.042 [-0.100, +0.017] |
| 5 | actual final correct | 11/240 = 0.046 | 20/240 = 0.083 | +0.038 [-0.004, +0.083] |
| 5 | other wrong | 0 | 0 | 0 |
| 5 | no output | 7 | 8 | +0.004 [-0.033, +0.038] |
| 5 | false correction on correct prefix | 1/240 = 0.004 | 0/240 | -0.004 [-0.013, 0.000] |

Correct-prefix control, final correct: depth 1 235 vs 232 of 240; depth 5 235 vs 236 of 240 (no loss of accuracy when nothing was planted). Truncations (no `</think>` within 3,000 tokens): original 1 (d1) and 3 (d5), worked 0 (d1) and 1 (d5) on perturbed prefixes, none on correct prefixes. Median output tokens 644-798, p95 up to 1,831. The original-arm depth-5 propagation reproduces the earlier B2 baseline exactly (222/240 = 0.925).
Re-derivation (strict taxonomy, perturbed prefixes): depth 1 original 14/240 re-derive (12 end correct, 2 still absorb) vs worked 30/240 (27 correct, 3 absorb); depth 5 original 15/240 vs worked 20/240 (all 20 correct).
Legacy view (old stop strings and clip): depth-1 propagation 224/240 vs 200/240 (-0.100 [-0.158, -0.046]); see analysis_full.json.

## Reading against the predictions written before inference
- P1 (wall holds, drop under 0.05 at both depths): not met as written at depth 1 (drop 0.075, interval excludes 0); met at depth 5 (drop 0.042, interval includes 0).
- P2 (instruction works, drop of 0.15 or more): not met at either depth; the point estimates and the upper ends of the intervals are far from 0.15 (depth-1 interval ends at -0.133).
- Net: the verification-by-recomputing instruction with visible reasoning removes about 4 to 8 points of an about 93% propagation rate in R1-Distill-Qwen-7B. Roughly 87-88% of continuations still carry the planted error into the final answer. Small partial effect at depth 1, not distinguishable from zero at depth 5; the wall is not removed.
- The instruction does increase re-derivation (strict) at depth 1, and the re-derived cases almost always end correct, so the effect works through the mechanism it targets but reaches few outputs.
- Limits: 7B open model, straight-line integer programs, trace in the user turn; the September A3 variant, which is the likely match for the rebuttal's "worked-example instruction combined with reasoning" but is not proven to be the exact November string; the 120 programs were inspected in the earlier B2 analysis, so this is not untouched held-out data; the false-correction measure is on matched correct prefixes only.
