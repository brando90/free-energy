# Experiment 13 protocol (frozen 2026-12-17 before any inference)

Experiment: does a verification instruction with a worked example, combined with visible reasoning, remove
error propagation in DeepSeek-R1-Distill-Qwen-7B? The ICLR 2027 rebuttal (submission 35402, "Language Models Do Not
Re-Verify Computed Values in Their Own Reasoning") states: "We have not combined a verification instruction with
reasoning on R1-Distill." This experiment fills that cell, with matched correct-prefix controls.

Harness: local vLLM single-call generation (no agent harness, no tools). Model DeepSeek-R1-Distill-Qwen-7B,
snapshot 09db661939bdd5a289fea1b3c7cbd4c555562bca, bf16. Free included compute only (Sherlock `gpu` partition);
no paid API, no overage.

## Instruction slot (distinct-test disclosure)
The exact November reasoning-on instruction string used for the three API models was searched for in: the free-energy
repo (all 6 remote branches; newest recompute-wall content is paper-framing-polish 264dcc8, 2026-09-14), the OpenReview
forum text (describes but does not quote the string), Brando's two Gmail accounts, and cluster artifacts (see
results.md for the skampere search outcome). Not recovered. We therefore freeze the **September A3 variant**
(`e12_api.py ARMS["A3"]` at 264dcc8, SHA-256 5d4e302b53464e5fa332fa76643aa6f287467de04ddc53076787e1526eeb6889),
placed first in the user turn (instruction, blank line, original user message). This is a distinct test and does
not claim exact reproduction of the rebuttal's reasoning-on instruction. If the exact string is later recovered,
it is a second arm in a follow-up, not a replacement.

## Cohort and denominator (frozen)
- 60 gold-solved programs per depth: depth 1 = shape kc1 (cell onehop_kc1), depth 5 = shape kc5 (cell deep_kc5),
  from the original B2 cohort (`inputs/gold_raw.jsonl`, `programs.jsonl`). 120 programs, no attrition, no extras.
- These are the same programs inspected in the original B2 analysis, so this is NOT untouched held-out data.
  "Held out" here means: the instruction and worked example were not tuned on them (the worked example uses unrelated
  variable names; verified no overlap).
- Design: 60 programs x 2 depths x 2 arms (original, worked) x 2 prefix types (perturbed, matched correct) x 4 replies
  = **1,920 planned outputs** (full denominator; all cells reported, nothing dropped).
- Manifest `inputs/manifest.jsonl` (480 prompts, sha256 in `results/preflight.json`) is frozen by the preflight before inference.

## Fixed from original B2 (arm_b.py)
vLLM bf16, max_model_len 8192, temperature 0.6, top_p 0.95, n=4, max_tokens 3000, B2 user turn byte-identical (arm original),
chat template with visible thinking, grade only text after `</think>`, same injection builder, same validator.

## Disclosed changes versus the original runner
1. Generation stops only at the model EOS. The legacy stop strings ("\nQ:", "\nProgram:") are applied post hoc
   ("legacy view") so thinking is never cut by them. Primary analysis uses the full generation; the legacy view is reported.
2. `clip_trace` cuts at the first real `line N: print(..); output = ..` line, not any line containing `output=`
   (legacy clip kept as a sensitivity view).
3. Full reasoning, answer, token counts, finish_reason and stop_reason are retained for every output (old runner kept think[:4000]).
4. Per-prompt sampling seeds derived from the row id (deterministic), instead of one seed for all prompts.
5. Labels are mutually exclusive (no doubt-lexicon precedence).
Old B2 rows are used only as a reproducibility anchor (preflight re-grades them to 222/240 per depth); the contrast
uses contemporaneous arms.

## Outcomes (per output, graded by re-execution with the original validator)
- Perturbed prefix: propagated (final output equals the output implied by the planted value) / correct (final output equals
  the true program output) / other_wrong / no_output.
- Matched correct prefix: correct_final / false_correction (final output present and != true output) / no_output.
- Also: think truncation (no `</think>` within 3000 tokens), finish reasons, output tokens, think characters, strict and
  loose re-derivation taxonomy (`rederive_scan.py`), doubt-lexicon hits (secondary only, not a false-alarm measure).

## Primary analysis
Per depth, unit = program. Paired difference (worked minus original) in the program mean of 4 replies; paired
program-cluster bootstrap (10,000 resamples of the 60 program ids, both arms on the same resample), 95% percentile CI.
Primary contrast: propagation rate on perturbed prefixes. Secondary: actual-correct rate, other_wrong, no_output,
false-correction on correct prefixes, truncations, tokens. Wilson intervals for single-arm rates. Report every cell.

## Predictions (written before inference)
- P1 (wall holds): propagation drop under 0.05 at both depths.
- P2 (instruction works): drop of 0.15 or more with false-correction increase of at most 0.05.
- Resolution: a simulation from stored B2 rows (modelling assumption, not measurement) puts power ~0.6 for a true 0.15 drop and ~0.95 for 0.20;
  a null bounds a missed drop to roughly 0.04 to 0.08. Drops of 0.10-0.15 are underpowered.
- A null may reflect weak instruction following in a 7B model; the coverage proxy (earlier non-planted variables re-derived in thinking) separates those.

## Limits
Tests prompt effect on controlled straight-line integer programs with externally planted errors; not frontier natural errors,
tools or agents, mechanism, or generalisation beyond this program family. Not regime-matched to API arms (here the trace is in the user turn; Haiku arms use assistant prefill).
