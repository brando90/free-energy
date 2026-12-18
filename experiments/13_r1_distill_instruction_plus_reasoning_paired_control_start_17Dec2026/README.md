# 13: R1-Distill instruction + visible reasoning, paired control (started 17Dec2026)
Status: COMPLETE 2026-12-18 (full run 1,920/1,920; see results.md). Goal: fill the rebuttal's acknowledged missing cell (verification instruction + reasoning on R1-Distill-Qwen-7B) with matched correct-prefix controls. Protocol: PROTOCOL.md.
- `src_vendored/`: source copied from brando90/free-energy branch paper-framing-polish @264dcc8374a87ac4ac87ef95a02fe8af8b66510a (no branch merged). `arm_b_original.py` is the unmodified original runner.
- `inputs/`: frozen programs, gold, old B2 rows (anchor), manifest.jsonl.
- `scripts/`: common.py, preflight.py, oracle_check.py, tokencheck.py, run_gen.py, analyze.py.
- `results/`: preflight.json, oracle_check.json, tokencheck.json, pilot and full raw outputs (xz), per-output labels and analysis json.
Run: `python3 -I scripts/preflight.py` (CPU), then `scripts/run_gen.py` on a GPU node, then `scripts/analyze.py`.
