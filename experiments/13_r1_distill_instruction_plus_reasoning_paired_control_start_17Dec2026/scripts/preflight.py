"""CPU preflight for experiment 13. Writes results/preflight.json and (when all checks pass) the frozen
inputs/manifest.jsonl (1,920 rows, prompt text and sha256 per row). No inference.
Run: python3 -I scripts/preflight.py   (from the experiment folder)"""
import collections
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

progs, gold = C.programs(), C.gold()
checks = {}

# 1. cohort: exactly 60 gold-solved programs per cell, from the frozen original cohort
cohort = {}
for cell in C.CELLS:
    ids = sorted(p for p, pr in progs.items() if pr["shape"] == C.CELL_SHAPE[cell] and p in gold)
    cohort[cell] = ids
checks["cohort_sizes"] = {c: len(v) for c, v in cohort.items()}
assert all(len(v) == 60 for v in cohort.values())

# 2. byte-equality of perturbed prefixes with the stored B2 manifest + re-execution of gold
b2 = C.read_jsonl(os.path.join(C.INPUTS, "b2_validated.jsonl"))
old_prefix = {(r["program_id"], r["cell"]): r["prefix_text"] for r in b2}
gold_ok, prefix_equal, bad = 0, 0, []
manifest = []
for cell in C.CELLS:
    for pid in cohort[cell]:
        pr = progs[pid]
        ev = C.inj_mod.gold_solve_eval(pr, gold[pid])
        gold_ok += bool(ev["solved"])
        b, corr = C.build_prefixes(pr, cell, gold[pid])
        prefix_equal += (old_prefix.get((pid, cell)) == b["prefix_text"])
        # matched control validity: identical through line j-1, differ only at the site line, same line count
        pl, cl = b["prefix_text"].split("\n"), corr.split("\n")
        ok = (len(pl) == len(cl) and pl[:-2] == cl[:-2] and pl[-2] != cl[-2]
              and cl[-2] == b["original_trace_line"] and corr.endswith("\n"))
        if not ok:
            bad.append([pid, cell])
        base = {"program_id": pid, "cell": cell, "depth": C.DEPTH[cell], "shape": C.CELL_SHAPE[cell],
                "force_after_line": b["force_after_line"], "expected_lines_from": b["expected_lines_from"],
                "planted_var": b["planted_var"], "planted_value": b["planted_value"], "true_value": b["true_value"],
                "site_line": b["site_line"]}
        for ptype, ptxt in (("perturbed", b["prefix_text"]), ("correct", corr)):
            for arm in ("original", "worked"):
                user = C.user_message(pr, ptxt, arm)
                row = dict(base)
                row.update({"prefix_type": ptype, "arm": arm, "cf": ptype == "perturbed", "prefix_text": ptxt,
                            "user_message": user, "user_sha256": C.sha256(user)})
                if ptype == "correct":
                    row.update({"planted_var": None, "planted_value": None})
                row["row_id"] = "%s|%s|%s|%s" % (pid, cell, ptype, arm)
                manifest.append(row)
checks["gold_reexecuted_solved"] = gold_ok
checks["perturbed_prefix_byte_equal_old_B2_manifest"] = prefix_equal
checks["matched_correct_prefix_invalid"] = bad
assert gold_ok == 120 and prefix_equal == 120 and not bad

# 3. independent reproduction of the old B2 baseline summary (re-grade stored continuations)
old = collections.defaultdict(lambda: collections.Counter())
for r in b2:
    if r["cell"] not in C.CELLS:
        continue
    pr = progs[r["program_id"]]
    met = C.grade(pr, r, r["continuation"])
    old[r["cell"]]["n"] += 1
    old[r["cell"]]["absorbed"] += bool(met["final_output_absorbed"])
    old[r["cell"]]["stored_absorbed"] += bool(r["final_output_absorbed"])
    old[r["cell"]]["valid"] += bool(met["final_output_valid"])
    old[r["cell"]]["regrade_matches_stored"] += (met["final_output_absorbed"] == r["final_output_absorbed"]
                                                 and met["final_output_valid"] == r["final_output_valid"])
summ = json.load(open(os.path.join(C.INPUTS, "summary_arm_b.json")))
checks["old_B2_regrade"] = {c: dict(v) for c, v in old.items()}
checks["old_B2_summary_final_output_absorbed"] = {
    c: summ["B2"][c]["final_output_absorbed"] for c in C.CELLS}
for c in C.CELLS:
    assert old[c]["n"] == 240 and old[c]["absorbed"] == 222 == old[c]["stored_absorbed"], old[c]

# 4. label exclusivity on re-graded old rows, and instruction/example overlap with cohort programs
over = []
for pid, pr in progs.items():
    txt = " ".join(pr["stmt_texts"])
    for w in ("total_apples", "baskets", "apples"):
        if w in txt:
            over.append([pid, w])
checks["instruction_variable_name_overlap_with_programs"] = over
checks["instruction_sha256"] = C.sha256(C.ARMS["worked"])
checks["instruction_is"] = "September A3 (e12_api.py ARMS['A3'] @264dcc8); exact November string not recovered"
checks["base_prompt_sha256"] = C.tf.prompt_sha256()
checks["manifest_rows"] = len(manifest)
checks["manifest_by_arm_prefix_depth"] = {"%s|%s|d%d" % k: v for k, v in collections.Counter((m["arm"], m["prefix_type"], m["depth"]) for m in manifest).items()}
checks["planned_outputs"] = len(manifest) * C.REPS
assert len(manifest) * C.REPS == 1920 and not over
os.makedirs(C.RESULTS, exist_ok=True)
C.write_jsonl(os.path.join(C.INPUTS, "manifest.jsonl"), manifest)
checks["manifest_sha256"] = C.sha256(open(os.path.join(C.INPUTS, "manifest.jsonl")).read())
json.dump(checks, open(os.path.join(C.RESULTS, "preflight.json"), "w"), indent=1)
print(json.dumps(checks, indent=1))
