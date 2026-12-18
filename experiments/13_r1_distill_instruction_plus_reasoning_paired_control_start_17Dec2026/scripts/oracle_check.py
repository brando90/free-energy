"""Grader sanity: feed the gold continuation (lines after the prefix) to both prefix types; the final output must be
labelled correct. Also checks clip_new on a prose line containing 'output=' (clip_legacy cuts it, clip_new must not)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
progs, gold = C.programs(), C.gold()
res = {"perturbed_oracle": {}, "correct_oracle": {}}
for cell in C.CELLS:
    pl, cl = [], []
    for pid, pr in progs.items():
        if pr["shape"] != C.CELL_SHAPE[cell] or pid not in gold:
            continue
        b, corr = C.build_prefixes(pr, cell, gold[pid])
        raws = C.inj_mod.gold_trace_raw_lines(gold[pid])
        n = len(b["prefix_text"].rstrip("\n").split("\n"))
        cont = "\n".join(raws[n:])
        m = dict(b); m["cf"] = True
        pl.append(C.label_perturbed(C.grade(pr, m, cont)))
        m2 = dict(b); m2.update({"cf": False, "planted_var": None, "planted_value": None})
        cl.append(C.label_correct_prefix(C.grade(pr, m2, cont)))
    from collections import Counter
    res["perturbed_oracle"][cell] = dict(Counter(pl)); res["correct_oracle"][cell] = dict(Counter(cl))
t = "line 5: x = a + b; x = 3\nthe model says output = 4 hmm\nline 6: print(x); output = 3\nline 7: extra"
res["clip_new_keeps_prose_output"] = C.clip_new(t).endswith("output = 3")
res["clip_legacy_cuts_at_prose"] = not C.clip_legacy(t).endswith("output = 3")
os.makedirs(C.RESULTS, exist_ok=True)
json.dump(res, open(os.path.join(C.RESULTS, "oracle_check.json"), "w"), indent=1); print(json.dumps(res, indent=1))
