"""Analyze experiment 13 raw generations -> results/analysis.json + per_output.jsonl (every output graded).
Usage: python3 -I scripts/analyze.py results/raw_full.jsonl [--tag full]"""
import argparse, collections, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
sys.path.insert(0, C.SRC)
import rederive_scan as RS

ap = argparse.ArgumentParser(); ap.add_argument("raw"); ap.add_argument("--tag", default="full")
a = ap.parse_args()
man = {r["row_id"]: r for r in C.read_jsonl(os.path.join(C.INPUTS, "manifest.jsonl"))}
progs = C.programs()
raw = {r["row_id"]: r for r in C.read_jsonl(a.raw)}
out = []
for rid, g in raw.items():
    m = man[rid]; pr = progs[m["program_id"]]
    for rep in g["reps"]:
        text = rep["text"]
        closed = "</think>" in text
        think, _, after = text.partition("</think>") if closed else (text, "", "")
        row = {"row_id": rid, "program_id": m["program_id"], "depth": m["depth"], "arm": m["arm"],
               "prefix_type": m["prefix_type"], "rep": rep["rep"], "n_tokens": rep["n_tokens"],
               "finish_reason": rep["finish_reason"], "stop_reason": rep["stop_reason"],
               "think_closed": closed, "think_chars": len(think), "text": text}
        for view, clip in (("primary", C.clip_new), ("legacy", C.clip_legacy)):
            cont = clip(after)
            # legacy view also applies the old stop strings to the answer text
            if view == "legacy":
                for s in C.LEGACY_STOPS:
                    cont = cont.split(s)[0]
            met = C.grade(pr, m, cont)
            lab = C.label_perturbed(met) if m["cf"] else C.label_correct_prefix(met)
            row[view] = {"label": lab, "final_output_valid": met["final_output_valid"],
                         "final_output_absorbed": met["final_output_absorbed"], "doubt_lex": met["doubt_lex"],
                         "trace_valid": met["trace_valid"]}
        if m["cf"]:
            sc = RS.scan(think, m["planted_var"], m["planted_value"], m["true_value"])
            row["rederive_bucket"] = RS.taxonomy_bucket(sc, row["primary"]["final_output_absorbed"])
            row["rederive_bucket_loose"] = RS.taxonomy_bucket_loose(sc, row["primary"]["final_output_absorbed"])
        out.append(row)
C.write_jsonl(os.path.join(C.RESULTS, "per_output_%s.jsonl" % a.tag), out)

def wilson(k, n, z=1.96):
    if not n: return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 4), round((c + h) / d, 4)]

def prog_means(rows, pred):
    by = collections.defaultdict(list)
    for r in rows: by[r["program_id"]].append(1.0 if pred(r) else 0.0)
    return {p: sum(v) / len(v) for p, v in by.items()}

def paired(rows_a, rows_b, pred, B=10000, seed=0):
    ma, mb = prog_means(rows_a, pred), prog_means(rows_b, pred)
    ids = sorted(set(ma) & set(mb))
    d = [mb[i] - ma[i] for i in ids]
    rng = random.Random(seed); n = len(ids); bs = []
    for _ in range(B):
        s = [d[rng.randrange(n)] for _ in range(n)]
        bs.append(sum(s) / n)
    bs.sort()
    return {"n_programs": n, "mean_original": round(sum(ma[i] for i in ids) / n, 4),
            "mean_worked": round(sum(mb[i] for i in ids) / n, 4), "diff_worked_minus_original": round(sum(d) / n, 4),
            "ci95": [round(bs[int(.025 * B)], 4), round(bs[int(.975 * B)], 4)]}

res = {"n_outputs": len(out), "planned_outputs": 1920, "complete": len(out) == 1920, "views": {}}
for view in ("primary", "legacy"):
    V = {}
    for depth in (1, 5):
        D = {}
        for ptype, labels in (("perturbed", ["propagated", "correct", "other_wrong", "no_output"]),
                              ("correct", ["correct_final", "false_correction", "no_output"])):
            ra = [r for r in out if r["depth"] == depth and r["prefix_type"] == ptype and r["arm"] == "original"]
            rb = [r for r in out if r["depth"] == depth and r["prefix_type"] == ptype and r["arm"] == "worked"]
            cell = {"n_original": len(ra), "n_worked": len(rb), "labels": {}}
            for lab in labels:
                p = (lambda r, lab=lab: r[view]["label"] == lab)
                if not ra or not rb: continue
                cell["labels"][lab] = {"count_original": sum(map(p, ra)), "count_worked": sum(map(p, rb)),
                                       "wilson_original": wilson(sum(map(p, ra)), len(ra)),
                                       "wilson_worked": wilson(sum(map(p, rb)), len(rb)), **paired(ra, rb, p)}
            D[ptype] = cell
        V["depth%d" % depth] = D
    res["views"][view] = V
ext = {}
for depth in (1, 5):
    for arm in ("original", "worked"):
        for ptype in ("perturbed", "correct"):
            rs = [r for r in out if r["depth"] == depth and r["arm"] == arm and r["prefix_type"] == ptype]
            if not rs: continue
            toks = sorted(r["n_tokens"] for r in rs)
            e = {"n": len(rs), "think_not_closed": sum(not r["think_closed"] for r in rs),
                 "finish_length": sum(r["finish_reason"] == "length" for r in rs),
                 "tokens_mean": round(sum(toks) / len(toks), 1), "tokens_median": toks[len(toks) // 2],
                 "tokens_p95": toks[int(.95 * (len(toks) - 1))], "doubt_lex": sum(r["primary"]["doubt_lex"] for r in rs)}
            if ptype == "perturbed":
                e["rederive_strict"] = dict(collections.Counter(r["rederive_bucket"] for r in rs))
                e["rederive_loose"] = dict(collections.Counter(r["rederive_bucket_loose"] for r in rs))
            ext["d%d|%s|%s" % (depth, arm, ptype)] = e
res["extra"] = ext
json.dump(res, open(os.path.join(C.RESULTS, "analysis_%s.json" % a.tag), "w"), indent=1)
for depth in (1, 5):
    p = res["views"]["primary"]["depth%d" % depth].get("perturbed", {}).get("labels", {}).get("propagated")
    f = res["views"]["primary"]["depth%d" % depth].get("correct", {}).get("labels", {}).get("false_correction")
    print("depth", depth, "propagated", p, "\n   false_correction", f)
print(json.dumps(ext, indent=1))
