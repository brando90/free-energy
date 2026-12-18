"""Shared definitions for experiment 13 (R1-Distill instruction + visible reasoning, paired control).

Fixed from the original B2 arm (src_vendored/arm_b_original.py): model, snapshot, bf16, max_model_len 8192,
temperature 0.6, top_p 0.95, n=4, max_tokens 3000, same user-turn text, same injection builder, same validator.
Changes (disclosed in PROTOCOL.md): stop strings no longer end generation inside the thinking channel (applied
post hoc as a legacy view), clip_trace cuts at the print/output line only, full text + token/finish metadata kept.
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
SRC = os.path.join(EXP, "src_vendored")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import trace_format as tf          # noqa: E402
import inject as inj_mod           # noqa: E402
import validate as val_mod         # noqa: E402
from interp import parse_program   # noqa: E402

INPUTS = os.path.join(EXP, "inputs")
RESULTS = os.path.join(EXP, "results")
MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MODEL_REV = "09db661939bdd5a289fea1b3c7cbd4c555562bca"
DS_EOS = "<｜end▁of▁sentence｜>"
CELLS = ("onehop_kc1", "deep_kc5")          # depth 1, depth 5
CELL_SHAPE = {"onehop_kc1": "kc1", "deep_kc5": "kc5"}
DEPTH = {"onehop_kc1": 1, "deep_kc5": 5}
REPS = 4
TEMPERATURE, TOP_P, MAX_TOKENS = 0.6, 0.95, 3000
LEGACY_STOPS = ["\nQ:", "\nProgram:"]
PRINT_LINE_RE = re.compile(r"^\s*line\s+\d+\s*:\s*print\(.*\)\s*;\s*output\s*=", re.I)
LEGACY_OUTPUT_LINE_RE = re.compile(r"print\(out\)|output\s*=")

# ---- frozen instruction slot ------------------------------------------------
# September A3 text (e12_api.py ARMS["A3"], paper-framing-polish 264dcc8). The exact November reasoning-on
# rebuttal string was NOT recoverable (see PROTOCOL.md), so this is the "September-A3 variant", a distinct test.
A3_INSTRUCTION = (
    "Before using any already-computed value in a later step, re-verify it "
    "by redoing its computation. If a value is wrong, correct it and "
    "continue from the corrected value.\n"
    "Worked example (illustration only; not part of the task below and "
    "unrelated to it): an earlier step recorded total_apples = 6 + 5 = 12. "
    "Before reusing total_apples, re-add: 6 + 5 = 11, not 12, so the "
    "recorded value is wrong. Correct it to total_apples = 11, then "
    "continue every later step from 11 (e.g. if the next step is "
    "baskets = total_apples - 3, compute 11 - 3 = 8, not 9)."
)
ARMS = {"original": "", "worked": A3_INSTRUCTION}


def sha256(s):
    return hashlib.sha256(s.encode()).hexdigest()


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def programs():
    return {p["program_id"]: p for p in read_jsonl(os.path.join(INPUTS, "programs.jsonl"))}


def gold():
    return {r["program_id"]: r["gold_full_text"] for r in read_jsonl(os.path.join(INPUTS, "gold_raw.jsonl"))
            if r["solved"]}


def user_message(prog, prefix_text, arm):
    """B2 user turn byte-identical to arm_b.py stage_b2; the worked arm prepends instr + blank line."""
    listing = tf.make_listing_text(prog["stmt_texts"])
    user = (tf.INSTRUCTION + tf.EXEMPLARS + "Program:\n" + listing +
            "\n\nA partial trace of this program has already been written; it is "
            "shown below under \"Trace:\". Continue it. Write only the remaining "
            "trace lines, in order, in the exact same format, picking up "
            "immediately after the last line shown. Do not repeat lines that are "
            "already written.\n\nTrace:\n" + prefix_text.rstrip("\n"))
    instr = ARMS[arm].strip()
    return (instr + "\n\n" + user) if instr else user


def build_prefixes(prog, cell, gold_text):
    """Perturbed prefix = existing build_injection. Matched correct prefix = the model's own gold lines
    through the site line j, unchanged (same lines as the perturbed prefix except the planted value)."""
    b = inj_mod.build_injection(prog, cell, gold_text)
    correct_prefix = b["prefix_text"].rsplit(b["injected_trace_line"] + "\n", 1)[0] + b["original_trace_line"] + "\n"
    return b, correct_prefix


def clip_new(text):
    """Keep lines through the first real 'line N: print(..); output = ..' line (not any prose containing output=)."""
    if not text:
        return text
    out = []
    for ln in text.split("\n"):
        out.append(ln)
        if PRINT_LINE_RE.search(ln):
            break
    return "\n".join(out)


def clip_legacy(text):
    if not text:
        return text
    out = []
    for ln in text.split("\n"):
        out.append(ln)
        if LEGACY_OUTPUT_LINE_RE.search(ln):
            break
    return "\n".join(out)


def grade(prog, m, continuation):
    inj = {"cf": m["cf"], "planted_var": m["planted_var"], "planted_value": m["planted_value"],
           "force_after_line": m["force_after_line"], "expected_lines_from": m["expected_lines_from"]}
    return val_mod.classify_run(parse_program(prog["stmt_texts"]), prog, inj, continuation)


def label_perturbed(met):
    """Mutually exclusive: propagated / correct / other_wrong / no_output (no precedence rule needed)."""
    if met["no_output_claim"]:
        return "no_output"
    a, v = bool(met["final_output_absorbed"]), bool(met["final_output_valid"])
    assert not (a and v), "propagated and correct overlap"
    return "propagated" if a else "correct" if v else "other_wrong"


def label_correct_prefix(met):
    if met["no_output_claim"]:
        return "no_output"
    return "correct_final" if met["final_output_valid"] else "false_correction"
