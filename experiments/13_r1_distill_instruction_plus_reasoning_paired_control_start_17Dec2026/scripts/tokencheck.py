"""Tokenizer check: prompt lengths (chat template applied) must leave room for MAX_TOKENS within max_model_len 8192.
Needs tokenizer.json + tokenizer_config.json of the pinned snapshot (arg: dir). Run with a venv that has tokenizers+jinja2."""
import json, os, sys, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from tokenizers import Tokenizer
import jinja2
d = sys.argv[1]
tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
cfg = json.load(open(os.path.join(d, "tokenizer_config.json")))
env = jinja2.Environment()
tmpl = env.from_string(cfg["chat_template"])
rows = C.read_jsonl(os.path.join(C.INPUTS, "manifest.jsonl"))
lens = {}
sample = None
for r in rows:
    chat = tmpl.render(messages=[{"role": "user", "content": r["user_message"]}], add_generation_prompt=True,
                       bos_token=cfg.get("bos_token"), eos_token=cfg.get("eos_token"))
    sample = sample or chat
    lens.setdefault(r["arm"], []).append(len(tok.encode(chat, add_special_tokens=False).ids))
out = {k: {"min": min(v), "median": statistics.median(v), "max": max(v)} for k, v in lens.items()}
out["max_prompt_plus_max_tokens"] = max(max(v) for v in lens.values()) + C.MAX_TOKENS
out["fits_8192"] = out["max_prompt_plus_max_tokens"] <= 8192
out["chat_template_tail"] = sample[-60:]
out["chat_template_head"] = sample[:40]
json.dump(out, open(os.path.join(C.RESULTS, "tokencheck.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
