"""vLLM generation for experiment 13 (run on a GPU node; module py-vllm). Resumable: appends one JSON row per
(manifest row, rep) to --out; skips row_ids already complete. Keeps full text, token counts, finish/stop reasons.
Usage: python3 run_gen.py --model <path> --out results/raw_<tag>.jsonl [--limit N] [--offset K]"""
import argparse, hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--offset", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--chunk", type=int, default=40)
a = ap.parse_args()
rows = C.read_jsonl(os.path.join(C.INPUTS, "manifest.jsonl"))
rows = rows[a.offset: a.offset + a.limit] if a.limit else rows[a.offset:]
done = set()
if os.path.exists(a.out):
    done = {json.loads(l)["row_id"] for l in open(a.out) if l.strip()}
todo = [r for r in rows if r["row_id"] not in done]
print("todo", len(todo), "done", len(done), flush=True)
from vllm import LLM, SamplingParams
llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=8192,
          enforce_eager=False, trust_remote_code=True)
tok = llm.get_tokenizer()
progs = C.programs()
for i in range(0, len(todo), a.chunk):
    ch = todo[i:i + a.chunk]
    prompts = [tok.apply_chat_template([{"role": "user", "content": r["user_message"]}], tokenize=False,
                                       add_generation_prompt=True) for r in ch]
    sps = [SamplingParams(n=C.REPS, temperature=C.TEMPERATURE, top_p=C.TOP_P, max_tokens=C.MAX_TOKENS,
                          seed=int(hashlib.sha256(("exp13|" + r["row_id"]).encode()).hexdigest()[:8], 16))
           for r in ch]
    outs = llm.generate(prompts, sps)
    with open(a.out, "a") as fh:
        for r, p, o in zip(ch, prompts, outs):
            reps = [{"rep": k, "text": c.text, "n_tokens": len(c.token_ids), "finish_reason": c.finish_reason,
                     "stop_reason": c.stop_reason} for k, c in enumerate(o.outputs)]
            fh.write(json.dumps({"row_id": r["row_id"], "prompt_sha256": C.sha256(p),
                                 "prompt_tokens": len(o.prompt_token_ids), "reps": reps},
                                ensure_ascii=False) + "\n")
    print("chunk", i // a.chunk, "written", len(ch), flush=True)
