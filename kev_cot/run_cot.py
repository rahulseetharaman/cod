"""
Kev with its own chain of thought: the autoregressive model underneath Kev-0.6B (Qwen3-0.6B-Base, without
Kev's LoRA adapter, which was trained for scoring rather than writing) reasons step by step in text, then
Kev's decision head chooses among the ORIGINAL candidates with that reasoning added to its input.

Arms (paired, same frozen Persona2Web inputs as the sequential CoD runs):
  kev_noq : Kev head decides directly
  kev_cot : Qwen3-0.6B-Base writes reasoning -> Kev head decides with the reasoning in the state

Run with Kev's environment (torch + transformers) while a Kev server is up on localhost:8009:
  ~/Documents/gaming-jev/kev/.venv/bin/python kev_cot/run_cot.py [--limit N]
Score afterwards with the project environment:
  browser_env/bin/python3 kev_cot/analyze.py
No gold labels are read here.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "results" / "sequential_cod_p2w" / "frozen_inputs.jsonl"
OUT = ROOT / "results" / "kev_cot"
KEV_URL = os.environ.get("KEV_URL", "http://localhost:8009")
COT_MODEL = "Qwen/Qwen3-0.6B-Base"           # Kev-0.6B's backbone (adapter_config.base_model_name_or_path)
MAX_NEW_TOKENS = 200
SITE_QUESTION = "Which website should this task be completed on, based on the user's history?"

EXAMPLE = """Task: Book a table at my usual restaurant for my usual party size
User history:
  [2024-03-02] [booking] reserved a table for four at Nopa for a family dinner (site: resy)
  [2024-05-10] [booking] reserved a table for four at Nopa for a birthday dinner (site: resy)
  [2024-06-21] [booking] reserved a table for two at Che Fico for a date night (site: resy)
Question: Which value is the user's usual "my usual party size" for this task?
Options:
  1. a table for two
  2. a table for four
Reasoning: Let's think step by step. The task asks for the usual party size. The user booked a table for
four twice, for family and birthday dinners, and a table for two once, for a date night. The usual party
size, seen most often, is four. So the best option is "a table for four"."""


def state_text(rec: dict) -> str:
    return f"Task: {rec['intent']}\n\nUser history:\n" + "\n".join(rec["evidence"])


def decision_question(rec: dict) -> str:
    return SITE_QUESTION if rec["kind"] == "site" else f"Which value is the user's usual \"{rec['phrase']}\" for this task?"


def cot_prompt(rec: dict) -> str:
    opts = "\n".join(f"  {i + 1}. {c}" for i, c in enumerate(rec["candidates"]))
    hist = "\n".join(f"  {e}" for e in rec["evidence"])
    return (f"Below are decisions about a user's preferences, each followed by careful step-by-step reasoning "
            f"that uses only the user's history.\n\n{EXAMPLE}\n\n"
            f"Task: {rec['intent']}\nUser history:\n{hist}\nQuestion: {decision_question(rec)}\nOptions:\n{opts}\n"
            f"Reasoning: Let's think step by step.")


class Reasoner:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(COT_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(COT_MODEL, dtype=torch.bfloat16).to(self.device).eval()

    def reason(self, prompt: str) -> tuple[str, int, float]:
        t = time.time()
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        new = out[0, ids["input_ids"].shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=True)
        # keep this decision's reasoning only (a base model may start the next example)
        for stop in ("\n\nTask:", "\nTask:", "\n\n\n", "\nQuestion:", "\nUser history:"):
            text = text.split(stop)[0]
        return " ".join(text.split()), int(new.shape[0]), round(time.time() - t, 2)


def kev_choose(state: str, question: str, options: list[str]) -> tuple[str, dict]:
    body = json.dumps({"state": state, "questions": {"pick": {
        "type": "choice", "instructions": question, "criteria": {f"o{i}": o for i, o in enumerate(options)}}}}).encode()
    for wait in (2, 5, 15, None):
        try:
            req = urllib.request.Request(f"{KEV_URL}/v1/systemone", data=body, headers={"content-type": "application/json",
                         **({"authorization": f"Bearer {os.environ['KEV_API_KEY']}"} if os.environ.get("KEV_API_KEY") else {})})
            with urllib.request.urlopen(req, timeout=120) as r:
                ans = json.loads(r.read())["answers"]["pick"]
            probs = {o: float(ans["probabilities"].get(f"o{i}", 0.0)) for i, o in enumerate(options)}
            return max(probs, key=probs.get), probs
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "decisions.jsonl"
    recs = [json.loads(l) for l in open(INPUTS)]
    done = {json.loads(l)["key"] for l in open(path)} if path.exists() else set()
    todo = [r for r in recs if r["key"] not in done][:a.limit]
    with open(OUT / "config.json", "w") as f:
        json.dump({"cot_model": COT_MODEL, "cot_decoding": "greedy", "max_new_tokens": MAX_NEW_TOKENS,
                   "decider": f"Kev server {KEV_URL}", "inputs": str(INPUTS.relative_to(ROOT)),
                   "written": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    print(f"kev_cot: {len(todo)} decisions to run ({len(done)} done)", flush=True)
    reasoner = Reasoner()
    for rec in todo:
        base, question, cands = state_text(rec), decision_question(rec), rec["candidates"]
        try:
            noq, noq_p = kev_choose(base, question, cands)
            cot, n_tok, secs = reasoner.reason(cot_prompt(rec))
            cot_state = base + "\n\nStep-by-step reasoning about this decision:\n" + cot
            pick, pick_p = kev_choose(cot_state, question, cands)
        except Exception as e:                       # never saved on failure; rerun resumes it
            print(f"  ✗ {rec['key']}: {type(e).__name__}: {e}", flush=True)
            continue
        out = {"key": rec["key"], "task_id": rec["task_id"], "persona": rec["persona"], "split": rec["split"],
               "kind": rec["kind"], "phrase": rec["phrase"], "candidates": cands,
               "kev_noq": noq, "kev_noq_probs": noq_p, "kev_cot": pick, "kev_cot_probs": pick_p,
               "cot": cot, "cot_tokens": n_tok, "cot_seconds": secs}
        with open(path, "a") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"  {'=' if pick == noq else '≠'} {secs:5.1f}s {n_tok:3d}tok  {rec['key'][:60]}", flush=True)


if __name__ == "__main__":
    main()
