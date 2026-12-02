"""
Kev with question decomposition: the autoregressive model underneath Kev-0.6B (Qwen3-0.6B-Base, adapter off)
breaks the decision into 2-4 multiple-choice sub-questions; Kev's head answers them from the history and then
chooses among the ORIGINAL candidates with those answers in view. The small model only asks; Kev answers and
decides.

Arms (paired, same frozen Persona2Web inputs as kev_cot and the sequential CoD runs):
  kev_noq    : Kev head decides directly
  kev_decomp : base-LM sub-questions -> Kev answers them -> Kev decides

  ~/Documents/gaming-jev/kev/.venv/bin/python kev_cot/run_decomp.py [--limit N]
  browser_env/bin/python3 kev_cot/analyze.py --dir kev_decomp --arm kev_decomp
No gold labels are read here.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from run_cot import INPUTS, KEV_URL, ROOT, Reasoner, decision_question, kev_choose, state_text  # noqa: F401

import urllib.request

OUT = ROOT / "results" / "kev_decomp"
MAX_NEW_TOKENS = 160
MAX_SUBQ = 4

# Worked examples from unrelated domains (no Persona2Web content), showing the format and good sub-questions.
EXAMPLES = """User history:
  [booking] reserved a table for four at Nopa for a family dinner (site: resy)
  [booking] reserved a table for four at Nopa for a birthday dinner (site: resy)
  [booking] reserved a table for two at Che Fico for a date night (site: resy)
Task: Book a table at my usual restaurant for my usual party size
Decision: Which value is the user's usual "my usual party size" for this task?
Candidates: a table for two | a table for four
Sub-questions:
1. In the user's history, which kind of occasion are most bookings for? Options: family dinners | date nights | work dinners | unclear
2. In the user's history, how many people are family dinners booked for? Options: two | four | unclear
3. In the user's history, are there more bookings for four than for two? Options: yes | no | unclear
End.

User history:
  [purchase] bought a 72-count box of medium roast coffee pods (site: amazon)
  [purchase] bought a 72-count box of medium roast coffee pods with Subscribe & Save (site: amazon)
  [web_visit] compared coffee pod prices without buying (site: target)
Task: Reorder my usual coffee pods within my budget
Decision: Which website should this task be completed on, based on the user's history?
Candidates: amazon.com | target.com
Sub-questions:
1. In the user's history, where did the user actually buy coffee pods? Options: amazon | target | both | unclear
2. In the user's history, did the user only compare prices on target without buying? Options: yes | no | unclear
End.

User history:
  [purchase] bought trail running shoes in size 10.5 wide (site: rei)
  [web_search] searched for road running shoes in 10.5 wide (site: rei)
  [purchase] bought dress shoes in size 10 (site: nordstrom)
Task: Find running shoes in my usual size
Decision: Which value is the user's usual "my usual size" for this task?
Candidates: 10 | 10.5 wide
Sub-questions:
1. In the user's history, which kind of shoes is size 10.5 wide used for? Options: running shoes | dress shoes | unclear
2. In the user's history, does the user's running shoe size include a width? Options: yes | no | unclear
End."""


def decomp_prompt(rec: dict, question: str) -> str:
    hist = "\n".join(f"  {e}" for e in rec["evidence"])
    cands = " | ".join(rec["candidates"])
    return (f"Below, each decision about a user is broken into 2 to 4 smaller sub-questions about what the user's "
            f"history shows. Every sub-question starts with \"In the user's history,\" and its options are words taken "
            f"from the history, plus \"unclear\".\n\n{EXAMPLES}\n\n"
            f"User history:\n{hist}\nTask: {rec['intent']}\nDecision: {question}\nCandidates: {cands}\n"
            f"Sub-questions:\n1. In the user's history,")


def parse_subquestions(text: str, question: str, candidates: list[str], prefix: str = "1. In the user's history,") -> list[dict]:
    text = prefix + text.split("End.")[0]
    cand_norm = {c.strip().lower() for c in candidates}
    out, seen = [], set()
    for line in text.splitlines():
        m = re.match(r"\s*\d+\.\s*(.+?)\s*Options:\s*(.+)$", line)
        if not m:
            continue
        q = m.group(1).strip()
        opts = list(dict.fromkeys(o.strip() for o in m.group(2).split("|") if o.strip()))[:5]
        if len(opts) < 2 or q.lower() in seen or q.lower() == question.lower():
            continue
        if sum(o.lower() in cand_norm for o in opts) >= 2:     # options are the candidates: the decision again
            continue
        seen.add(q.lower())
        out.append({"q": q, "options": opts})
    return out[:MAX_SUBQ]


class Decomposer(Reasoner):
    def decompose(self, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> tuple[str, int, float]:
        t = time.time()
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                      # no repetition_penalty: in HF it also penalises prompt tokens, which stopped the
                                      # model reusing the candidate/history terms it should ask about
                                      pad_token_id=self.tok.eos_token_id,
                                      stop_strings=["End.", "\n\nTask:", "\nTask:", "\nUser history"], tokenizer=self.tok)
        new = out[0, ids["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True), int(new.shape[0]), round(time.time() - t, 2)


INSTRUCT_MODEL = "Qwen/Qwen3-0.6B"     # post-trained (instruction-tuned) Qwen3, same size/architecture as Kev's backbone

INSTRUCTIONS = """Break the decision below into 2 to 4 smaller multiple-choice sub-questions that can be answered
from the user's history. Another model will answer your sub-questions from the history and then make the
final decision, so ask about what would tell the candidates apart, for example:
- which context, item, or occasion the history entries apply to,
- whether the user's value includes an extra part (a second measurement, a review count, a qualifier),
- which value the user actually bought or booked versus only looked at, and how often each appears.
Rules:
- Start every sub-question with "In the user's history,". Refer to the user in the third person.
- Give 2 to 4 short options taken from the history, plus "unclear".
- Do not ask which candidate is correct, and do not use the candidates themselves as the options.
- Do not answer the sub-questions.
Write one sub-question per line as "N. <question> Options: <a> | <b> | unclear", then a line "End."."""


def instruct_messages(rec: dict, question: str) -> list[dict]:
    hist = "\n".join(f"  {e}" for e in rec["evidence"])
    cands = " | ".join(rec["candidates"])
    return [{"role": "system", "content": "You write precise sub-questions that help decide a user's preference from their history."},
            {"role": "user", "content": f"{INSTRUCTIONS}\n\nExamples (other users):\n\n{EXAMPLES}\n\n"
                                        f"Now this user.\nUser history:\n{hist}\nTask: {rec['intent']}\n"
                                        f"Decision: {question}\nCandidates: {cands}\nSub-questions:"}]


class InstructDecomposer:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(INSTRUCT_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(INSTRUCT_MODEL, dtype=torch.bfloat16).to(self.device).eval()

    def decompose(self, messages: list[dict]) -> tuple[str, int, float]:
        t = time.time()
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=MAX_NEW_TOKENS + 60, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id, stop_strings=["End."], tokenizer=self.tok)
        new = out[0, ids["input_ids"].shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=True)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        return text, int(new.shape[0]), round(time.time() - t, 2)


# ── Few-shot examples taken from Qwen 9B decompositions (other personas only) ─────────────────────────────

N_SHOTS, SHOT_HISTORY = 3, 5
SHOTS_MAX_NEW_TOKENS = 320   # 9B-style questions/options are long


def load_9b_shots() -> dict[str, list[dict]]:
    """Qwen-9B multiple-choice decompositions cached by the earlier runs, keyed like the frozen inputs."""
    cache = json.load(open(ROOT / "p2w_qbank_cache.json"))
    out = {}
    for rec in map(json.loads, open(INPUTS)):
        qs = cache.get(rec["task_id"], {}).get("gen_q", {}).get("qwen3.5:9b|typed-v1", {}).get(f"{rec['phrase']}|choice")
        if qs and len(qs) >= 2:
            out[rec["key"]] = qs
    return out


def pick_shots(rec: dict, recs: dict, shots: dict, k: int = N_SHOTS) -> list[str]:
    """k examples from OTHER personas, same decision kind, preferring the same slot type; fixed order per target
    (hash of keys), never selected by outcome."""
    import hashlib
    pool = [key for key in shots if recs[key]["persona"] != rec["persona"] and recs[key]["kind"] == rec["kind"]]
    same = [key for key in pool if recs[key]["slot_type"] == rec["slot_type"]]
    order = lambda key: hashlib.sha1(f"{rec['key']}::{key}".encode()).hexdigest()
    chosen = sorted(same, key=order)[:k]
    if len(chosen) < k:
        chosen += sorted([x for x in pool if x not in chosen], key=order)[:k - len(chosen)]
    return chosen


def shot_text(ex: dict, qs: list[dict]) -> str:
    hist = "\n".join(f"  {e}" for e in ex["evidence"][:SHOT_HISTORY])
    lines = "\n".join(f"{i + 1}. {q['q']} Options: {' | '.join(q['options'])}" for i, q in enumerate(qs))
    return (f"User history (excerpt):\n{hist}\nTask: {ex['intent']}\nDecision: {decision_question(ex)}\n"
            f"Candidates: {' | '.join(ex['candidates'])}\nSub-questions:\n{lines}\nEnd.")


def fewshot_prompt(rec: dict, question: str, examples: list[str]) -> str:
    hist = "\n".join(f"  {e}" for e in rec["evidence"])
    return (f"Below, each decision about a user is broken into smaller multiple-choice sub-questions that can be "
            f"answered from the user's history and that help tell the candidates apart.\n\n"
            + "\n\n".join(examples) +
            f"\n\nUser history:\n{hist}\nTask: {rec['intent']}\nDecision: {question}\n"
            f"Candidates: {' | '.join(rec['candidates'])}\nSub-questions:\n1.")


def kev_answer(state: str, subqs: list[dict]) -> list[dict]:
    """Kev answers every sub-question in one call (independently; questions cannot read each other)."""
    if not subqs:
        return []
    body = json.dumps({"state": state, "questions": {
        f"q{j}": {"type": "choice", "instructions": s["q"], "criteria": {f"o{k}": o for k, o in enumerate(s["options"])}}
        for j, s in enumerate(subqs)}}).encode()
    for wait in (2, 5, 15, None):
        try:
            req = urllib.request.Request(f"{KEV_URL}/v1/systemone", data=body, headers={"content-type": "application/json",
                         **({"authorization": f"Bearer {os.environ['KEV_API_KEY']}"} if os.environ.get("KEV_API_KEY") else {})})
            with urllib.request.urlopen(req, timeout=120) as r:
                answers = json.loads(r.read())["answers"]
            out = []
            for j, s in enumerate(subqs):
                probs = answers[f"q{j}"]["probabilities"]
                dist = {o: float(probs.get(f"o{k}", 0.0)) for k, o in enumerate(s["options"])}
                best = max(dist, key=dist.get)
                out.append({**s, "answer": best, "p": round(dist[best], 3)})
            return out
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--generator", choices=["base", "instruct", "base_9bshots"], default="base")
    a = ap.parse_args()
    out_dir = {"base": OUT, "instruct": ROOT / "results" / "kev_decomp_instruct",
               "base_9bshots": ROOT / "results" / "kev_decomp_9bshots"}[a.generator]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "decisions.jsonl"
    recs = [json.loads(l) for l in open(INPUTS)]
    done = {json.loads(l)["key"] for l in open(path)} if path.exists() else set()
    todo = [r for r in recs if r["key"] not in done][:a.limit]
    with open(out_dir / "config.json", "w") as f:
        json.dump({"decomposer": {"base": "Qwen/Qwen3-0.6B-Base (Kev-0.6B backbone, adapter off)",
                                  "instruct": f"{INSTRUCT_MODEL} (instruction-tuned, thinking off)",
                                  "base_9bshots": "Qwen/Qwen3-0.6B-Base with Qwen-9B decompositions as few-shot examples "
                                                  f"({N_SHOTS} shots, other personas, same slot type preferred, "
                                                  f"{SHOT_HISTORY} history lines each)"}[a.generator], "decoding": "greedy",
                   "repetition_penalty": None, "max_new_tokens": (SHOTS_MAX_NEW_TOKENS if a.generator == "base_9bshots" else MAX_NEW_TOKENS), "max_subquestions": MAX_SUBQ,
                   "answerer_and_decider": f"Kev server {KEV_URL}", "written": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    print(f"kev_decomp[{a.generator}]: {len(todo)} decisions to run ({len(done)} done)", flush=True)
    model = InstructDecomposer() if a.generator == "instruct" else Decomposer()
    if a.generator == "base_9bshots":
        shots, recs_by_key = load_9b_shots(), {r["key"]: r for r in recs}
    for rec in todo:
        base, question, cands = state_text(rec), decision_question(rec), rec["candidates"]
        try:
            noq, noq_p = kev_choose(base, question, cands)
            shot_keys = []
            if a.generator == "base":
                raw, n_tok, secs = model.decompose(decomp_prompt(rec, question))
                prefix = "1. In the user's history,"
            elif a.generator == "base_9bshots":
                shot_keys = pick_shots(rec, recs_by_key, shots)
                examples = [shot_text(recs_by_key[k], shots[k]) for k in shot_keys]
                raw, n_tok, secs = model.decompose(fewshot_prompt(rec, question, examples), SHOTS_MAX_NEW_TOKENS)
                prefix = "1."
            else:
                raw, n_tok, secs = model.decompose(instruct_messages(rec, question))
                prefix = ""
            subqs = parse_subquestions(raw, question, cands, prefix)
            if "End." not in raw and subqs and raw.rstrip().splitlines():
                last_line = raw.rstrip().splitlines()[-1]
                if subqs[-1]["q"] in last_line:          # the last question ran into the token limit: incomplete
                    subqs = subqs[:-1]
            qa = kev_answer(base, subqs)
            state = base
            if qa:
                state += "\n\nSub-questions answered from the user's history:\n" + "\n".join(
                    f"  Q: {x['q']} (options: {' | '.join(x['options'])})\n  A: {x['answer']} ({x['p']:.2f})" for x in qa)
            pick, pick_p = kev_choose(state, question, cands)
        except Exception as e:                       # never saved on failure; rerun resumes it
            print(f"  ✗ {rec['key']}: {type(e).__name__}: {e}", flush=True)
            continue
        out = {"key": rec["key"], "task_id": rec["task_id"], "persona": rec["persona"], "split": rec["split"],
               "kind": rec["kind"], "phrase": rec["phrase"], "candidates": cands,
               "kev_noq": noq, "kev_noq_probs": noq_p, "kev_decomp": pick, "kev_decomp_probs": pick_p,
               "decomposition_raw": prefix + raw, "shot_keys": shot_keys, "subquestions": qa, "n_subquestions": len(qa),
               "gen_tokens": n_tok, "gen_seconds": secs}
        with open(path, "a") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"  {'=' if pick == noq else '≠'} {secs:5.1f}s {len(qa)} subq  {rec['key'][:60]}", flush=True)


if __name__ == "__main__":
    main()
