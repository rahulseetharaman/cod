"""
Qwen 9B writes example CHAINS OF DECISIONS (for few-shot prompting of Kev's 0.6B backbone).

For a fixed, stratified sample of decisions (up to 6 per slot type, 15 websites; chosen by hash, never by
outcome), Qwen 9B writes 2-3 dependent decision steps, each a multiple-choice question about the user's
history with its own answer, where each later step builds on the earlier answers. No gold labels are used.

  ~/Documents/gaming-jev/kev/.venv/bin/python kev_cot/make_chain_examples.py
Output: results/kev_chain/examples_9b.jsonl
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from collections import defaultdict
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "results" / "sequential_cod_p2w" / "frozen_inputs.jsonl"
OUT = ROOT / "results" / "kev_chain" / "examples_9b_v2.jsonl"   # v1 kept for reference
OLLAMA = "http://localhost:11434/v1/chat/completions"
MODEL = "qwen3.5:9b"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_chain import restates_decision  # noqa: E402  (the same filter the runner applies)

PER_TYPE, SITES = 8, 15
MAX_ATTEMPTS = 3
SITE_Q = "Which website should this task be completed on, based on the user's history?"

PROMPT = """You decide a user's preference step by step, as a CHAIN OF DECISIONS made from the user's history.

{history}
Task: {intent}
Decision: {question}
Candidates: {cands}

Write 2 or 3 decision steps that lead toward this decision. Each step is a multiple-choice question about
what the user's history shows, followed by its answer. Each later step must BUILD ON the earlier answers
(for example: first decide which context applies, then decide the value for that context; or first decide
which kind of value the phrase asks for, then which value of that kind the user uses).
Rules:
- Options: 2 to 4 short phrases taken from the history, plus "unclear".
- Do NOT ask the final decision itself. Do NOT use the candidates as the options of any step, and for a
  website decision do NOT list website names as options. Steps are about the situation (context, kind of
  value, what the user bought vs browsed), not about which candidate wins.
- Answer each step from the history only.
Use exactly this format, then stop:
Step 1: <question> Options: <a> | <b> | unclear
Answer 1: <one of the options>
Step 2: <question> Options: <a> | <b> | unclear
Answer 2: <one of the options>
Done."""


def question_of(rec: dict) -> str:
    return SITE_Q if rec["kind"] == "site" else f"Which value is the user's usual \"{rec['phrase']}\" for this task?"


def sample(recs: list[dict]) -> list[dict]:
    by_type = defaultdict(list)
    for r in recs:
        by_type[r["slot_type"]].append(r)
    h = lambda r: hashlib.sha1(r["key"].encode()).hexdigest()
    chosen = []
    for t, rs in sorted(by_type.items()):
        chosen += sorted(rs, key=h)[:SITES if t == "site" else PER_TYPE]
    return chosen


def parse_chain(text: str) -> list[dict]:
    steps = []
    for m in re.finditer(r"Step\s*(\d+):\s*(.+?)\s*Options:\s*(.+?)\s*\n\s*Answer\s*\1:\s*(.+)", text):
        opts = [o.strip() for o in m.group(3).split("|") if o.strip()]
        ans = m.group(4).strip()
        if len(opts) >= 2 and ans:
            steps.append({"q": m.group(2).strip(), "options": opts, "answer": ans})
    return steps[:3]


def ask(prompt: str) -> str:
    body = json.dumps({"model": MODEL, "temperature": 0, "reasoning_effort": "none",
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def main():
    recs = [json.loads(l) for l in open(INPUTS)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["key"] for l in open(OUT)} if OUT.exists() else set()
    todo = [r for r in sample(recs) if r["key"] not in done]
    print(f"9B chain examples: {len(todo)} to write ({len(done)} done)", flush=True)
    for r in todo:
        hist = "User history:\n" + "\n".join(f"  {e}" for e in r["evidence"])
        prompt = PROMPT.format(history=hist, intent=r["intent"], question=question_of(r),
                               cands=" | ".join(r["candidates"]))
        t = time.time()
        steps, feedback = [], ""
        for attempt in range(MAX_ATTEMPTS):
            try:
                parsed = parse_chain(ask(prompt + feedback))
            except Exception as e:
                print(f"  error {r['key']}: {e}", flush=True)
                parsed = []
            bad = [st for st in parsed if restates_decision(st["options"], r)]
            steps = [st for st in parsed if not restates_decision(st["options"], r)]
            if len(steps) >= 2 and not bad:
                break
            feedback = ("\n\nYour previous chain was rejected: "
                        + ("these steps used the candidates or website names as options: "
                           + "; ".join(st["q"] for st in bad) + ". " if bad else "")
                        + "Write 2-3 steps whose options are about the situation, never the candidates.")
        if len(steps) < 2:
            print(f"  skip  {r['key']} (no valid chain after {MAX_ATTEMPTS} attempts)", flush=True)
            continue
        with open(OUT, "a") as f:
            f.write(json.dumps({"key": r["key"], "persona": r["persona"], "kind": r["kind"],
                                "slot_type": r["slot_type"], "steps": steps}, ensure_ascii=False) + "\n")
        print(f"  {len(steps)} steps {time.time() - t:5.1f}s  {r['key']}", flush=True)


if __name__ == "__main__":
    main()
