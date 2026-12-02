"""
CLadder (causal-nlp/CLadder, full_v1.5_default.csv): yes/no causal-inference questions over a described causal
graph with given probabilities, at three rungs (1 association, 2 intervention, 3 counterfactual).

500 questions sampled at random (seed 0). Three arms, the same as on MuSR:
  direct : Kev-4B reads the story and chooses yes / no (one pass)
  think2 : Qwen3.5-4B reasons (thinking, <= 1,536 tokens), answer read out as p((A) yes / (B) no) after
           "The correct answer is (", 2 chains averaged (arXiv 2610.03935)
  tot    : Kev-4B tree of thought (confidence selection, as musr/run_musr_chain.py): Kev-4B's backbone proposes 3
           steps per depth with 3 example chains written by Qwen 9B for held-out questions (3 per rung, outside
           the sample); Kev answers and decides

  python3 cladder/run_cladder.py examples
  KEV_URL=... GEN_URL=... TEACHER_URL=... KEV_API_KEY=... python3 cladder/run_cladder.py run --arm direct|think2|tot
  python3 cladder/run_cladder.py report
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "musr"))
import run_musr_chain as C  # noqa: E402
import run_readout as RO  # noqa: E402
from run_musr import kev_choose  # noqa: E402

DATA = ROOT / "data" / "cladder_raw" / "data" / "full_v1.5_default.csv"
OUT = ROOT / "results" / "cladder"
EXAMPLES = OUT / "examples_9b.jsonl"
N_SAMPLE, SEED = 500, 0
RUNGS = ("rung1", "rung2", "rung3")
csv.field_size_limit(10 ** 8)


def split_prompt(p: str) -> tuple[str, str]:
    """Story = everything before the final question sentence."""
    i = p.rstrip().rfind(". ")
    return p[:i + 1].strip(), p[i + 2:].strip()


def load_all() -> list[dict]:
    recs = []
    for r in csv.DictReader(open(DATA)):
        story, q = split_prompt(r["prompt"])
        recs.append({"id": f"cladder/{r['id']}", "subset": f"rung{r['rung']}", "query_type": r["query_type"],
                     "narrative": story, "question": q, "choices": ["yes", "no"],
                     "answer_index": 0 if r["label"] == "yes" else 1})
    return recs


def sample_and_holdout() -> tuple[list[dict], list[dict]]:
    recs = load_all()
    sample = random.Random(SEED).sample(recs, N_SAMPLE)
    ids = {r["id"] for r in sample}
    rest = [r for r in recs if r["id"] not in ids]
    hold = [r for g in RUNGS for r in random.Random(SEED + 1).sample([x for x in rest if x["subset"] == g], 3)]
    return sample, hold


EX_PROMPT = """Read the scenario, then break the final yes/no question into a CHAIN OF SMALLER DECISIONS.

Scenario:
{story}

Final question: {question}
Options: yes | no

Write 2 or 3 steps. Each step is a multiple-choice question about something the answer depends on, followed by
its answer worked out from the scenario. Later steps must BUILD ON earlier answers (for example: which variable is
the treatment and which is the outcome; then which quantity the question asks about (correlation, total effect,
direct or indirect effect, effect on the treated, a counterfactual); then whether that quantity, computed from
the given probabilities, is positive, negative or zero).
Rules:
- 2 to 4 short options per step, plus "unclear".
- Do NOT ask the final question itself.
Use exactly this format, then stop:
Step 1: <question> Options: <a> | <b> | unclear
Answer 1: <one of the options>
Step 2: <question> Options: <a> | <b> | unclear
Answer 2: <one of the options>
Done."""


def make_examples():
    _, hold = sample_and_holdout()
    OUT.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(EXAMPLES)} if EXAMPLES.exists() else set()
    for r in hold:
        if r["id"] in done:
            continue
        prompt = EX_PROMPT.format(story=r["narrative"], question=r["question"])
        steps, fb = [], ""
        for _ in range(3):
            parsed = C.parse_chain(C.ask_9b(prompt + fb))
            steps = [s for s in parsed if not C.restates_question(s["q"], r)]
            if len(steps) >= 2 and len(steps) == len(parsed):
                break
            fb = "\n\nYour previous chain asked the final question itself or was malformed. Write 2-3 smaller decisions."
        print(f"  {r['id']} ({r['subset']}, {r['query_type']}): {len(steps)} steps", flush=True)
        for s in steps:
            print(f"     {s['q']}  [{' | '.join(s['options'])}] -> {s['answer']}", flush=True)
        if len(steps) >= 2:
            with open(EXAMPLES, "a") as f:
                f.write(json.dumps({"id": r["id"], "subset": r["subset"], "steps": steps}) + "\n")


def run(arm: str, workers: int):
    sample, hold = sample_and_holdout()
    by_id = {r["id"]: r for r in sample + hold}
    out_f = OUT / f"{arm}.jsonl"
    done = {json.loads(l)["id"] for l in open(out_f)} if out_f.exists() else set()
    todo = [r for r in sample if r["id"] not in done]
    ex_blocks, example_qs = [], set()
    if arm in ("tot", "tot_jev"):
        exs = [json.loads(l) for l in open(EXAMPLES)]
        example_qs = {C._norm(s["q"]) for e in exs for s in e["steps"]}
    print(f"{arm}: {len(todo)} to run ({len(done)} done)", flush=True)
    lock = threading.Lock()

    def one(r):
        t = time.time()
        try:
            out = {"id": r["id"], "subset": r["subset"], "query_type": r["query_type"], "answer_index": r["answer_index"]}
            if arm == "direct":
                pick, probs = kev_choose(r["narrative"], r["question"], r["choices"])
                out.update(pick=pick, probs=[round(p, 4) for p in probs])
            elif arm == "think2":
                res = RO.call(os.environ["TEACHER_URL"], {"user": RO.user_text(r, "teacher_think2"), "labels": ["A", "B"],
                                                         **RO.ARMS["teacher_think2"][1]})["chains"]
                probs = [sum(c["probs"][i] for c in res) / len(res) for i in range(2)]
                out.update(pick=max(range(2), key=probs.__getitem__), probs=[round(p, 4) for p in probs],
                           chain_picks=[max(range(2), key=c["probs"].__getitem__) for c in res],
                           finished=[c["finished"] for c in res], chain_tokens=[c["chain_tokens"] for c in res],
                           chains=[c["chain"] for c in res])
            else:
                # 3 examples: one per rung, preferring the same rung first (fixed order, label-free)
                exs = [json.loads(l) for l in open(EXAMPLES)]
                chosen = [e for e in exs if e["subset"] == r["subset"]][:1] + \
                         [e for e in exs if e["subset"] != r["subset"]][:2]
                blocks = [C.example_block(e, by_id) for e in chosen]
                d, dp = kev_choose(r["narrative"], r["question"], r["choices"])
                path, extra = C.run_tot(r, blocks, example_qs)
                pick, probs = kev_choose(C.with_path(r["narrative"], path), r["question"], r["choices"])
                out.update(direct=d, direct_probs=[round(p, 4) for p in dp], pick=pick,
                           probs=[round(p, 4) for p in probs], path=path, **extra)
            out["correct"] = out["pick"] == r["answer_index"]
            out["seconds"] = round(time.time() - t, 1)
        except Exception as e:   # never saved; rerun resumes it
            print(f"  ✗ {r['id']}: {type(e).__name__}: {e}", flush=True)
            return
        with lock, open(out_f, "a") as f:
            f.write(json.dumps(out) + "\n")
        print(f"  {'✓' if out['correct'] else '·'} {out['seconds']:6.1f}s {r['id']}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))


def report():
    L = lambda a: {json.loads(l)["id"]: json.loads(l) for l in open(OUT / f"{a}.jsonl")} if (OUT / f"{a}.jsonl").exists() else {}
    tj = L("tot_jev")
    jev_direct = {i: {**r, "pick": r["direct"], "correct": r["direct"] == r["answer_index"]} for i, r in tj.items()}
    arms = {"Kev-4B direct": L("direct"), "Kev-4B + tree of thought": L("tot"), "Qwen3.5-4B thinking → readout": L("think2"),
            "Jev direct": jev_direct, "Jev + tree of thought (Kev-4B backbone)": tj}
    base = arms["Kev-4B direct"]
    print(f"{'arm':32} {'rung1':>7} {'rung2':>7} {'rung3':>7} {'all':>7}  n   vs Kev direct: fixed / broke, p")
    for name, rows in arms.items():
        if not rows:
            continue
        ids = sorted(rows)
        cells = []
        for g in (*RUNGS, "all"):
            s = [i for i in ids if g == "all" or rows[i]["subset"] == g]
            cells.append(f"{sum(rows[i]['correct'] for i in s) / len(s):7.1%}")
        common = [i for i in ids if i in base]
        fx = sum(rows[i]["correct"] and not base[i]["correct"] for i in common)
        br = sum(base[i]["correct"] and not rows[i]["correct"] for i in common)
        yes = sum(rows[i]["pick"] == 0 for i in ids) / len(ids)
        print(f"{name:32} {' '.join(cells)}  {len(ids)}  {fx} / {br}, p = {C.mcnemar_p(fx, br):.4f}  (says yes {yes:.0%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["examples", "run", "report"])
    ap.add_argument("--arm", choices=["direct", "think2", "tot", "tot_jev"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"examples": make_examples, "report": report}.get(a.cmd, lambda: run(a.arm, a.workers))()


if __name__ == "__main__":
    main()
