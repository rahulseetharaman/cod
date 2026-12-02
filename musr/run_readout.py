"""
Reasoning-to-readout on MuSR (insight from arXiv 2610.03935, "General Decision Models: Benchmarking and Insights
Beyond Jev"): a generative model optionally reasons, then the answer is READ OUT as p(label) at the token after
"The correct answer is (", restricted to the option labels (A), (B), ...; with reasoning, two sampled chains are
averaged (the paper's self-distillation teacher). No gold labels are used.

Arms (all on the same questions as Kev-4B direct; endpoints from kev_cot/gen_modal.py):
  teacher_nothink : Qwen3.5-4B (post-trained), thinking off, one forward pass      TEACHER_URL
  teacher_think2  : Qwen3.5-4B, 2 thinking chains (<= 1536 tokens), averaged       TEACHER_URL
  base_nothink    : Qwen3.5-4B-Base (Kev-4B's backbone, adapter off), raw prompt   GEN_URL

  python3 musr/run_readout.py --arm teacher_think2 [--per-subset 50] [--workers 8]
  python3 musr/run_readout.py --report
Output: results/musr/readout_<arm>.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_musr import OUT, SUBSETS, load  # noqa: E402
from run_musr_chain import held_out, mcnemar_p  # noqa: E402

ARMS = {"teacher_nothink": ("TEACHER_URL", dict(chat=True, think=False, n=1)),
        "teacher_think2": ("TEACHER_URL", dict(chat=True, think=True, n=2, max_new_tokens=1536)),
        "base_nothink": ("GEN_URL", dict(chat=False, think=False, n=1))}
LETTERS = "ABCDEFGH"


def user_text(r: dict, arm: str) -> str:
    opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(r["choices"]))
    if arm == "base_nothink":
        return f"{r['narrative']}\n\nQuestion: {r['question']}\n{opts}\n"
    tail = ("Think step by step, then answer with the letter of the correct option." if ARMS[arm][1]["think"]
            else "Answer with the letter of the correct option.")
    return f"{r['narrative']}\n\n{r['question']}\n{opts}\n\n{tail}"


def call(url: str, body: dict) -> dict:
    data = json.dumps(body).encode()
    for wait in (5, 15, 30, 60, None):
        try:
            req = urllib.request.Request(f"{url.rstrip('/')}/readout", data=data, headers={
                "content-type": "application/json", "authorization": f"Bearer {os.environ.get('KEV_API_KEY', '')}"})
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.loads(r.read())
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)


def run(arm: str, per_subset: int, workers: int):
    env, opts = ARMS[arm]
    url = os.environ[env]
    recs = load()
    hold = {r["id"] for r in held_out(recs)}
    todo_all = [r for s in SUBSETS for r in [x for x in recs if x["subset"] == s and x["id"] not in hold][:per_subset]]
    out_f = OUT / f"readout_{arm}.jsonl"
    done = {json.loads(l)["id"] for l in open(out_f)} if out_f.exists() else set()
    todo = [r for r in todo_all if r["id"] not in done]
    print(f"{arm}: {len(todo)} to run ({len(done)} done) at {url}", flush=True)
    lock = threading.Lock()

    def one(r):
        t = time.time()
        try:
            res = call(url, {"user": user_text(r, arm), "labels": list(LETTERS[:len(r["choices"])]), **opts})["chains"]
        except Exception as e:
            print(f"  ✗ {r['id']}: {type(e).__name__}: {e}", flush=True)
            return
        k = len(r["choices"])
        probs = [sum(c["probs"][i] for c in res) / len(res) for i in range(k)]
        pick = max(range(k), key=probs.__getitem__)
        out = {"id": r["id"], "subset": r["subset"], "answer_index": r["answer_index"], "pick": pick,
               "probs": [round(p, 4) for p in probs], "correct": pick == r["answer_index"],
               "chain_picks": [max(range(k), key=c["probs"].__getitem__) for c in res],
               "finished": [c["finished"] for c in res], "chain_tokens": [c["chain_tokens"] for c in res],
               "chains": [c["chain"] for c in res], "seconds": round(time.time() - t, 1)}
        with lock, open(out_f, "a") as f:
            f.write(json.dumps(out) + "\n")
        print(f"  {'✓' if out['correct'] else '·'} {out['seconds']:6.1f}s {r['id']}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))


def report():
    base = {json.loads(l)["id"]: json.loads(l) for l in open(OUT / "kev4b_direct.jsonl")}
    arms = {a: {json.loads(l)["id"]: json.loads(l) for l in open(OUT / f"readout_{a}.jsonl")}
            for a in ARMS if (OUT / f"readout_{a}.jsonl").exists()}
    for a, rows in arms.items():
        ids = sorted(rows)
        print(f"\n{a}: {len(ids)} questions vs Kev-4B direct on the same questions")
        variants = {a: lambda i: rows[i]["correct"]}
        # simple ensemble with Kev-4B: average the two probability vectors
        def ens(i, rows=rows):
            p = [(x + y) / 2 for x, y in zip(rows[i]["probs"], base[i]["probs"])]
            return max(range(len(p)), key=p.__getitem__) == rows[i]["answer_index"]
        variants[f"{a} + Kev-4B (avg probs)"] = ens
        for name, f in variants.items():
            for sub in (*SUBSETS, "all"):
                g = [i for i in ids if sub == "all" or rows[i]["subset"] == sub]
                if not g:
                    continue
                n, d, m = len(g), sum(base[i]["correct"] for i in g), sum(f(i) for i in g)
                fx = sum(f(i) and not base[i]["correct"] for i in g)
                br = sum(base[i]["correct"] and not f(i) for i in g)
                print(f"  {name:<34} {sub:<18} n={n:3d}  Kev {d / n:6.1%}  -> {m / n:6.1%}  "
                      f"fixed {fx:3d} broke {br:3d}  p = {mcnemar_p(fx, br):.4f}")
        if "chain_tokens" in next(iter(rows.values())) and any(r["chain_tokens"][0] for r in rows.values()):
            fin = sum(all(r["finished"]) for r in rows.values())
            agree = sum(len(set(r["chain_picks"])) == 1 for r in rows.values())
            toks = sum(sum(r["chain_tokens"]) / len(r["chain_tokens"]) for r in rows.values()) / len(rows)
            print(f"  chains finished thinking: {fin}/{len(rows)}; the two chains agree: {agree}/{len(rows)}; "
                  f"mean chain tokens {toks:.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--per-subset", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else run(a.arm, a.per_subset, a.workers)


if __name__ == "__main__":
    main()
