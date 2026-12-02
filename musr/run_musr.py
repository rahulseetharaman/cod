"""
MuSR (TAUR-Lab/MuSR: murder mysteries, object placements, team allocation; 756 questions) with a Kev decider.

Direct baseline: Kev reads the narrative as its state and chooses among the question's options (System One
`choice` question). No reasoning, no examples.

  KEV_URL=<kev endpoint> KEV_API_KEY=... python3 musr/run_musr.py --tag kev4b_direct [--limit N] [--workers 8]
  python3 musr/run_musr.py --tag kev4b_direct --report
Data: data/musr_raw/*.csv (hf download TAUR-Lab/MuSR --type dataset). Output: results/musr/<tag>.jsonl
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "musr_raw"
OUT = ROOT / "results" / "musr"
SUBSETS = ("murder_mystery", "object_placements", "team_allocation")
KEV_URL = os.environ.get("KEV_URL", "http://localhost:8009")

csv.field_size_limit(10 ** 8)


def load() -> list[dict]:
    recs = []
    for sub in SUBSETS:
        for i, r in enumerate(csv.DictReader(open(DATA / f"{sub}.csv"))):
            recs.append({"id": f"{sub}/{i}", "subset": sub, "narrative": r["narrative"], "question": r["question"],
                         "choices": ast.literal_eval(r["choices"]), "answer_index": int(r["answer_index"])})
    return recs


def kev_choose(state: str, question: str, options: list[str]) -> tuple[int, list[float]]:
    body = json.dumps({"state": state, "model": os.environ.get("DECIDER_MODEL", "kev-latest"), "questions": {"pick": {
        "type": "choice", "instructions": question,
        "criteria": {f"o{i}": o for i, o in enumerate(options)}}}}).encode()
    headers = {"content-type": "application/json"}
    key = os.environ.get("DECIDER_API_KEY") or os.environ.get("KEV_API_KEY")   # DECIDER_*: e.g. cloud Jev
    if key:
        headers["authorization"] = f"Bearer {key}"
    for wait in (2, 5, 15, 30, 60, None):
        try:
            req = urllib.request.Request(f"{KEV_URL}/v1/systemone", data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=300) as r:
                probs = json.loads(r.read())["answers"]["pick"]["probabilities"]
            p = [float(probs.get(f"o{i}", 0.0)) for i in range(len(options))]
            return max(range(len(p)), key=p.__getitem__), p
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def report(tag: str):
    rows = [json.loads(l) for l in open(OUT / f"{tag}.jsonl")]
    print(f"{tag}: {len(rows)} questions")
    print(f"{'subset':<18} {'n':>4} {'acc':>7} {'95% CI':>16} {'chance':>7} {'mean conf':>9}")
    for sub in (*SUBSETS, "all"):
        g = [r for r in rows if sub == "all" or r["subset"] == sub]
        if not g:
            continue
        k = sum(r["correct"] for r in g)
        lo, hi = wilson(k, len(g))
        chance = sum(1 / len(r["choices"]) for r in g) / len(g)
        conf = sum(max(r["probs"]) for r in g) / len(g)
        print(f"{sub:<18} {len(g):>4} {k / len(g):>7.1%} [{lo:6.1%}, {hi:6.1%}] {chance:>7.1%} {conf:>9.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, help="first N per subset")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(a.tag)
    OUT.mkdir(parents=True, exist_ok=True)
    out_f = OUT / f"{a.tag}.jsonl"
    recs = load()
    if a.limit:
        recs = [r for s in SUBSETS for r in [x for x in recs if x["subset"] == s][:a.limit]]
    done = {json.loads(l)["id"] for l in open(out_f)} if out_f.exists() else set()
    todo = [r for r in recs if r["id"] not in done]
    print(f"{len(todo)} to run ({len(done)} done), Kev at {KEV_URL}", flush=True)
    lock = threading.Lock()

    def one(r):
        t = time.time()
        try:
            pick, probs = kev_choose(r["narrative"], r["question"], r["choices"])
        except Exception as e:   # never saved; rerun resumes it
            print(f"  ✗ {r['id']}: {type(e).__name__}: {e}", flush=True)
            return
        out = {"id": r["id"], "subset": r["subset"], "choices": r["choices"], "answer_index": r["answer_index"],
               "pick": pick, "probs": [round(p, 4) for p in probs], "correct": pick == r["answer_index"],
               "seconds": round(time.time() - t, 2)}
        with lock, open(out_f, "a") as f:
            f.write(json.dumps(out) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    report(a.tag)


if __name__ == "__main__":
    main()
