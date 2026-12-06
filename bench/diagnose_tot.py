"""
Why does Kev-4B's tree of thought gain not transfer to Kev-9B? A factorial re-run on the 100-question subsets.

For every question we take the KEPT path of each Kev tree run (writer = Kev-4B's or Kev-9B's backbone) and re-run only
the answering and deciding, so the step questions are held fixed:
  ask_<w>__ans_<a>__dec_<d>   steps written by writer w (4b | 9b), answered in order by a (kev4b | kev9b | jev, each
                              seeing the earlier answered steps), final choice by d (kev4b | kev9b)
Cells: a = d = kev4b / kev9b for both writers (2 x 2: question source x model), and a = jev, d = kev4b / kev9b (do
better step answers help?). Every call is logged.

  source ~/.config/kev/bench_env.sh && python3 bench/diagnose_tot.py run
  python3 bench/diagnose_tot.py report
Output: results/bench/diagnose/cells.jsonl
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "musr"))
import run_bench as B  # noqa: E402
from run_musr_chain import mcnemar_p, with_path  # noqa: E402

OUT = ROOT / "results" / "bench" / "diagnose" / "cells.jsonl"
DATASETS = ("musr", "cladder", "bbh", "crux")
WRITER_RUN = {"4b": "tot_w4b_kev4b", "9b": "tot_w9b_kev9b"}
CELLS = [(w, a, d) for w in ("4b", "9b") for a, d in (("kev4b", "kev4b"), ("kev9b", "kev9b"),
                                                       ("jev", "kev4b"), ("jev", "kev9b"))]


def endpoint(m: str):
    if m == "jev":
        return "https://api.typesafe.ai", "jev-1.14.0", os.environ["JEV_API_KEY"]
    return os.environ[{"kev4b": "KEV4B_URL", "kev9b": "KEV9B_URL"}[m]], "kev-latest", os.environ["KEV_API_KEY"]


def choose(model: str, state: str, question: str, options: list[str]) -> list[float]:
    url, name, key = endpoint(model)
    body = json.dumps({"state": state, "model": name, "questions": {"pick": {
        "type": "choice", "instructions": question, "criteria": {f"o{i}": o for i, o in enumerate(options)}}}}).encode()
    for wait in (2, 5, 15, 30, 60, None):
        try:
            req = urllib.request.Request(f"{url}/v1/systemone", data=body, headers={
                "content-type": "application/json", "authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=300) as r:
                p = json.loads(r.read())["answers"]["pick"]["probabilities"]
            return [float(p.get(f"o{i}", 0.0)) for i in range(len(options))]
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)


def load():
    items = []
    for ds in DATASETS:
        sample, hold = B.LOADERS[ds]()
        ids = B.subset_ids(sample, 100)
        recs = {r["id"]: r for r in sample}
        runs = B.load_runs(ds, ids)
        for i in sorted(ids):
            items.append({"ds": ds, "rec": recs[i], "paths": {w: runs[WRITER_RUN[w]][i]["path"] for w in WRITER_RUN}})
    return items


def run():
    items = load()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(json.loads(l)["id"], json.loads(l)["cell"]) for l in open(OUT)} if OUT.exists() else set()
    lock = threading.Lock()
    jobs = [(it, c) for it in items for c in CELLS if (it["rec"]["id"], "ask_%s__ans_%s__dec_%s" % c) not in done]
    print(f"{len(jobs)} cell runs to do ({len(done)} done)", flush=True)

    def one(job):
        it, (w, a, d) = job
        rec, cell = it["rec"], "ask_%s__ans_%s__dec_%s" % (w, a, d)
        path, steps_log = [], []
        try:
            for s in it["paths"][w]:
                probs = choose(a, with_path(rec["narrative"], path), s["q"], s["options"])
                k = max(range(len(probs)), key=probs.__getitem__)
                path.append({"q": s["q"], "options": s["options"], "answer": s["options"][k], "p": round(probs[k], 3)})
                steps_log.append({"q": s["q"], "options": s["options"], "probs": [round(x, 4) for x in probs],
                                  "answer": s["options"][k], "original_answer": s["answer"]})
            direct = choose(d, rec["narrative"], rec["question"], rec["choices"])
            final = choose(d, with_path(rec["narrative"], path), rec["question"], rec["choices"])
        except Exception as e:
            print(f"  ✗ {rec['id']} {cell}: {type(e).__name__}: {e}", flush=True)
            return
        pick = max(range(len(final)), key=final.__getitem__)
        dpick = max(range(len(direct)), key=direct.__getitem__)
        row = {"id": rec["id"], "ds": it["ds"], "subset": rec["subset"], "cell": cell, "writer": w, "answerer": a,
               "decider": d, "answer_index": rec["answer_index"], "steps": steps_log,
               "direct_probs": [round(x, 4) for x in direct], "direct_pick": dpick,
               "direct_correct": dpick == rec["answer_index"], "probs": [round(x, 4) for x in final], "pick": pick,
               "correct": pick == rec["answer_index"]}
        with lock, open(OUT, "a") as f:
            f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, jobs))


def report():
    rows = [json.loads(l) for l in open(OUT)]
    by = {}
    for r in rows:
        by.setdefault(r["cell"], {})[r["id"]] = r
    print(f"{'cell':34} {'n':>4} {'direct':>7} {'with steps':>10}  fixed/broke  p      per dataset Δ (musr cladder bbh crux)")
    for w, a, d in CELLS:
        c = by.get("ask_%s__ans_%s__dec_%s" % (w, a, d), {})
        if not c:
            continue
        R = list(c.values())
        n = len(R)
        fx = sum(r["correct"] and not r["direct_correct"] for r in R)
        br = sum(r["direct_correct"] and not r["correct"] for r in R)
        per = []
        for ds in DATASETS:
            g = [r for r in R if r["ds"] == ds]
            per.append(f"{(sum(r['correct'] for r in g) - sum(r['direct_correct'] for r in g)) / max(1, len(g)):+.0%}")
        print(f"{'ask_%s__ans_%s__dec_%s' % (w, a, d):34} {n:4d} {sum(r['direct_correct'] for r in R) / n:7.1%} "
              f"{sum(r['correct'] for r in R) / n:10.1%}  {fx:3d}/{br:<3d}  {mcnemar_p(fx, br):.3f}  {' '.join(per)}")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
