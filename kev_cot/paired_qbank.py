"""
Paired score of two arms inside p2w_qbank_*.json result files (default jc_noq vs jc_choiceq), with the
per-slot labels (slot_gt2 / slot_labels2) and the same scorable rule as kev_cot/analyze.py.

  browser_env/bin/python3 kev_cot/paired_qbank.py FILE [FILE ...] [--a jc_noq] [--b jc_choiceq]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kev_cot"))
import p2w_qbank_eval as E  # noqa: E402
from analyze import bootstrap, correct  # noqa: E402
from seq_cod.analyze import mcnemar_p  # noqa: E402


def decisions(results: list[dict]) -> list[dict]:
    out = []
    for r in results:
        persona = "_".join(r["task_id"].split("_")[:2])
        site = r["site"]
        if len(site["candidates"]) > 1:
            out.append({**site, "kind": "site", "task_id": r["task_id"], "persona": persona})
        for s in r["slots"]:
            if len(s["candidates"]) > 1:
                out.append({**s, "kind": "slot", "task_id": r["task_id"], "persona": persona})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--a", default="jc_noq")
    ap.add_argument("--b", default="jc_choiceq")
    args = ap.parse_args()
    cache = E.load_cache()
    gold_site = {p["task_id"]: p["gt"]["website"] for p in E.load_pairs()}
    for f in args.files:
        res = json.load(open(f))
        dec = decisions(res)
        print(f"== {f}: {len(res)} tasks, {len(dec)} decisions")
        for kind in ("slot", "site"):
            rows = []
            for d in dec:
                if d["kind"] != kind or args.a not in d or args.b not in d:
                    continue
                scorable, a = correct(d, args.a, cache, gold_site)
                _, b = correct(d, args.b, cache, gold_site)
                if scorable:
                    rows.append((d["persona"], a, b))
            n = len(rows)
            if not n:
                continue
            fixed = sum(b and not a for _, a, b in rows)
            broke = sum(a and not b for _, a, b in rows)
            acc_a, acc_b = sum(r[1] for r in rows) / n, sum(r[2] for r in rows) / n
            lo, hi = bootstrap([(p, int(b) - int(a)) for p, a, b in rows])
            print(f"  {'Slots   ' if kind == 'slot' else 'Websites'} n={n}: {args.a} {acc_a:.1%} -> {args.b} {acc_b:.1%} "
                  f"| fixed {fixed}, broke {broke}, McNemar p = {mcnemar_p(fixed, broke):.3f} "
                  f"| Δ {acc_b - acc_a:+.1%} [{lo:+.1%}, {hi:+.1%}]")


if __name__ == "__main__":
    main()
