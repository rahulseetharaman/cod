"""
Score Kev-with-chain-of-thought (kev_cot) against direct Kev (kev_noq), paired, with the corrected per-slot
labels. Slots and websites are reported separately.

  browser_env/bin/python3 kev_cot/analyze.py
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import p2w_qbank_eval as E  # noqa: E402
from seq_cod.analyze import mcnemar_p  # noqa: E402



def correct(d: dict, arm: str, cache: dict, gold_site: dict) -> tuple[bool, bool]:
    """(scorable, arm pick is correct)"""
    if d["kind"] == "site":
        ok = [E.site_match(c, gold_site[d["task_id"]]) for c in d["candidates"]]
    else:
        t = cache[d["task_id"]]
        if t.get("slot_gt2", {}).get(d["phrase"]) is None:
            return False, False
        lab = t.get("slot_labels2", {}).get(d["phrase"], {})
        ok = [bool(lab.get(c, False)) for c in d["candidates"]]
    return any(ok), (ok[d["candidates"].index(d[arm])] if d[arm] in d["candidates"] else False)


def bootstrap(rows: list[tuple[str, int]], reps: int = 2000) -> tuple[float, float]:
    by_p = defaultdict(list)
    for persona, diff in rows:
        by_p[persona].append(diff)
    ps, rng, diffs = list(by_p), random.Random(0), []
    for _ in range(reps):
        pick = [by_p[rng.choice(ps)] for _ in ps]
        diffs.append(sum(map(sum, pick)) / max(1, sum(map(len, pick))))
    diffs.sort()
    return diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="kev_cot")
    ap.add_argument("--arm", default="kev_cot")
    a = ap.parse_args()
    arm = a.arm
    dec = [json.loads(l) for l in open(ROOT / "results" / a.dir / "decisions.jsonl")]
    cache = E.load_cache()
    gold_site = {p["task_id"]: p["gt"]["website"] for p in E.load_pairs()}
    print(f"{len(dec)} decisions; pick changed vs kev_noq in {sum(d[arm] != d['kev_noq'] for d in dec)}\n")
    for kind in ("slot", "site"):
        rows = []
        for d in dec:
            if d["kind"] != kind:
                continue
            scorable, a = correct(d, "kev_noq", cache, gold_site)
            _, b = correct(d, arm, cache, gold_site)
            if scorable:
                rows.append((d["persona"], a, b))
        n = len(rows)
        if not n:
            continue
        acc_a, acc_b = sum(r[1] for r in rows) / n, sum(r[2] for r in rows) / n
        fixed = sum(b and not a for _, a, b in rows)
        broke = sum(a and not b for _, a, b in rows)
        lo, hi = bootstrap([(p, int(b) - int(a)) for p, a, b in rows])
        print(f"{'Slots' if kind == 'slot' else 'Websites'} (scorable n={n}): kev_noq {acc_a:.1%} -> {arm} {acc_b:.1%} "
              f"| fixed {fixed}, broke {broke}, McNemar p = {mcnemar_p(fixed, broke):.3f} "
              f"| Δ {acc_b - acc_a:+.1%} [95% CI by persona {lo:+.1%}, {hi:+.1%}]")


if __name__ == "__main__":
    main()
