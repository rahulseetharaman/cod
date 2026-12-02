"""
Metrics for the sequential CoD experiment.

  python -m seq_cod.analyze --split dev        (or eval / all)

Slots and website decisions are reported separately. A slot counts only if it has a per-slot gold value and
at least one correct candidate; fallback decisions are included in every overall number.
Uncertainty: exact McNemar on paired decisions, and a bootstrap that resamples personas (not slots).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "sequential_cod_p2w"
ARMS = ("jc_noq", "jc_parallel", "jc_seq_text", "jc_seq_state")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()] if path.exists() else []


def mcnemar_p(fixed: int, broke: int) -> float:
    m = fixed + broke
    if m == 0:
        return 1.0
    k = min(fixed, broke)
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m)


def paired(rows: list[dict], arm: str) -> dict:
    n = len(rows)
    acc = sum(r["eval"][arm] for r in rows) / n if n else float("nan")
    fixed = sum(r["eval"][arm] and not r["eval"]["jc_noq"] for r in rows)
    broke = sum(r["eval"]["jc_noq"] and not r["eval"][arm] for r in rows)
    both = sum(r["eval"]["jc_noq"] and r["eval"][arm] for r in rows)
    neither = sum(not r["eval"]["jc_noq"] and not r["eval"][arm] for r in rows)
    return {"n": n, "accuracy": acc, "fixed": fixed, "broke": broke, "unchanged_correct": both,
            "unchanged_wrong": neither, "mcnemar_p": mcnemar_p(fixed, broke)}


def bootstrap_diff(rows: list[dict], arm: str, reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Accuracy difference arm - jc_noq; resample personas with replacement."""
    by_p = defaultdict(list)
    for r in rows:
        by_p[r["persona"]].append(r["eval"][arm] - r["eval"]["jc_noq"])
    personas = list(by_p)
    if not personas:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    point = sum(sum(v) for v in by_p.values()) / sum(len(v) for v in by_p.values())
    diffs = []
    for _ in range(reps):
        pick = [by_p[rng.choice(personas)] for _ in personas]
        tot = sum(len(v) for v in pick)
        diffs.append(sum(sum(v) for v in pick) / tot if tot else 0.0)
    diffs.sort()
    return point, diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1]


def table(rows: list[dict], title: str) -> list[str]:
    out = [f"\n### {title} (n={len(rows)})\n",
           "| Arm | Accuracy | Fixed | Broke | Unchanged ✓ | Unchanged ✗ | McNemar p | Δ vs noq [95% CI, by persona] |",
           "|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        s = paired(rows, arm)
        if arm == "jc_noq":
            out.append(f"| {arm} | {s['accuracy']:.1%} | — | — | — | — | — | — |")
            continue
        d, lo, hi = bootstrap_diff(rows, arm)
        out.append(f"| {arm} | {s['accuracy']:.1%} | {s['fixed']} | {s['broke']} | {s['unchanged_correct']} | "
                   f"{s['unchanged_wrong']} | {s['mcnemar_p']:.2f} | {d:+.1%} [{lo:+.1%}, {hi:+.1%}] |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    sfx = f"{a.split}_{a.tag}" if a.tag else a.split
    dec = read_jsonl(OUT / f"decisions_{sfx}.jsonl")
    if not dec:
        raise SystemExit(f"no decisions for split {a.split}")
    progs = {p["key"]: p for p in read_jsonl(OUT / "programs.jsonl")}
    slots = [d for d in dec if d["kind"] == "slot"]
    sites = [d for d in dec if d["kind"] == "site"]
    s_scor = [d for d in slots if d["eval"]["scorable"]]
    w_scor = [d for d in sites if d["eval"]["scorable"]]
    lines = [f"# Sequential CoD — split `{a.split}`" + (f", run `{a.tag}`" if a.tag else "") + "\n",
             f"- tasks: {len({d['task_id'] for d in dec})}, personas: {len({d['persona'] for d in dec})}",
             f"- slot decisions: {len(slots)} (no gold: {sum(d['eval']['gold'] is None for d in slots)}; "
             f"gold but no correct candidate: {sum(d['eval']['gold'] is not None and not any(d['eval']['cand_ok']) for d in slots)}; "
             f"scorable: {len(s_scor)})",
             f"- website decisions: {len(sites)} (scorable: {len(w_scor)})"]

    status = Counter(d["program_status"] for d in dec)
    elig = [d for d in dec if not d["fallback"]]
    gen = [progs[d["key"]] for d in dec if d["key"] in progs]
    attempts = sum(p["n_attempts"] for p in gen)
    failed_attempts = sum(1 for p in gen for at in p["attempts"] if at.get("errors") or at.get("error"))
    lines += ["\n## Eligibility and fallback",
              f"- program status: {dict(status)}",
              f"- dependency-eligible and executed: {len(elig)} / {len(dec)}; fallback to jc_noq: {len(dec) - len(elig)}"
              f" (execution errors: {sum(1 for d in dec if d.get('exec_error'))})",
              f"- generator attempts: {attempts} for {len(gen)} decisions; attempts failing parse/validation: "
              f"{failed_attempts} ({failed_attempts / max(attempts, 1):.0%})",
              f"- eligible among scorable slots: {sum(not d['fallback'] for d in s_scor)} / {len(s_scor)}; "
              f"among scorable websites: {sum(not d['fallback'] for d in w_scor)} / {len(w_scor)}"]

    lines += table(s_scor, "Slots — all scorable (fallbacks included)")
    lines += table([d for d in s_scor if not d["fallback"]], "Slots — dependency-eligible only")
    lines += table(w_scor, "Websites — all scorable (fallbacks included)")

    lines += ["\n## By decision type and depth (eligible, scorable slots)\n",
              "| Group | n | noq | parallel | seq_text | seq_state |", "|---|---|---|---|---|---|"]
    groups = defaultdict(list)
    for d in s_scor:
        if not d["fallback"]:
            groups[f"type={d['decision_type']}"].append(d)
            groups[f"depth={d.get('depth')}"].append(d)
    for g, rows in sorted(groups.items()):
        accs = " | ".join(f"{sum(r['eval'][a] for r in rows) / len(rows):.0%}" for a in ARMS)
        lines.append(f"| {g} | {len(rows)} | {accs} |")

    gen_secs = sum(p["gen_seconds"] for p in gen)
    lines += ["\n## Cost",
              f"- local LLM: {attempts} generation calls, {gen_secs / 60:.1f} min total "
              f"({gen_secs / max(len(gen), 1):.1f} s per decision)",
              f"- Jev calls: {sum(d['jev_calls'] for d in dec)} total; per decision "
              f"{sum(d['jev_calls'] for d in dec) / len(dec):.1f} (jc_noq alone: 1)",
              f"- eligible decision, Jev calls by arm: noq 1; seq_text/seq_state {sum(len(d['trace']) for d in elig) / max(len(elig), 1):.1f} "
              f"chain calls (shared) + 1 final each; parallel "
              f"{sum(d.get('parallel_jev_calls', 0) for d in elig) / max(len(elig), 1):.1f} batched calls "
              f"({sum(len(d['parallel_answers']) for d in elig) / max(len(elig), 1):.1f} questions) + 1 final"]

    iv = read_jsonl(OUT / f"interventions_{sfx}.jsonl")
    if iv:
        dq = sum(any(x["downstream_question_changed"]) for x in iv)
        lines += ["\n## Diagnostics: branch intervention and irrelevant state",
                  f"- forced D1 to another valid value in {len(iv)} chained decisions",
                  f"- downstream question/options changed: {dq} / {len(iv)}",
                  f"- final seq_state choice changed after forcing D1: {sum(x['final_changed_by_forcing'] for x in iv)} / {len(iv)}",
                  f"- final seq_state choice changed after adding an irrelevant state variable: "
                  f"{sum(x['final_changed_by_irrelevant'] for x in iv)} / {len(iv)}"]

    text = "\n".join(lines)
    print(text)
    (OUT / f"metrics_{sfx}.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
