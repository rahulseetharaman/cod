"""
Sequential Chain of Decisions on Persona2Web — inputs, program generation, execution, scoring.

  python -m seq_cod.run inputs                      # freeze evidence/candidates once (no gold)
  python -m seq_cod.run generate --split dev        # local LLM writes + validates dependency programs (cached)
  python -m seq_cod.run execute  --split dev        # all arms with Jev, same frozen inputs and cached programs
  python -m seq_cod.run interventions --split dev --n 20   # branch-intervention + irrelevant-state diagnostics
  python -m seq_cod.analyze --split dev             # metrics, paired tests, bootstrap

Splits are by persona with a predeclared hash rule (blind to correctness): dev = sha1(persona) % 3 == 0.
Outputs go to results/sequential_cod_p2w/ and are never overwritten (programs and decisions are append-only).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path

# Program generator: the project's local Qwen via Ollama (no-thinking config); Jev is the answerer and decider.
os.environ.setdefault("QGEN_BASE_URL", "http://localhost:11434/v1")
os.environ.setdefault("QGEN_MODEL", "qwen3.5:9b")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import p2w_qbank_eval as E  # noqa: E402
from typesafe_sdk import Choice, Noul  # noqa: E402

from seq_cod import program as P  # noqa: E402

OUT = ROOT / "results" / "sequential_cod_p2w"
INPUTS = OUT / "frozen_inputs.jsonl"
PROGRAMS = OUT / "programs.jsonl"
MAX_GEN_ATTEMPTS = 3
SITE_QUESTION = "Which website should this task be completed on, based on the user's history?"
PROMPT_SHA = hashlib.sha1((P.GENERATOR_INSTRUCTIONS + P.GENERIC_EXAMPLE).encode()).hexdigest()[:12]
ARMS = ("jc_noq", "jc_parallel", "jc_seq_text", "jc_seq_state")
TAG = ""   # --tag: suffix for decisions/config/interventions files (e.g. "kev"), so runs never overwrite each other


def out_name(prefix: str, split: str, ext: str) -> Path:
    return OUT / f"{prefix}_{split}{'_' + TAG if TAG else ''}.{ext}"


# ── IO helpers ────────────────────────────────────────────────────────────────

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def append_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def persona_split(persona: str) -> str:
    return "dev" if int(hashlib.sha1(persona.encode()).hexdigest(), 16) % 3 == 0 else "eval"


def state_text(rec: dict) -> str:
    return f"Task: {rec['intent']}\n\nUser history:\n" + "\n".join(rec["evidence"])


def decision_question(rec: dict) -> str:
    return SITE_QUESTION if rec["kind"] == "site" else f"Which value is the user's usual \"{rec['phrase']}\" for this task?"


# ── Phase 0: frozen inputs (no gold) ──────────────────────────────────────────

def build_inputs() -> list[dict]:
    """Evidence exactly as p2w_qbank_eval builds it; candidates from the frozen cache. Never rebuilt once written."""
    if INPUTS.exists():
        return read_jsonl(INPUTS)
    OUT.mkdir(parents=True, exist_ok=True)
    cache = E.load_cache()
    recs = []
    for pair in sorted(E.load_pairs(), key=lambda p: p["task_id"]):
        tid, persona, intent = pair["task_id"], pair["persona"], pair["intent"]
        c = cache[tid]
        for slot in c["slots"]:
            cands = c["cands"][slot["phrase"]]
            if len(cands) < 2:
                continue
            ev = E.retrieve(persona, f"{slot['phrase']} {intent}", E.EVIDENCE_K)
            recs.append({"key": f"{tid}|slot|{slot['phrase']}", "task_id": tid, "persona": persona,
                         "split": persona_split(persona), "intent": intent, "kind": "slot",
                         "phrase": slot["phrase"], "slot_type": slot["type"], "candidates": cands,
                         "evidence": [E.fmt_mem(m) for m in ev]})
        if c.get("explicit_site"):
            continue
        evidence = E.retrieve(persona, intent, 30)
        freq: dict[str, int] = {}
        for m in evidence:
            raw = str(m.get("website", "")).strip().lower()
            if raw and raw not in E.PHANTOM_SITES and not (" " in raw and "." not in raw):
                s = E.norm_site(raw)
                freq[s] = freq.get(s, 0) + 1
        cands = sorted(freq, key=lambda s: -freq[s])[:E.MAX_SITES]
        if len(cands) < 2:
            continue
        shown, lines = set(), []
        for s in cands:
            for m in [m for m in evidence if E.norm_site(str(m.get("website", ""))) == s][:3]:
                if id(m) not in shown:
                    shown.add(id(m))
                    lines.append(E.fmt_mem(m))
        recs.append({"key": f"{tid}|site", "task_id": tid, "persona": persona, "split": persona_split(persona),
                     "intent": intent, "kind": "site", "phrase": "website", "slot_type": "site",
                     "candidates": cands, "evidence": lines[:24]})
    with open(INPUTS, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return recs


# ── Phase 1: program generation (local LLM) ───────────────────────────────────

async def _qgen_text(prompt: str, attempt: int) -> str:
    kwargs = {} if E.QGEN_THINK else {"extra_body": {"reasoning_effort": "none"}}
    r = await E.qgen.chat.completions.create(model=E.QGEN_MODEL, temperature=0.3 * attempt,
                                             messages=[{"role": "user", "content": prompt}], **kwargs)
    return r.choices[0].message.content or ""


async def generate_program(rec: dict) -> dict:
    feedback, attempts, t0 = None, [], time.time()
    for attempt in range(MAX_GEN_ATTEMPTS):
        prompt = P.build_generator_prompt(rec["intent"], rec["phrase"], rec["candidates"], rec["evidence"], feedback)
        try:
            text = await _qgen_text(prompt, attempt)
            raw = P.extract_json(text)
        except Exception as e:  # network / parse
            attempts.append({"error": f"{type(e).__name__}: {e}"})
            feedback = ["Return one valid JSON object exactly matching the schema."]
            continue
        prog, errors, notes = P.validate_program(raw, intent=rec["intent"], phrase=rec["phrase"],
                                                 candidates=rec["candidates"], evidence_lines=rec["evidence"])
        attempts.append({"raw": raw, "errors": errors, "notes": notes})
        if prog is not None:
            status = "dependency" if prog["has_dependency"] else "no_dependency"
            return {"key": rec["key"], "schema_version": P.SCHEMA_VERSION, "generator_model": E.QGEN_MODEL,
                    "prompt_sha": PROMPT_SHA, "status": status, "program": prog, "attempts": attempts,
                    "n_attempts": len(attempts), "gen_seconds": round(time.time() - t0, 1)}
        feedback = errors[:8]
    return {"key": rec["key"], "schema_version": P.SCHEMA_VERSION, "generator_model": E.QGEN_MODEL,
            "prompt_sha": PROMPT_SHA, "status": "invalid", "program": None, "attempts": attempts,
            "n_attempts": len(attempts), "gen_seconds": round(time.time() - t0, 1)}


def load_programs() -> dict[str, dict]:
    progs = {}
    for p in read_jsonl(PROGRAMS):
        if p["prompt_sha"] == PROMPT_SHA and p["generator_model"] == E.QGEN_MODEL:
            progs[p["key"]] = p
    return progs


async def cmd_generate(split: str, limit: int | None) -> None:
    recs = [r for r in build_inputs() if split == "all" or r["split"] == split]
    if limit:
        tasks = sorted({r["task_id"] for r in recs})[:limit]
        recs = [r for r in recs if r["task_id"] in tasks]
    done = load_programs()
    todo = [r for r in recs if r["key"] not in done]
    print(f"generate[{split}]: {len(recs)} decisions, {len(todo)} to generate "
          f"(model {E.QGEN_MODEL}, prompt {PROMPT_SHA})", flush=True)
    sem = asyncio.Semaphore(2)   # Ollama serialises anyway; keep a small queue

    async def one(r):
        async with sem:
            p = await generate_program(r)
            append_jsonl(PROGRAMS, p)
            print(f"  {p['status']:<13} {p['n_attempts']} att {p['gen_seconds']:6.1f}s  {r['key']}", flush=True)

    await asyncio.gather(*[one(r) for r in todo])


# ── Phase 2: execution (Jev) ──────────────────────────────────────────────────

def _ask_sync(state: str, kind: str, question: str, options: list[str] | None) -> dict:
    t = time.time()
    if kind == "choice":
        r = E.call_with_retry(E.answerer, state, {"q": Choice(instructions=question,
                              criteria={f"o{i}": o for i, o in enumerate(options)})}, "chain step")
        probs = r.choices["q"].probabilities
        dist = {P._norm(o): float(probs.get(f"o{i}", 0.0)) for i, o in enumerate(options)}
        value = max(dist, key=dist.get)
        return {"value": value, "distribution": dist, "p_yes": None, "latency": round(time.time() - t, 3)}
    r = E.call_with_retry(E.answerer, state, {"q": Noul(instructions=question)}, "chain step")
    p = float(r.nouls["q"].noul)
    value = P.noul_value(p)
    return {"value": value, "distribution": {"yes": p, "no": 1 - p}, "p_yes": p, "latency": round(time.time() - t, 3)}


def _ask_batch_sync(state: str, qs: list[dict]) -> tuple[list[dict], int]:
    """jc_parallel: questions batched into as few Jev calls as possible (independent: they cannot read each
    other). Returns (answers, number_of_calls)."""
    out, calls = [], 0
    for start in range(0, len(qs), E.JEV_CHUNK):
        chunk = qs[start:start + E.JEV_CHUNK]
        spec = {}
        for j, q in enumerate(chunk):
            spec[f"q{j}"] = (Choice(instructions=q["question"],
                                    criteria={f"o{i}": o for i, o in enumerate(q["options"])})
                             if q["kind"] == "choice" else Noul(instructions=q["question"]))
        r = E.call_with_retry(E.answerer, state, spec, "parallel answers")
        calls += 1
        for j, q in enumerate(chunk):
            if q["kind"] == "choice":
                probs = r.choices[f"q{j}"].probabilities
                dist = {P._norm(o): float(probs.get(f"o{i}", 0.0)) for i, o in enumerate(q["options"])}
                out.append({**q, "value": max(dist, key=dist.get), "distribution": dist})
            else:
                p = float(r.nouls[f"q{j}"].noul)
                out.append({**q, "value": P.noul_value(p), "distribution": {"yes": p, "no": 1 - p}})
    return out, calls


async def run_decision(rec: dict, prog_entry: dict | None) -> dict:
    base, question, cands = state_text(rec), decision_question(rec), rec["candidates"]
    out: dict = {"key": rec["key"], "task_id": rec["task_id"], "persona": rec["persona"], "split": rec["split"],
                 "kind": rec["kind"], "phrase": rec["phrase"], "slot_type": rec["slot_type"], "candidates": cands,
                 "program_status": prog_entry["status"] if prog_entry else "missing",
                 "decision_type": ((prog_entry or {}).get("program") or {}).get("decision_type"),
                 "jev_calls": 0, "timing": {}}
    t = time.time()
    out["jc_noq"], out["jc_noq_probs"] = await E.jev_choose(base, question, cands)
    out["jev_calls"] += 1
    out["timing"]["jc_noq"] = round(time.time() - t, 2)
    prog = prog_entry["program"] if prog_entry and prog_entry["status"] == "dependency" else None
    if prog is None:                                       # fallback: no genuine dependency / invalid program
        for arm in ("jc_parallel", "jc_seq_text", "jc_seq_state"):
            out[arm], out[f"{arm}_probs"] = out["jc_noq"], out["jc_noq_probs"]
        out["fallback"] = True
        return out
    out["fallback"] = False
    out["depth"] = len(prog["steps"])
    try:
        t = time.time()
        state, trace = await asyncio.to_thread(P.execute_program, prog,
                                               lambda k, q, o: _ask_sync(base, k, q, o))
        out["jev_calls"] += len(trace)
        out["timing"]["chain"] = round(time.time() - t, 2)
        t = time.time()
        par, n_calls = await asyncio.to_thread(_ask_batch_sync, base, P.parallel_questions(prog))
        out["jev_calls"] += n_calls
        out["parallel_jev_calls"] = n_calls
        out["timing"]["parallel_answers"] = round(time.time() - t, 2)
    except Exception as e:
        out["exec_error"] = f"{type(e).__name__}: {e}"
        for arm in ("jc_parallel", "jc_seq_text", "jc_seq_state"):
            out[arm], out[f"{arm}_probs"] = out["jc_noq"], out["jc_noq_probs"]
        out["fallback"] = True
        return out
    out["trace"], out["resolved_state"], out["parallel_answers"] = trace, state, par
    prompts = {"jc_seq_text": base + "\n\n" + P.render_transcript(trace),
               "jc_seq_state": base + "\n\n" + P.render_state(state),
               "jc_parallel": base + "\n\n" + P.render_parallel(par)}
    t = time.time()
    picks = await asyncio.gather(*[E.jev_choose(p, question, cands) for p in prompts.values()])
    out["jev_calls"] += len(picks)
    out["timing"]["final_choices"] = round(time.time() - t, 2)
    for arm, (pick, probs) in zip(prompts, picks):
        out[arm], out[f"{arm}_probs"] = pick, probs
    return out


def score(out: dict, gold: dict) -> dict:
    """Evaluator only — gold never reaches generation or Jev."""
    ev: dict = {}
    if out["kind"] == "site":
        ev["gold"] = gold["website"]
        ok = [E.site_match(c, gold["website"]) for c in out["candidates"]]
    else:
        task = gold["cache"]
        g = task.get("slot_gt2", {}).get(out["phrase"])
        ev["gold"] = g["value"] if g else None
        labels = task.get("slot_labels2", {}).get(out["phrase"], {})
        ok = [bool(labels.get(c, False)) for c in out["candidates"]] if g else [False] * len(out["candidates"])
    ev["cand_ok"] = ok
    ev["scorable"] = (ev["gold"] is not None) and any(ok)
    for arm in ARMS:
        pick = out.get(arm)
        ev[arm] = ok[out["candidates"].index(pick)] if pick in out["candidates"] else False
    return ev


async def cmd_execute(split: str, limit: int | None, concurrency: int) -> None:
    recs = [r for r in build_inputs() if split == "all" or r["split"] == split]
    if limit:
        tasks = sorted({r["task_id"] for r in recs})[:limit]
        recs = [r for r in recs if r["task_id"] in tasks]
    progs = load_programs()
    missing = [r["key"] for r in recs if r["key"] not in progs]
    if missing:
        raise SystemExit(f"{len(missing)} decisions have no program yet; run `generate --split {split}` first")
    path = out_name("decisions", split, "jsonl")
    done = {d["key"] for d in read_jsonl(path)}
    todo = [r for r in recs if r["key"] not in done]
    cache = E.load_cache()
    gold_task = {p["task_id"]: p["gt"] for p in E.load_pairs()}
    write_config(split, recs, progs)
    print(f"execute[{split}]: {len(recs)} decisions, {len(todo)} to run", flush=True)
    sem = asyncio.Semaphore(concurrency)

    async def one(r):
        async with sem:
            out = await run_decision(r, progs[r["key"]])
            if out.get("exec_error") or any(out.get(a) is None for a in ARMS):
                # a failed model call is never scored or saved; the decision is rerun on the next resume
                print(f"  ✗ call failed, not saved: {r['key']} {out.get('exec_error', '')}", flush=True)
                return
            out["eval"] = score(out, {"website": gold_task[r["task_id"]]["website"], "cache": cache[r["task_id"]]})
            append_jsonl(path, out)
            flags = "".join(str(int(out["eval"][a])) for a in ARMS)
            print(f"  {out['program_status']:<13} {flags} ({'/'.join(ARMS)})  {r['key']}", flush=True)

    await asyncio.gather(*[one(r) for r in todo])


def write_config(split: str, recs: list[dict], progs: dict) -> None:
    import importlib.metadata as md
    cfg = {"split": split, "written": time.strftime("%Y-%m-%d %H:%M:%S"), "schema_version": P.SCHEMA_VERSION,
           "generator_model": E.QGEN_MODEL, "generator_base_url": E.QGEN_BASE_URL, "generator_thinking": E.QGEN_THINK,
           "prompt_sha": PROMPT_SHA, "jev_model": E.JEV_MODEL,
           "decider": E.DECIDER_BASE_URL or "cloud jev", "answerer": E.ANSWERER_BASE_URL or "cloud jev",
           "evidence_k": E.EVIDENCE_K, "noul_thresholds": [P.NOUL_NO, P.NOUL_YES], "max_steps": P.MAX_STEPS,
           "split_rule": "dev = int(sha1(persona), 16) % 3 == 0", "n_decisions": len(recs),
           "program_status": dict(Counter(progs[r["key"]]["status"] for r in recs if r["key"] in progs)),
           "python": platform.python_version(),
           "versions": {p: md.version(p) for p in ("typesafe-sdk", "openai", "sentence-transformers", "numpy")}}
    with open(out_name("config", split, "json"), "w") as f:
        json.dump(cfg, f, indent=1)


# ── Diagnostics: branch intervention and irrelevant state ─────────────────────

async def cmd_interventions(split: str, n: int, seed: int) -> None:
    decisions = [d for d in read_jsonl(out_name("decisions", split, "jsonl")) if not d["fallback"]]
    progs = load_programs()
    inputs = {r["key"]: r for r in build_inputs()}
    rng = random.Random(seed)
    sample = rng.sample(decisions, min(n, len(decisions)))      # blind to correctness
    path = out_name("interventions", split, "jsonl")
    print(f"interventions[{split}]: {len(sample)} of {len(decisions)} chained decisions (seed {seed})", flush=True)
    for d in sample:
        prog, rec = progs[d["key"]]["program"], inputs[d["key"]]
        base, question = state_text(rec), decision_question(rec)
        d1 = prog["steps"][0]
        actual = d["trace"][0]["value"]
        alts = [v for v in P.step_values(d1) if v != actual and v != P.UNDETERMINED] or \
               [v for v in P.step_values(d1) if v != actual]
        alt = rng.choice(alts)
        state2, trace2 = await asyncio.to_thread(P.execute_program, prog,
                                                 lambda k, q, o: _ask_sync(base, k, q, o), {d1["id"]: alt})
        changed_question = [t1["question"] != t2["question"] or t1.get("options") != t2.get("options")
                            for t1, t2 in zip(d["trace"][1:], trace2[1:])]
        pick_forced, _ = await E.jev_choose(base + "\n\n" + P.render_state(state2), question, rec["candidates"])
        irrelevant = dict(d["resolved_state"])
        irrelevant["session_page_count"] = {"value": "3", "confidence": 1.0, "distribution": None}
        pick_irrel, _ = await E.jev_choose(base + "\n\n" + P.render_state(irrelevant), question, rec["candidates"])
        out = {"key": d["key"], "d1_actual": actual, "d1_forced": alt,
               "downstream_question_changed": changed_question, "original_state": d["resolved_state"],
               "forced_state": state2, "forced_trace": trace2, "seq_state_original": d["jc_seq_state"],
               "seq_state_forced": pick_forced, "final_changed_by_forcing": pick_forced != d["jc_seq_state"],
               "seq_state_irrelevant": pick_irrel, "final_changed_by_irrelevant": pick_irrel != d["jc_seq_state"]}
        append_jsonl(path, out)
        print(f"  d1 {actual!r} -> {alt!r}: downstream changed {changed_question}, final changed "
              f"{out['final_changed_by_forcing']}, irrelevant changed {out['final_changed_by_irrelevant']}", flush=True)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inputs", "generate", "execute", "interventions"])
    ap.add_argument("--split", choices=["dev", "eval", "all"], default="dev")
    ap.add_argument("--limit-tasks", type=int)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global TAG
    TAG = a.tag
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "inputs":
        recs = build_inputs()
        c = Counter((r["split"], r["kind"]) for r in recs)
        print(f"{len(recs)} frozen decisions -> {INPUTS}\n" + "\n".join(f"  {k}: {v}" for k, v in sorted(c.items())))
    elif a.cmd == "generate":
        asyncio.run(cmd_generate(a.split, a.limit_tasks))
    elif a.cmd == "execute":
        asyncio.run(cmd_execute(a.split, a.limit_tasks, a.concurrency))
    else:
        asyncio.run(cmd_interventions(a.split, a.n, a.seed))


if __name__ == "__main__":
    main()
