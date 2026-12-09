"""
One grid, four datasets (MuSR, CLadder, BIG-Bench Hard, CRUXEval-O), with full traces.

Arms
  direct  --decider kev4b|kev9b|jev           the decider chooses among the options in one pass
  tot     --writer 4b|9b --decider kev4b|kev9b|jev
                                              tree of thought (confidence selection, as musr/run_musr_chain.py):
                                              the writer (Kev's backbone, adapter off) proposes 3 steps per depth,
                                              the decider answers them and decides; also records the decider's
                                              direct answer (first call)
  readout --teacher q4b|q9b                   Qwen3.5-{4B,9B} thinks (<= 1,536 tokens), answer read out as p(label)
                                              after "The correct answer is (", 2 chains averaged (arXiv 2610.03935)

Datasets (samples fixed by seed, examples from held-out items written by Qwen 9B via Ollama)
  musr     747 = all except the 3 held-out stories per subset (examples: results/musr/examples_9b.jsonl)
  cladder  500 random (seed 0)                                  (examples: results/cladder/examples_9b.jsonl)
  bbh      22 per task x 23 closed-answer tasks = 506 (seed 0); 2 held out per task for examples
  crux     CRUXEval output prediction as 4-way choice (gold + 3 Qwen-9B distractors, value-checked without
           running code); 500 problems + 3 held out

Endpoints / keys from the environment: KEV4B_URL KEV9B_URL GEN4B_URL GEN9B_URL TEACH4B_URL TEACH9B_URL,
KEV_API_KEY (Modal bearer), JEV_API_KEY (TypeSafe). Nothing secret is written to disk.

  python3 bench/run_bench.py crux_distractors
  python3 bench/run_bench.py examples --dataset bbh|crux
  python3 bench/run_bench.py run --dataset D --arm direct --decider kev9b
  python3 bench/run_bench.py run --dataset D --arm tot --writer 9b --decider jev
  python3 bench/run_bench.py run --dataset D --arm readout --teacher q9b
  python3 bench/run_bench.py report [--dataset D]
Output: results/bench/<dataset>/<run>.jsonl (one row per question) and results/bench/<dataset>/traces/<run>.jsonl
(every model call for that question).
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import random
import re
import string
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "bench"
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "musr"))
sys.path.insert(0, str(ROOT / "cladder"))
csv.field_size_limit(10 ** 8)

BBH_FREEFORM = {"dyck_languages", "multistep_arithmetic_two", "object_counting", "word_sorting"}
BBH_BINARY = {"boolean_expressions": ["True", "False"], "sports_understanding": ["yes", "no"],
              "web_of_lies": ["Yes", "No"]}
BBH_PER_TASK, BBH_HOLD = 22, 2
CRUX_N, CRUX_HOLD = 500, 3
LETTERS = string.ascii_uppercase


# ── Datasets: each returns (sample, held_out) as records {id, subset, narrative, question, choices, answer_index} ──

def load_musr():
    from run_musr import SUBSETS, load
    from run_musr_chain import held_out
    recs = load()
    hold = held_out(recs)
    hid = {r["id"] for r in hold}
    return [r for s in SUBSETS for r in recs if r["subset"] == s and r["id"] not in hid], hold


def load_cladder():
    import run_cladder
    return run_cladder.sample_and_holdout()


def _bbh_parse(task: str, ex: dict, i: int) -> dict | None:
    text, tgt = ex["input"], ex["target"].strip()
    if task in BBH_BINARY:
        choices = BBH_BINARY[task]
        story = text
    elif "Options:" in text:
        story, opts = text.split("Options:", 1)
        lines = [l.strip() for l in opts.strip().splitlines() if l.strip()]
        lettered = [re.match(r"^\(([A-Z])\)\s*(.*)$", l) for l in lines]
        if all(lettered):
            choices = [m.group(2) for m in lettered]
            if not re.fullmatch(r"\([A-Z]\)", tgt):
                return None                                    # a few targets are not letters: dropped
            ans = ord(tgt[1]) - 65
            return {"id": f"bbh/{task}/{i}", "subset": task, "narrative": story.strip(),
                    "question": "Which option is correct?", "choices": choices, "answer_index": ans}
        choices = [l.lstrip("- ").strip() for l in lines]       # "- Yes / - No" style
    else:
        return None
    if tgt not in choices:
        return None
    return {"id": f"bbh/{task}/{i}", "subset": task, "narrative": story.strip(),
            "question": "Which option is correct?", "choices": choices, "answer_index": choices.index(tgt)}


def load_bbh():
    sample, hold = [], []
    for f in sorted((DATA / "bbh_raw").glob("*.json")):
        task = f.stem
        if task in BBH_FREEFORM:
            continue
        recs = [r for i, ex in enumerate(json.load(open(f))["examples"]) if (r := _bbh_parse(task, ex, i))]
        rng = random.Random(f"bbh:{task}")
        picked = rng.sample(recs, BBH_PER_TASK + BBH_HOLD)
        sample += picked[:BBH_PER_TASK]
        hold += picked[BBH_PER_TASK:]
    return sample, hold


def _lit(s: str):
    try:
        return ("v", ast.literal_eval(s))
    except Exception:
        return ("s", s.strip())


CRUX_DISTRACTORS = OUT / "crux" / "distractors_9b.jsonl"


def crux_order():
    rows = [json.loads(l) for l in open(DATA / "crux_raw" / "test.jsonl")]
    random.Random(0).shuffle(rows)
    return rows


def load_crux():
    dis = {json.loads(l)["id"]: json.loads(l) for l in open(CRUX_DISTRACTORS)} if CRUX_DISTRACTORS.exists() else {}
    good = [r for r in crux_order() if len(dis.get(r["id"], {}).get("distractors", [])) >= 3]
    recs = []
    for r in good[:CRUX_N + CRUX_HOLD]:
        opts = [r["output"]] + dis[r["id"]]["distractors"][:3]
        order = list(range(4))
        random.Random(r["id"]).shuffle(order)
        recs.append({"id": f"crux/{r['id']}", "subset": "output_prediction",
                     "narrative": f"Python code:\n```python\n{r['code']}\n```\nThe function is called as f({r['input']}).",
                     "question": "What does this call return?", "choices": [opts[k] for k in order],
                     "answer_index": order.index(0)})
    return recs[:CRUX_N], recs[CRUX_N:]


def subset_ids(sample: list[dict], n: int = 250) -> set:
    """Fixed, outcome-blind subset: n questions stratified by subset (largest-remainder proportional allocation),
    ordered by sha1(id) within each subset."""
    by = {}
    for r in sample:
        by.setdefault(r["subset"], []).append(r)
    quota = {k: n * len(v) / len(sample) for k, v in by.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: -(quota[k] - alloc[k]))[:n - sum(alloc.values())]:
        alloc[k] += 1
    h = lambda r: hashlib.sha1(r["id"].encode()).hexdigest()
    return {r["id"] for k, v in by.items() for r in sorted(v, key=h)[:alloc[k]]}


LOADERS = {"musr": load_musr, "cladder": load_cladder, "bbh": load_bbh, "crux": load_crux}


def examples_file(ds: str) -> Path:
    return {"musr": ROOT / "results" / "musr" / "examples_9b.jsonl",
            "cladder": ROOT / "results" / "cladder" / "examples_9b.jsonl"}.get(ds, OUT / ds / "examples_9b.jsonl")


def pick_examples(ds: str, rec: dict, exs: list[dict], by_id: dict) -> list[dict]:
    """3 examples, label-free and deterministic: same subset first (one per story), then others."""
    order = lambda e: hashlib.sha1(f"{rec['id']}::{e['id']}".encode()).hexdigest()
    seen, uniq = set(), []
    for e in exs:                                             # one example per story
        n = by_id[e["id"]]["narrative"]
        if n not in seen:
            seen.add(n)
            uniq.append(e)
    same = sorted([e for e in uniq if e["subset"] == rec["subset"]], key=order)
    other = sorted([e for e in uniq if e["subset"] != rec["subset"]], key=order)
    k_same = {"musr": 3, "cladder": 1, "bbh": 2, "crux": 3}[ds]
    chosen = same[:k_same]
    return chosen + other[:3 - len(chosen)]


# ── Distractors and examples (local Qwen 9B via Ollama) ───────────────────────

def crux_distractors():
    import run_musr_chain as C
    CRUX_DISTRACTORS.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(CRUX_DISTRACTORS)} if CRUX_DISTRACTORS.exists() else set()
    ok = sum(1 for l in open(CRUX_DISTRACTORS) if len(json.loads(l)["distractors"]) >= 3) if done else 0
    lock = threading.Lock()

    def one(r):
        nonlocal ok
        gold = _lit(r["output"])
        found, raw = [], []
        for attempt in range(2):
            ask = ("List 5 different return values that a reader might predict for this call, including mistaken "
                   "ones." if attempt == 0 else "List 5 plausible but INCORRECT return values for this call.")
            text = C.ask_9b(f"```python\n{r['code']}\n```\nCall: f({r['input']})\n\n{ask} Write one Python literal "
                            f"per line and nothing else.")
            raw.append(text)
            for line in text.splitlines():
                line = line.strip().strip("`").strip()
                line = re.sub(r"^\d+[.)]\s*", "", line)
                v = _lit(line)
                if not line or v[0] == "s" or v == gold or any(_lit(x) == v for x in found):
                    continue
                found.append(line)
            if len(found) >= 3:
                break
        with lock:
            with open(CRUX_DISTRACTORS, "a") as f:
                f.write(json.dumps({"id": r["id"], "distractors": found[:3], "raw": raw}) + "\n")
            ok += len(found) >= 3
            print(f"  {r['id']}: {len(found)} distractors (usable so far {ok})", flush=True)

    todo = [r for r in crux_order() if r["id"] not in done]
    need = CRUX_N + CRUX_HOLD
    with ThreadPoolExecutor(2) as ex:
        for i in range(0, len(todo), 8):
            if ok >= need:
                break
            list(ex.map(one, todo[i:i + 8]))


EX_PROMPT = """Read the problem, then break the final question into a CHAIN OF SMALLER DECISIONS.

Problem:
{story}

Final question: {question}
Options: {options}

Write 2 or 3 steps. Each step is a multiple-choice question about an intermediate fact or result that the final
answer depends on, followed by its correct answer worked out from the problem. Later steps must BUILD ON
earlier answers ({hint}).
Rules:
- 2 to 4 short options per step, plus "unclear".
- Do NOT ask the final question itself.
Use exactly this format, then stop:
Step 1: <question> Options: <a> | <b> | unclear
Answer 1: <one of the options>
Step 2: <question> Options: <a> | <b> | unclear
Answer 2: <one of the options>
Done."""
HINTS = {"bbh": "for example: first establish a fact or partial result stated or implied in the problem, then "
                "combine it with the next fact",
         "crux": "for example: the value of a variable after the first operation, then after the loop, then what "
                 "is returned"}


def make_examples(ds: str):
    import run_musr_chain as C
    _, hold = LOADERS[ds]()
    f_out = examples_file(ds)
    f_out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(f_out)} if f_out.exists() else set()
    for r in hold:
        if r["id"] in done:
            continue
        prompt = EX_PROMPT.format(story=r["narrative"], question=r["question"], options=" | ".join(r["choices"]),
                                  hint=HINTS[ds])
        steps, fb = [], ""
        for _ in range(3):
            parsed = C.parse_chain(C.ask_9b(prompt + fb))
            steps = [s for s in parsed if not C.restates_question(s["q"], r)]
            if len(steps) >= 2 and len(steps) == len(parsed):
                break
            fb = "\n\nYour previous chain asked the final question itself or was malformed. Write 2-3 smaller decisions."
        print(f"  {r['id']}: {len(steps)} steps", flush=True)
        for s in steps:
            print(f"     {s['q'][:110]}  [{' | '.join(s['options'])[:80]}] -> {s['answer'][:40]}", flush=True)
        if len(steps) >= 2:
            with open(f_out, "a") as f:
                f.write(json.dumps({"id": r["id"], "subset": r["subset"], "steps": steps}) + "\n")


# ── Runs with full tracing ────────────────────────────────────────────────────

def configure(args):
    """Point the shared modules at the right endpoints BEFORE importing them (they read env at import)."""
    if args.arm in ("direct", "tot", "tot_ig", "tot_bt", "tot_ens"):
        if args.decider == "jev":
            os.environ.update(KEV_URL="https://api.typesafe.ai", DECIDER_MODEL="jev-1.14.0",
                              DECIDER_API_KEY=os.environ["JEV_API_KEY"])
        else:
            os.environ.update(KEV_URL=os.environ[{"kev4b": "KEV4B_URL", "kev9b": "KEV9B_URL"}[args.decider]],
                              DECIDER_MODEL="kev-latest")
            os.environ.pop("DECIDER_API_KEY", None)
    if args.arm in ("tot", "tot_ig", "tot_bt", "tot_ens"):
        os.environ["GEN_URL"] = os.environ[{"4b": "GEN4B_URL", "9b": "GEN9B_URL"}[args.writer]]


def run_name(args) -> str:
    return {"direct": f"direct_{args.decider}", "tot": f"tot_w{args.writer}_{args.decider}",
            "tot_ig": f"totig_w{args.writer}_{args.decider}", "tot_bt": f"totbt_w{args.writer}_{args.decider}",
            "tot_ens": f"totens_w{args.writer}_{args.decider}",
            "readout": f"readout_{args.teacher}"}[args.arm]


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a results file; skips a malformed (e.g. half-written) line instead of failing."""
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


_tl = threading.local()


def _ev(kind: str, **kw):
    ev = getattr(_tl, "events", None)
    if ev is not None:
        ev.append({"t": round(time.time(), 3), "kind": kind, **kw})


def _tail(text: str, story: str) -> str:
    i = text.find(story)
    return text if i < 0 else text[:i] + "<STORY>" + text[i + len(story):]


def install_tracing(C, story_of):
    """Wrap every model call made by the tree code so each question gets a full event log."""
    orig_choose, orig_next, orig_valid = C.kev_choose, C.next_steps, C.valid

    def kev_choose(state, question, options):
        t = time.time()
        i, probs = orig_choose(state, question, options)
        _ev("decide", state=_tail(state, story_of()), question=question, options=options,
            probs=[round(p, 4) for p in probs], pick=i, seconds=round(time.time() - t, 2))
        return i, probs

    def next_steps(prompt, n=1, sample=False):
        t = time.time()
        outs = orig_next(prompt, n, sample)
        _ev("generate", prompt_tail=_tail(prompt, story_of())[-3000:], n=n, sample=sample, outputs=outs,
            parsed=[C.parse_step(o) for o in outs], seconds=round(time.time() - t, 2))
        return outs

    def valid(step, rec, path, example_qs):
        ok = orig_valid(step, rec, path, example_qs)
        if step is not None:
            _ev("validate", step=step["q"], options=step["options"], ok=ok,
                restates=C.restates_question(step["q"], rec), grounded=C.grounded(step, rec, example_qs),
                repeat=any(C._norm(step["q"]) == C._norm(p["q"]) for p in path),
                verbatim_example=C._norm(step["q"]) in example_qs)
        return ok

    C.kev_choose, C.next_steps, C.valid = kev_choose, next_steps, valid


def run(args):
    configure(args)
    import run_musr_chain as C
    import run_readout as RO
    C.GENERIC.update({"True", "False", "None", "Python", "Options", "Step", "Answer"})
    RO.LETTERS = LETTERS
    ds = args.dataset
    sample, hold = LOADERS[ds]()
    by_id = {r["id"]: r for r in sample + hold}
    name = run_name(args)
    out_dir = OUT / ds
    (out_dir / "traces").mkdir(parents=True, exist_ok=True)
    out_f, tr_f = out_dir / f"{name}.jsonl", out_dir / "traces" / f"{name}.jsonl"
    done = {r["id"] for r in read_jsonl(out_f)} if out_f.exists() else set()
    keep = subset_ids(sample, args.n) if args.n else None
    todo = [r for r in sample if r["id"] not in done and (keep is None or r["id"] in keep)][:args.limit]
    exs = [json.loads(l) for l in open(examples_file(ds))] if args.arm.startswith("tot") else []
    example_qs = {C._norm(s["q"]) for e in exs for s in e["steps"]}
    install_tracing(C, lambda: getattr(_tl, "story", ""))
    with open(out_dir / f"{name}.config.json", "w") as f:
        json.dump({"dataset": ds, "run": name, "n_sample": len(sample), "arm": args.arm,
                   "decider": getattr(args, "decider", None), "writer": getattr(args, "writer", None),
                   "teacher": getattr(args, "teacher", None), "examples_file": str(examples_file(ds).relative_to(ROOT)),
                   "n_examples": len(exs), "max_steps": C.MAX_STEPS, "branching": C.TOT_BRANCH,
                   "readout": RO.ARMS["teacher_think2"][1] if args.arm == "readout" else None,
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    print(f"{ds}/{name}: {len(todo)} to run ({len(done)} done)", flush=True)
    lock = threading.Lock()

    def one(r):
        _tl.events, _tl.story = [], r["narrative"]
        t = time.time()
        row = {"id": r["id"], "subset": r["subset"], "answer_index": r["answer_index"], "n_choices": len(r["choices"])}
        try:
            if args.arm == "direct":
                pick, probs = C.kev_choose(r["narrative"], r["question"], r["choices"])
                row.update(pick=pick, probs=[round(p, 4) for p in probs])
            elif args.arm.startswith("tot"):
                chosen = pick_examples(ds, r, exs, by_id)
                blocks = [C.example_block(e, by_id) for e in chosen]
                d, dp = C.kev_choose(r["narrative"], r["question"], r["choices"])
                path, extra = {"tot": C.run_tot, "tot_ig": C.run_tot_ig, "tot_bt": C.run_tot_bt,
                               "tot_ens": C.run_tot_ens}[args.arm](r, blocks, example_qs)
                if args.arm == "tot_ig":       # hedged answer: marginal over the last kept step's possible answers
                    m = extra.get("marginal_probs") or dp
                    extra["pick_marginal"] = max(range(len(m)), key=m.__getitem__)
                    extra["correct_marginal"] = extra["pick_marginal"] == r["answer_index"]
                if extra.get("final_probs"):          # bt / ens: answer from the search itself
                    probs = extra["final_probs"]
                    pick = max(range(len(probs)), key=probs.__getitem__)
                else:
                    pick, probs = C.kev_choose(C.with_path(r["narrative"], path), r["question"], r["choices"])
                if "vote" in extra:
                    extra["correct_vote"] = extra["vote"] == r["answer_index"]
                row.update(direct=d, direct_probs=[round(p, 4) for p in dp], direct_correct=d == r["answer_index"],
                           pick=pick, probs=[round(p, 4) for p in probs], path=path,
                           examples=[e["id"] for e in chosen], **extra)
            else:
                url = os.environ[{"q4b": "TEACH4B_URL", "q9b": "TEACH9B_URL"}[args.teacher]]
                body = {"user": RO.user_text(r, "teacher_think2"), "labels": list(LETTERS[:len(r["choices"])]),
                        **RO.ARMS["teacher_think2"][1]}
                t0 = time.time()
                res = RO.call(url, body)["chains"]
                _ev("readout", user=_tail(body["user"], r["narrative"]), chains=res, seconds=round(time.time() - t0, 2))
                k = len(r["choices"])
                probs = [sum(c["probs"][i] for c in res) / len(res) for i in range(k)]
                row.update(pick=max(range(k), key=probs.__getitem__), probs=[round(p, 4) for p in probs],
                           chain_picks=[max(range(k), key=c["probs"].__getitem__) for c in res],
                           finished=[c["finished"] for c in res], chain_tokens=[c["chain_tokens"] for c in res])
            row["correct"] = row["pick"] == r["answer_index"]
            row["seconds"] = round(time.time() - t, 1)
        except Exception as e:     # never saved; a rerun resumes it
            print(f"  ✗ {r['id']}: {type(e).__name__}: {e}", flush=True)
            return
        with lock:
            with open(out_f, "a") as f:
                f.write(json.dumps(row) + "\n")
            with open(tr_f, "a") as f:
                f.write(json.dumps({"id": r["id"], "run": name, "events": _tl.events}, ensure_ascii=False) + "\n")
        print(f"  {'✓' if row['correct'] else '·'} {row['seconds']:6.1f}s {r['id']}", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))


# ── Report ────────────────────────────────────────────────────────────────────

LEGACY = {  # 4B runs done before this framework, on the same questions
    "musr": {"direct_kev4b": "results/musr/kev4b_direct.jsonl", "tot_w4b_kev4b": "results/musr/kev4b_tot.jsonl",
             "readout_q4b": "results/musr/readout_teacher_think2.jsonl", "tot_w4b_jev": "results/musr/jev_tot.jsonl"},
    "cladder": {"direct_kev4b": "results/cladder/direct.jsonl", "tot_w4b_kev4b": "results/cladder/tot.jsonl",
                "readout_q4b": "results/cladder/think2.jsonl", "tot_w4b_jev": "results/cladder/tot_jev.jsonl"}}
LABELS = [("totens_w9b_kev9b", "Kev-9B + ensemble ToT"), ("totbt_w9b_kev9b", "Kev-9B + backtracking ToT"),
          ("totig_w9b_kev9b", "Kev-9B + info-gain ToT"), ("totens_w4b_kev4b", "Kev-4B + ensemble ToT"),
          ("totbt_w4b_kev4b", "Kev-4B + backtracking ToT"), ("totig_w4b_kev4b", "Kev-4B + info-gain ToT"),
          ("direct_jev", "Jev direct"), ("tot_w9b_jev", "Jev + ToT (Kev-9B backbone writes)"),
          ("tot_w4b_jev", "Jev + ToT (Kev-4B backbone writes)"), ("readout_q9b", "Qwen3.5-9B thinking → readout"),
          ("readout_q4b", "Qwen3.5-4B thinking → readout"), ("tot_w9b_kev9b", "Kev-9B + ToT"),
          ("direct_kev9b", "Kev-9B direct"), ("tot_w4b_kev4b", "Kev-4B + ToT"), ("direct_kev4b", "Kev-4B direct")]


def load_runs(ds: str, ids: set) -> dict:
    runs = {}
    for key, rel in LEGACY.get(ds, {}).items():
        if (ROOT / rel).exists():
            runs[key] = {i: r for i, r in ((json.loads(l)["id"], json.loads(l)) for l in open(ROOT / rel)) if i in ids}
    for f in sorted((OUT / ds).glob("*.jsonl")):
        if f.stem in ("distractors_9b", "examples_9b"):
            continue
        runs[f.stem] = {r["id"]: r for r in read_jsonl(f) if r["id"] in ids}
    # Jev direct = the first (no-step) Jev call of a Jev tree run (prefer the 9B-writer run)
    jev_runs = [k for k in ("tot_w4b_jev", "tot_w9b_jev") if runs.get(k)]
    if jev_runs:                                # the more complete run
        k = max(jev_runs, key=lambda k: len(runs[k]))
        runs["direct_jev"] = {i: {**r, "pick": r["direct"], "correct": r["direct"] == r["answer_index"]}
                              for i, r in runs[k].items()}
    return runs


def report(dsets, n=None):
    from run_musr_chain import mcnemar_p
    for ds in dsets:
        sample, _ = LOADERS[ds]()
        ids = subset_ids(sample, n) if n else {r["id"] for r in sample}
        subs = sorted({r["subset"] for r in sample})
        runs = load_runs(ds, ids)
        print(f"\n### {ds} ({len(ids)} questions)")
        for key, label in LABELS:
            rows = runs.get(key)
            if not rows:
                continue
            n = len(rows)
            acc = sum(r["correct"] for r in rows.values()) / n
            line = f"  {label:38} n={n:3d}  all {acc:6.1%}"
            if len(subs) <= 4:
                for s in subs:
                    g = [r for r in rows.values() if r["subset"] == s]
                    line += f"  {s[:14]} {sum(r['correct'] for r in g) / max(1, len(g)):6.1%}"
            if "direct" in rows[next(iter(rows))] and key.startswith("tot"):
                fx = sum(r["correct"] and not r["direct"] == r["answer_index"] for r in rows.values())
                br = sum(r["direct"] == r["answer_index"] and not r["correct"] for r in rows.values())
                line += f"  | vs own direct {fx}/{br} p={mcnemar_p(fx, br):.3f}"
            print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["crux_distractors", "examples", "run", "report"])
    ap.add_argument("--dataset", choices=list(LOADERS))
    ap.add_argument("--arm", choices=["direct", "tot", "tot_ig", "tot_bt", "tot_ens", "readout"])
    ap.add_argument("--decider", choices=["kev4b", "kev9b", "jev"])
    ap.add_argument("--writer", choices=["4b", "9b"])
    ap.add_argument("--teacher", choices=["q4b", "q9b"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--n", type=int, help="restrict to the fixed stratified subset of this size (e.g. 250)")
    a = ap.parse_args()
    if a.cmd == "crux_distractors":
        crux_distractors()
    elif a.cmd == "examples":
        make_examples(a.dataset)
    elif a.cmd == "run":
        run(a)
    else:
        report([a.dataset] if a.dataset else list(LOADERS), a.n)


if __name__ == "__main__":
    main()
