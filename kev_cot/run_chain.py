"""
Chain of decisions / tree of thought with a single Kev model.

Kev-0.6B's backbone (Qwen3-0.6B-Base, adapter off) writes each next decision step, shown 3 example chains written
by Qwen 9B (other personas only); Kev's head answers each step; later steps are written AFTER seeing earlier
answers, so each step depends on the previous ones. Kev's head makes the final choice over the ORIGINAL
candidates with the whole chain in view.

  --mode chain : one step at a time, greedy, up to 3 steps (stops when the model writes "Done.")
  --mode tot   : at each depth the backbone proposes 3 alternative next steps (sampled); Kev answers each; each
                 branch is scored by Kev's confidence in its final choice given the path; the best branch is kept
                 and extended (beam 1, depth up to 3); final decision = Kev's choice on the best path.

  ~/Documents/gaming-jev/kev/.venv/bin/python kev_cot/run_chain.py --mode chain [--split all|dev|eval] [--limit N]
  browser_env/bin/python3 kev_cot/analyze.py --dir kev_chain --arm kev_chain   (or --dir kev_tot --arm kev_tot)
No gold labels are read here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_cot import INPUTS, KEV_URL, ROOT, Reasoner, decision_question, kev_choose, state_text

EXAMPLES = ROOT / "results" / "kev_chain" / "examples_9b_v2.jsonl"
N_SHOTS, SHOT_HISTORY, MAX_STEPS, TOT_BRANCH = 3, 5, 3, 3
STEP_TOKENS = 90
GEN_URL = os.environ.get("GEN_URL")   # remote step writer (kev_cot/gen_modal.py); unset = local Qwen3-0.6B-Base


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def site_core(s: str) -> str:
    s = re.sub(r"^(https?://)?(www\.)?", "", s.lower())
    return re.sub(r"[^a-z0-9]", "", re.split(r"\.(com|org|net|edu|io|co)\b", s)[0])


def restates_decision(options: list[str], rec: dict) -> bool:
    """A step whose options are the candidates (or, for websites, name candidate sites) is the decision again."""
    if rec["kind"] == "site":
        sites = [site_core(c) for c in rec["candidates"]]
        return any(any(s and (s in site_core(o) or (len(site_core(o)) > 3 and site_core(o) in s)) for s in sites)
                   for o in options)
    cands = {_norm(c) for c in rec["candidates"]}
    return sum(_norm(o) in cands for o in options) >= 2


# ── Examples ──────────────────────────────────────────────────────────────────

def load_examples(recs: dict) -> list[dict]:
    out = []
    for e in map(json.loads, open(EXAMPLES)):
        r = recs[e["key"]]
        steps = [s for s in e["steps"] if not restates_decision(s["options"], r)]   # label-free quality filter
        if len(steps) >= 2:
            out.append({**e, "steps": steps})
    return out


def pick_examples(rec: dict, examples: list[dict]) -> list[dict]:
    pool = [e for e in examples if e["persona"] != rec["persona"] and e["kind"] == rec["kind"]]
    same = [e for e in pool if e["slot_type"] == rec["slot_type"]]
    order = lambda e: hashlib.sha1(f"{rec['key']}::{e['key']}".encode()).hexdigest()
    chosen = sorted(same, key=order)[:N_SHOTS]
    if len(chosen) < N_SHOTS:
        chosen += sorted([e for e in pool if e not in chosen], key=order)[:N_SHOTS - len(chosen)]
    return chosen


def example_text(e: dict, recs: dict) -> str:
    r = recs[e["key"]]
    hist = "\n".join(f"  {x}" for x in r["evidence"][:SHOT_HISTORY])
    steps = "\n".join(f"Step {i}: {s['q']} Options: {' | '.join(s['options'])}\nAnswer {i}: {s['answer']}"
                      for i, s in enumerate(e["steps"], 1))
    return (f"User history (excerpt):\n{hist}\nTask: {r['intent']}\nDecision: {decision_question(r)}\n"
            f"Candidates: {' | '.join(r['candidates'])}\n{steps}\nDone.")


def chain_prompt(rec: dict, examples: list[str], path: list[dict]) -> str:
    hist = "\n".join(f"  {x}" for x in rec["evidence"])
    done = "".join(f"Step {i}: {s['q']} Options: {' | '.join(s['options'])}\nAnswer {i}: {s['answer']}\n"
                   for i, s in enumerate(path, 1))
    return ("Below, each decision about a user is made as a chain of smaller decisions. Each step is a "
            "multiple-choice question about the user's history, answered before the next step is written, and "
            "each later step builds on the earlier answers.\n\n" + "\n\n".join(examples) +
            f"\n\nUser history:\n{hist}\nTask: {rec['intent']}\nDecision: {decision_question(rec)}\n"
            f"Candidates: {' | '.join(rec['candidates'])}\n{done}Step {len(path) + 1}:")


# ── Model calls ───────────────────────────────────────────────────────────────

class StepWriter(Reasoner):
    def next_steps(self, prompt: str, n: int = 1, sample: bool = False) -> list[str]:
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        kw = dict(do_sample=True, temperature=0.8, top_p=0.95, num_return_sequences=n) if sample else dict(do_sample=False)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=STEP_TOKENS, pad_token_id=self.tok.eos_token_id,
                                      stop_strings=["\nAnswer", "Done.", "\nTask:", "\nUser history"],
                                      tokenizer=self.tok, **kw)
        L = ids["input_ids"].shape[1]
        return [self.tok.decode(o[L:], skip_special_tokens=True) for o in out]


class RemoteStepWriter:
    """Same interface as StepWriter, generating on a Modal endpoint (kev_cot/gen_modal.py), e.g. Kev-4B's
    backbone Qwen3.5-4B-Base. Stop strings and sampling settings match StepWriter."""
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def next_steps(self, prompt: str, n: int = 1, sample: bool = False) -> list[str]:
        body = json.dumps({"prompt": prompt, "n": n, "sample": sample, "max_new_tokens": STEP_TOKENS,
                           "stop": ["\nAnswer", "Done.", "\nTask:", "\nUser history"]}).encode()
        for wait in (2, 5, 15, 30, None):
            try:
                req = urllib.request.Request(f"{self.url}/generate", data=body, headers={
                    "content-type": "application/json", "authorization": f"Bearer {os.environ.get('KEV_API_KEY', '')}"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    return json.loads(r.read())["texts"]
            except Exception:
                if wait is None:
                    raise
                time.sleep(wait)


def parse_step(text: str) -> dict | None:
    """'<question> Options: a | b | c' -> step; None if the model wrote Done/garbage."""
    text = text.split("\nAnswer")[0].strip()
    if not text or text.startswith("Done"):
        return None
    m = re.match(r"(.+?)\s*Options:\s*(.+)$", text.replace("\n", " "))
    if not m:
        return None
    opts = list(dict.fromkeys(o.strip() for o in m.group(2).split("|") if o.strip()))[:5]
    q = m.group(1).strip()
    return {"q": q, "options": opts} if len(opts) >= 2 and len(q) > 8 else None


def kev_answer(state: str, step: dict) -> dict:
    body = json.dumps({"state": state, "questions": {"q": {
        "type": "choice", "instructions": step["q"], "criteria": {f"o{k}": o for k, o in enumerate(step["options"])}}}}).encode()
    for wait in (2, 5, 15, None):
        try:
            req = urllib.request.Request(f"{KEV_URL}/v1/systemone", data=body, headers={"content-type": "application/json",
                         **({"authorization": f"Bearer {os.environ['KEV_API_KEY']}"} if os.environ.get("KEV_API_KEY") else {})})
            with urllib.request.urlopen(req, timeout=120) as r:
                probs = json.loads(r.read())["answers"]["q"]["probabilities"]
            dist = {o: float(probs.get(f"o{k}", 0.0)) for k, o in enumerate(step["options"])}
            best = max(dist, key=dist.get)
            return {**step, "answer": best, "p": round(dist[best], 3)}
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)


def with_path(base: str, path: list[dict]) -> str:
    if not path:
        return base
    return base + "\n\nChain of decisions answered from the user's history (each step built on the earlier answers):\n" + \
        "\n".join(f"  Step {i}: {s['q']} (options: {' | '.join(s['options'])})\n  Answer: {s['answer']} ({s['p']:.2f})"
                  for i, s in enumerate(path, 1))


# ── Runs ──────────────────────────────────────────────────────────────────────

def run_chain(rec, writer, examples, base, question) -> tuple[list[dict], dict]:
    path, rejected = [], 0
    for _ in range(MAX_STEPS):
        step = parse_step(writer.next_steps(chain_prompt(rec, examples, path))[0])
        if step is None:
            break
        if restates_decision(step["options"], rec):
            rejected += 1
            break
        path.append(kev_answer(base, step))
    return path, {"rejected_steps": rejected}


def run_tot(rec, writer, examples, base, question) -> tuple[list[dict], dict]:
    path, tree = [], []
    best_val = None
    for depth in range(MAX_STEPS):
        proposals = [parse_step(t) for t in writer.next_steps(chain_prompt(rec, examples, path), TOT_BRANCH, sample=True)]
        seen, branches = set(), []
        for s in proposals:
            if s is None or restates_decision(s["options"], rec) or s["q"].lower() in seen:
                continue
            if any(_norm(s["q"]) == _norm(p["q"]) for p in path):      # already asked earlier on this path
                continue
            seen.add(s["q"].lower())
            answered = kev_answer(base, s)
            pick, probs = kev_choose(with_path(base, path + [answered]), question, rec["candidates"])
            branches.append({"step": answered, "pick": pick, "value": round(max(probs.values()), 3)})
        tree.append([{"q": b["step"]["q"], "answer": b["step"]["answer"], "value": b["value"], "pick": b["pick"]}
                     for b in branches])
        if not branches:
            break
        best = max(branches, key=lambda b: b["value"])
        if best_val is not None and best["value"] <= best_val:        # no branch raises confidence: stop expanding
            break
        path.append(best["step"])
        best_val = best["value"]
    return path, {"tree": tree}


GOT_ROUNDS = 2


def run_got(rec, writer, examples, base, question) -> tuple[list[dict], dict]:
    """Graph of thought: generate 3 branches, score them, AGGREGATE every branch that does not lower Kev's
    confidence into one merged node (keep the best single branch if the merge scores worse), then generate the
    next round from the merged node. Returns the final set of facts and the graph."""
    facts: list[dict] = []
    _, root_probs = kev_choose(base, question, rec["candidates"])
    current = round(max(root_probs.values()), 3)
    graph = [{"round": 0, "node": "root", "value": current}]
    for rnd in range(1, GOT_ROUNDS + 1):
        proposals = [parse_step(t) for t in writer.next_steps(chain_prompt(rec, examples, facts), TOT_BRANCH, sample=True)]
        seen, branches = set(), []
        for s in proposals:
            if s is None or restates_decision(s["options"], rec) or s["q"].lower() in seen:
                continue
            if any(_norm(s["q"]) == _norm(f["q"]) for f in facts):
                continue
            seen.add(s["q"].lower())
            answered = kev_answer(base, s)
            pick, probs = kev_choose(with_path(base, facts + [answered]), question, rec["candidates"])
            branches.append({"step": answered, "pick": pick, "value": round(max(probs.values()), 3)})
        node = {"round": rnd, "branches": [{"q": b["step"]["q"], "answer": b["step"]["answer"], "value": b["value"]}
                                           for b in branches]}
        if not branches:
            graph.append(node)
            break
        useful = [b for b in branches if b["value"] >= current]
        best = max(branches, key=lambda b: b["value"])
        merged_val = None
        if len(useful) >= 2:                                   # aggregation: merge complementary branches
            _, mprobs = kev_choose(with_path(base, facts + [b["step"] for b in useful]), question, rec["candidates"])
            merged_val = round(max(mprobs.values()), 3)
        node["merged_value"] = merged_val
        if merged_val is not None and merged_val >= best["value"] and merged_val > current:
            facts += [b["step"] for b in useful]
            current, node["kept"] = merged_val, f"merged {len(useful)} branches"
        elif best["value"] > current:
            facts.append(best["step"])
            current, node["kept"] = best["value"], "best single branch"
        else:
            node["kept"] = "none (no branch raised confidence)"
            graph.append(node)
            break
        graph.append(node)
    return facts, {"graph": graph}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["chain", "tot", "got"], default="chain")
    ap.add_argument("--split", choices=["all", "dev", "eval"], default="all")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="", help="suffix for the results dir, e.g. _4b")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    out_dir = ROOT / "results" / ({"chain": "kev_chain", "tot": "kev_tot", "got": "kev_got"}[a.mode] + a.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    path_f = out_dir / "decisions.jsonl"
    recs = {r["key"]: r for r in map(json.loads, open(INPUTS))}
    examples = load_examples(recs)
    todo_all = [r for r in recs.values() if a.split == "all" or r["split"] == a.split]
    done = {json.loads(l)["key"] for l in open(path_f)} if path_f.exists() else set()
    todo = [r for r in todo_all if r["key"] not in done][:a.limit]
    with open(out_dir / "config.json", "w") as f:
        json.dump({"mode": a.mode, "split": a.split, "step_writer": (f"{GEN_URL} ({os.environ.get('GEN_MODEL_NAME', 'remote')})" if GEN_URL
                                   else "Qwen/Qwen3-0.6B-Base (Kev-0.6B backbone, adapter off)"),
                   "examples": f"{len(examples)} Qwen-9B chains ({EXAMPLES.name}), {N_SHOTS} per decision, other personas, "
                               f"same slot type preferred, {SHOT_HISTORY} history lines each",
                   "max_steps": MAX_STEPS, "branching": TOT_BRANCH if a.mode in ("tot", "got") else None,
                   "got_rounds": GOT_ROUNDS if a.mode == "got" else None,
                   "value": "Kev's top probability on the final decision given the facts" if a.mode in ("tot", "got") else None,
                   "answerer_and_decider": f"Kev server {KEV_URL}", "written": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    print(f"{a.mode}[{a.split}]: {len(todo)} decisions to run ({len(done)} done), {len(examples)} usable examples", flush=True)
    writer = RemoteStepWriter(GEN_URL) if GEN_URL else StepWriter()
    arm = f"kev_{a.mode}"
    lock = threading.Lock()

    def one(rec):
        base, question = state_text(rec), decision_question(rec)
        t = time.time()
        try:
            noq, noq_p = kev_choose(base, question, rec["candidates"])
            ex = [example_text(e, recs) for e in pick_examples(rec, examples)]
            path, extra = {"chain": run_chain, "tot": run_tot, "got": run_got}[a.mode](rec, writer, ex, base, question)
            pick, pick_p = kev_choose(with_path(base, path), question, rec["candidates"])
        except Exception as e:                        # never saved on failure; rerun resumes it
            print(f"  ✗ {rec['key']}: {type(e).__name__}: {e}", flush=True)
            return
        out = {"key": rec["key"], "task_id": rec["task_id"], "persona": rec["persona"], "split": rec["split"],
               "kind": rec["kind"], "phrase": rec["phrase"], "candidates": rec["candidates"],
               "kev_noq": noq, "kev_noq_probs": noq_p, arm: pick, f"{arm}_probs": pick_p,
               "path": path, "n_steps": len(path), "seconds": round(time.time() - t, 1), **extra}
        with lock, open(path_f, "a") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"  {'=' if pick == noq else '≠'} {out['seconds']:5.1f}s {len(path)} steps  {rec['key'][:60]}", flush=True)

    if a.workers > 1 and GEN_URL:   # the local MPS writer is not thread-safe; parallel only with a remote writer
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, todo))
    else:
        for rec in todo:
            one(rec)


if __name__ == "__main__":
    main()
