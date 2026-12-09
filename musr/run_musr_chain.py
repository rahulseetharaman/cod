"""
MuSR chain of decisions / tree of thought with a single Kev model (Kev-4B), mirroring kev_cot/run_chain.py.

  examples : Qwen 9B (Ollama) writes example chains for the LAST 3 stories of each subset (held out of every
             run); each step is a multiple-choice sub-decision answered from the story.
  chain    : Kev-4B's backbone (Qwen3.5-4B-Base, Modal endpoint kev_cot/gen_modal.py) writes the next step after
             seeing the story, the 3 example chains of that subset and the earlier answered steps; Kev-4B's head
             answers each step (story + earlier steps as state); up to 3 steps; Kev's head makes the final choice
             with the whole chain in view.
  tot      : 3 sampled next steps per depth; each is answered and scored by Kev's top probability on the final
             question given the path; the best branch is kept (beam 1, up to 3 steps, stops if no branch raises
             confidence; repeated questions dropped).

  python3 musr/run_musr_chain.py examples
  KEV_URL=... GEN_URL=... KEV_API_KEY=... python3 musr/run_musr_chain.py run --mode chain|tot --tag kev4b \
      [--per-subset 50] [--workers 4]
  python3 musr/run_musr_chain.py report --tag kev4b_chain [--baseline kev4b_direct]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_musr import OUT, SUBSETS, kev_choose, load  # noqa: E402

N_HELD_OUT, MAX_STEPS, TOT_BRANCH, STEP_TOKENS = 3, 3, 3, 120
EXAMPLES = OUT / "examples_9b.jsonl"
OLLAMA = "http://localhost:11434/v1/chat/completions"
GEN_URL = os.environ.get("GEN_URL", "")
KEV_URL = os.environ.get("KEV_URL", "http://localhost:8009")
STOP = ["\nAnswer", "Done.", "\nStory:", "\nQuestion:"]


def held_out(recs: list[dict]) -> list[dict]:
    return [r for s in SUBSETS for r in [x for x in recs if x["subset"] == s][-N_HELD_OUT:]]


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower())) - {"the", "a", "an", "of", "to", "is", "in", "and", "would", "most",
                                                     "given", "story", "you", "which", "who", "how", "what", "be"}


def restates_question(step_q: str, rec: dict) -> bool:
    """True if a step just re-asks the final question (word overlap >= 0.6) or uses exactly its options AND
    its key verb (murderer / look / allocate). Sub-decisions about the same people (means, motive) are allowed."""
    a, b = _words(step_q), _words(rec["question"])
    if a and b and len(a & b) / len(a | b) >= 0.6:
        return True
    if re.search(r"murderer|killed|would look|look for|look to find|allocate", step_q.lower()):
        return True
    return bool(FINAL_Q.search(step_q.lower()))


FINAL_Q = re.compile(r"final (answer|return value|value|result|output)|return value of the (function|call)|"
                     r"what (does|will) (the )?(function|call|function call|`?f\b)[^?]* return|"
                     r"what is the (return value|output) of (the )?(function call |call )?`?f\(")


# ── Example chains from Qwen 9B ───────────────────────────────────────────────

EX_PROMPT = """Read the story, then break the final question into a CHAIN OF SMALLER DECISIONS.

Story:
{story}

Final question: {question}
Options: {options}

Write 2 or 3 steps. Each step is a multiple-choice question about a fact in the story that the final answer
depends on, followed by its answer from the story. Later steps must BUILD ON earlier answers (for example: who
had the means, then who had the motive, then who had the opportunity; or where the person last saw the object,
then whether they saw it being moved; or who is skilled at each task, then who works well together).
Rules:
- 2 to 4 short options per step, plus "unclear".
- Do NOT ask the final question itself.
- Answer each step from the story only.
Use exactly this format, then stop:
Step 1: <question> Options: <a> | <b> | unclear
Answer 1: <one of the options>
Step 2: <question> Options: <a> | <b> | unclear
Answer 2: <one of the options>
Done."""


def parse_chain(text: str) -> list[dict]:
    steps = []
    for m in re.finditer(r"Step\s*(\d+):\s*(.+?)\s*Options:\s*(.+?)\s*\n\s*Answer\s*\1:\s*(.+)", text):
        opts = [o.strip() for o in m.group(3).split("|") if o.strip()]
        if len(opts) >= 2 and m.group(4).strip():
            steps.append({"q": m.group(2).strip(), "options": opts, "answer": m.group(4).strip()})
    return steps[:MAX_STEPS]


def ask_9b(prompt: str) -> str:
    body = json.dumps({"model": "qwen3.5:9b", "temperature": 0, "reasoning_effort": "none", "max_tokens": 600,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def make_examples():
    recs = load()
    OUT.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(EXAMPLES)} if EXAMPLES.exists() else set()
    for r in held_out(recs):
        if r["id"] in done:
            continue
        prompt = EX_PROMPT.format(story=r["narrative"], question=r["question"], options=" | ".join(r["choices"]))
        steps, feedback = [], ""
        for _ in range(3):
            parsed = parse_chain(ask_9b(prompt + feedback))
            steps = [s for s in parsed if not restates_question(s["q"], r)]
            if len(steps) >= 2 and len(steps) == len(parsed):
                break
            feedback = "\n\nYour previous chain asked the final question itself or was malformed. Write 2-3 smaller decisions."
        print(f"  {r['id']}: {len(steps)} steps", flush=True)
        for s in steps:
            print(f"     {s['q']}  [{' | '.join(s['options'])}] -> {s['answer']}", flush=True)
        if len(steps) >= 2:
            with open(EXAMPLES, "a") as f:
                f.write(json.dumps({"id": r["id"], "subset": r["subset"], "steps": steps}) + "\n")


# ── Chain / tree with Kev-4B ──────────────────────────────────────────────────

def example_block(e: dict, recs: dict) -> str:
    r = recs[e["id"]]
    steps = "\n".join(f"Step {i}: {s['q']} Options: {' | '.join(s['options'])}\nAnswer {i}: {s['answer']}"
                      for i, s in enumerate(e["steps"], 1))
    return (f"Story:\n{r['narrative']}\n\nQuestion: {r['question']}\nOptions: {' | '.join(r['choices'])}\n"
            f"{steps}\nDone.")


GENERIC = {"Which", "Who", "Whom", "Whose", "Did", "Does", "Do", "Where", "What", "When", "How", "Is", "Was", "Were",
           "Are", "The", "Given", "Yes", "No", "Both", "Neither", "None", "Unclear", "After", "Before", "In", "On",
           "At", "If", "To", "For", "With", "From", "Has", "Had", "Have", "Can", "Could", "Would", "Should", "Why"}


def grounded(step: dict, rec: dict, example_qs: set[str]) -> bool:
    """Label-free check against copying from the examples: every capitalised word in the step must occur in the
    target story or its options, and the step must not repeat an example step verbatim."""
    if _norm(step["q"]) in example_qs:
        return False
    source = rec["narrative"] + " " + " ".join(rec["choices"])
    words = re.findall(r"\b[A-Z][a-z]{2,}\b", step["q"] + " " + " ".join(step["options"]))
    return all(w in GENERIC or w in source for w in words)


def step_line(i: int, s: dict) -> str:
    return f"Step {i}: {s['q']} Options: {' | '.join(s['options'])}\nAnswer {i}: {s['answer']}\n"


def chain_prompt(rec: dict, examples: list[str], path: list[dict]) -> str:
    return ("Each question about a story is answered through a chain of smaller decisions. Each step is a "
            "multiple-choice question about a fact in the story, answered before the next step is written; later "
            "steps build on earlier answers. Examples (from other stories):\n\n" + "\n\n".join(examples) +
            f"\n\nStory:\n{rec['narrative']}\n\nQuestion: {rec['question']}\nOptions: {' | '.join(rec['choices'])}\n"
            + "".join(step_line(i, s) for i, s in enumerate(path, 1)) + f"Step {len(path) + 1}:")


def with_path(story: str, path: list[dict]) -> str:
    if not path:
        return story
    return story + "\n\nChain of decisions answered from the story (each step built on the earlier answers):\n" + \
        "\n".join(f"  Step {i}: {s['q']} (options: {' | '.join(s['options'])})\n  Answer: {s['answer']} ({s['p']:.2f})"
                  for i, s in enumerate(path, 1))


def next_steps(prompt: str, n: int = 1, sample: bool = False) -> list[str]:
    body = json.dumps({"prompt": prompt, "n": n, "sample": sample, "max_new_tokens": STEP_TOKENS, "stop": STOP}).encode()
    for wait in (2, 5, 15, 30, None):
        try:
            req = urllib.request.Request(f"{GEN_URL.rstrip('/')}/generate", data=body, headers={
                "content-type": "application/json", "authorization": f"Bearer {os.environ.get('KEV_API_KEY', '')}"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())["texts"]
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)


def parse_step(text: str) -> dict | None:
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
    i, probs = kev_choose(state, step["q"], step["options"])
    return {**step, "answer": step["options"][i], "p": round(probs[i], 3)}


def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def valid(step, rec, path, example_qs) -> bool:
    return step is not None and not restates_question(step["q"], rec) and grounded(step, rec, example_qs) \
        and not any(_norm(step["q"]) == _norm(p["q"]) for p in path)


def run_chain(rec, examples, example_qs):
    path, rejected = [], 0
    for _ in range(MAX_STEPS):
        prompt = chain_prompt(rec, examples, path)
        raw = next_steps(prompt)[0]
        if raw.strip().startswith("Done"):
            break
        step = parse_step(raw)
        if not valid(step, rec, path, example_qs):          # greedy step rejected: try 3 samples
            rejected += 1
            step = next((s for s in map(parse_step, next_steps(prompt, TOT_BRANCH, sample=True))
                         if valid(s, rec, path, example_qs)), None)
            if step is None:
                break
        path.append(kev_answer(with_path(rec["narrative"], path), step))
    return path, {"rejected_steps": rejected}


def run_tot(rec, examples, example_qs):
    path, tree, best_val = [], [], None
    for _ in range(MAX_STEPS):
        proposals = [parse_step(t) for t in next_steps(chain_prompt(rec, examples, path), TOT_BRANCH, sample=True)]
        seen, branches = set(), []
        for s in proposals:
            if not valid(s, rec, path, example_qs) or _norm(s["q"]) in seen:
                continue
            seen.add(_norm(s["q"]))
            answered = kev_answer(with_path(rec["narrative"], path), s)
            pick, probs = kev_choose(with_path(rec["narrative"], path + [answered]), rec["question"], rec["choices"])
            branches.append({"step": answered, "pick": pick, "value": round(max(probs), 3)})
        tree.append([{"q": b["step"]["q"], "answer": b["step"]["answer"], "value": b["value"], "pick": b["pick"]}
                     for b in branches])
        if not branches:
            break
        best = max(branches, key=lambda b: b["value"])
        if best_val is not None and best["value"] <= best_val:
            break
        path.append(best["step"])
        best_val = best["value"]
    return path, {"tree": tree}


MIN_GAIN = 0.01   # nats; fixed before any tot_sep result was seen


def info_gain(rec, path, step) -> tuple[float, dict]:
    """Expected information gain of a step about the final choice, under Kev's own model:
    I(A; C) = sum_a q(a) KL(p(C | path + (step, a)) || p_bar), where q(a) is Kev's distribution over the step's
    answers and p(C | ...) is Kev's final distribution if the answer were a. Independent of which answer is
    observed, so a step that only confirms Kev's current lean scores ~0."""
    state = with_path(rec["narrative"], path)
    _, q = kev_choose(state, step["q"], step["options"])
    dists = []
    for a, qa in zip(step["options"], q):
        hyp = {**step, "answer": a, "p": 1.0}       # "if the answer were a"
        _, pc = kev_choose(with_path(rec["narrative"], path + [hyp]), rec["question"], rec["choices"])
        dists.append(pc)
    pbar = [sum(qa * d[c] for qa, d in zip(q, dists)) for c in range(len(rec["choices"]))]
    gain = sum(qa * sum(d[c] * math.log(d[c] / pbar[c]) for c in range(len(d)) if d[c] > 0 and pbar[c] > 0)
               for qa, d in zip(q, dists))
    best = max(range(len(q)), key=q.__getitem__)
    answered = {**step, "answer": step["options"][best], "p": round(q[best], 3)}
    return gain, {"answered": answered, "q": [round(x, 3) for x in q],
                  "final_if": {a: [round(x, 3) for x in d] for a, d in zip(step["options"], dists)}}


def run_tot_sep(rec, examples, example_qs):
    """Tree of thought with branches chosen by expected information gain (how much the step's answer would
    separate the options), not by Kev's confidence. Beam 1, up to 3 steps, stop when no branch gains > MIN_GAIN."""
    path, tree = [], []
    for _ in range(MAX_STEPS):
        proposals = [parse_step(t) for t in next_steps(chain_prompt(rec, examples, path), TOT_BRANCH, sample=True)]
        seen, branches = set(), []
        for st in proposals:
            if not valid(st, rec, path, example_qs) or _norm(st["q"]) in seen:
                continue
            seen.add(_norm(st["q"]))
            gain, info = info_gain(rec, path, st)
            branches.append({"gain": round(gain, 4), **info})
        tree.append([{"q": b["answered"]["q"], "answer": b["answered"]["answer"], "gain": b["gain"],
                      "q_dist": b["q"], "final_if": b["final_if"]} for b in branches])
        if not branches:
            break
        best = max(branches, key=lambda b: b["gain"])
        if best["gain"] <= MIN_GAIN:
            break
        path.append(best["answered"])
    return path, {"tree": tree}


IG_TEMP, MIN_EDC = 2.0, 0.05   # fixed before any tot_ig result was seen


def _tvd(a, b):
    return 0.5 * sum(abs(x - y) for x, y in zip(a, b))


def _branch(rec, path, st, cur):
    """Answer a proposed step and score it by expected decision change (see run_tot_ig)."""
    story, question, choices = rec["narrative"], rec["question"], rec["choices"]
    _, q = kev_choose(with_path(story, path), st["q"], st["options"])
    dists = [kev_choose(with_path(story, path + [{**st, "answer": a, "p": qa}]), question, choices)[1]
             for a, qa in zip(st["options"], q)]
    w = [x ** (1 / IG_TEMP) for x in q]
    edc = sum(t / sum(w) * _tvd(d, cur) for t, d in zip(w, dists))
    pbar = [sum(qa * d[c] for qa, d in zip(q, dists)) for c in range(len(choices))]
    mi = sum(qa * sum(d[c] * math.log(d[c] / pbar[c]) for c in range(len(d)) if d[c] > 0 and pbar[c] > 0)
             for qa, d in zip(q, dists))
    k = max(range(len(q)), key=q.__getitem__)
    return {"step": {**st, "answer": st["options"][k], "p": round(q[k], 3)}, "edc": round(edc, 4), "mi": round(mi, 4),
            "q": [round(x, 4) for x in q], "pbar": pbar, "after": dists[k],
            "final_if": {a: [round(x, 4) for x in d] for a, d in zip(st["options"], dists)}}


def _expand(rec, examples, example_qs, path, cur):
    """One writer call (3 sampled proposals) -> scored branches, best first."""
    proposals = [parse_step(t) for t in next_steps(chain_prompt(rec, examples, path), TOT_BRANCH, sample=True)]
    seen, branches = set(), []
    for st in proposals:
        if not valid(st, rec, path, example_qs) or _norm(st["q"]) in seen:
            continue
        seen.add(_norm(st["q"]))
        branches.append(_branch(rec, path, st, cur))
    return sorted(branches, key=lambda b: -b["edc"])


def _log(branches):
    return [{"q": b["step"]["q"], "answer": b["step"]["answer"], "edc": b["edc"], "mi": b["mi"], "q_dist": b["q"],
             "final_if": b["final_if"]} for b in branches]


DEAD_P, BT_BUDGET = 0.5, 5      # backtracking: a step is a dead end if answered "unclear" or with p < DEAD_P


def run_tot_bt(rec, examples, example_qs):
    """Backtracking search with the same value-of-information score. Depth-first: at each node try the informative
    steps (edc >= MIN_EDC) best first; a step the decider cannot answer reliably (answer "unclear" or p < DEAD_P)
    is a dead end, so the next-best step is tried, and if every informative step at a node is a dead end the search
    returns to the parent and tries its next step. A node with no informative step ends the path there (success).
    At most BT_BUDGET writer calls per question; with no successful path the direct answer stands."""
    _, cur0 = kev_choose(rec["narrative"], rec["question"], rec["choices"])
    log, budget = [], [BT_BUDGET]

    def dfs(path, cur, depth):
        if depth >= MAX_STEPS or budget[0] <= 0:
            return path, cur
        budget[0] -= 1
        branches = _expand(rec, examples, example_qs, path, cur)
        info = [b for b in branches if b["edc"] >= MIN_EDC]
        log.append({"depth": depth, "path": [s["q"] for s in path], "branches": _log(branches)})
        if not info:
            return path, cur                                   # nothing informative left: stop here
        for b in info:
            if b["step"]["answer"].lower() == "unclear" or b["step"]["p"] < DEAD_P:
                log.append({"depth": depth, "dead_end": b["step"]["q"], "answer": b["step"]["answer"], "p": b["step"]["p"]})
                continue
            res = dfs(path + [b["step"]], b["after"], depth + 1)
            if res is not None:
                return res
        log.append({"depth": depth, "backtrack": True})
        return None                                            # every informative step here was a dead end

    res = dfs([], cur0, 0)
    path, cur = res if res is not None else ([], cur0)
    return path, {"tree": log, "writer_calls": BT_BUDGET - budget[0], "final_probs": [round(x, 4) for x in cur]}


def run_tot_ens(rec, examples, example_qs):
    """Ensemble: every informative first step (edc >= MIN_EDC, up to TOT_BRANCH) starts its own path, extended
    greedily by the same score; the answer averages the decider's final distributions over the paths (also a
    majority vote is logged). With no informative first step the direct answer stands."""
    _, cur0 = kev_choose(rec["narrative"], rec["question"], rec["choices"])
    first = _expand(rec, examples, example_qs, [], cur0)
    log = [{"depth": 0, "path": [], "branches": _log(first)}]
    paths = []
    for b in [b for b in first if b["edc"] >= MIN_EDC]:
        path, cur = [b["step"]], b["after"]
        for depth in range(1, MAX_STEPS):
            nxt = [x for x in _expand(rec, examples, example_qs, path, cur) if x["edc"] >= MIN_EDC]
            log.append({"depth": depth, "path": [s["q"] for s in path], "branches": _log(nxt)})
            if not nxt:
                break
            path, cur = path + [nxt[0]["step"]], nxt[0]["after"]
        paths.append({"path": path, "final": [round(x, 4) for x in cur]})
    if not paths:
        return [], {"tree": log, "paths": [], "final_probs": [round(x, 4) for x in cur0]}
    k = len(rec["choices"])
    mean = [sum(p["final"][c] for p in paths) / len(paths) for c in range(k)]
    votes = [max(range(k), key=p["final"].__getitem__) for p in paths]
    return paths[0]["path"], {"tree": log, "paths": paths, "final_probs": [round(x, 4) for x in mean],
                              "vote": max(set(votes), key=votes.count)}


def run_tot_ig(rec, examples, example_qs):
    """Tree of thought with value-of-information selection (beam 1, 3 proposals per depth, up to MAX_STEPS).

    For each proposed step: q = the decider's distribution over the step's answers; for every possible answer a,
    p(C | path + a) = the decider's final distribution if the answer were a. Scores, all logged:
      edc = sum_a q_T(a) * TVD(p(C | path + a), p(C | path))   expected decision change, q tempered (T = IG_TEMP) so
                                                               an overconfident step answer does not zero the value
      mi  = sum_a q(a) * KL(p(C | path + a) || p_bar)           mutual information (as in run_tot_sep), for reference
    The step with the highest edc is kept only if edc >= MIN_EDC (no forced first step: otherwise the direct answer
    stands). The kept step carries the decider's argmax answer. Also returned: the marginal final distribution
    sum_a q(a) p(C | path_before_last + a) of the last kept step, which hedges over a possibly wrong step answer."""
    story, question, choices = rec["narrative"], rec["question"], rec["choices"]
    path, tree, marginal = [], [], None
    _, cur = kev_choose(story, question, choices)
    for _ in range(MAX_STEPS):
        proposals = [parse_step(t) for t in next_steps(chain_prompt(rec, examples, path), TOT_BRANCH, sample=True)]
        seen, branches = set(), []
        for st in proposals:
            if not valid(st, rec, path, example_qs) or _norm(st["q"]) in seen:
                continue
            seen.add(_norm(st["q"]))
            _, q = kev_choose(with_path(story, path), st["q"], st["options"])
            dists = []
            for a, qa in zip(st["options"], q):
                _, pc = kev_choose(with_path(story, path + [{**st, "answer": a, "p": qa}]), question, choices)
                dists.append(pc)
            w = [x ** (1 / IG_TEMP) for x in q]
            qt = [x / sum(w) for x in w]
            edc = sum(t * _tvd(d, cur) for t, d in zip(qt, dists))
            pbar = [sum(qa * d[c] for qa, d in zip(q, dists)) for c in range(len(choices))]
            mi = sum(qa * sum(d[c] * math.log(d[c] / pbar[c]) for c in range(len(d)) if d[c] > 0 and pbar[c] > 0)
                     for qa, d in zip(q, dists))
            k = max(range(len(q)), key=q.__getitem__)
            branches.append({"step": {**st, "answer": st["options"][k], "p": round(q[k], 3)}, "edc": round(edc, 4),
                             "mi": round(mi, 4), "q": [round(x, 4) for x in q], "pbar": pbar,
                             "after": dists[k], "final_if": {a: [round(x, 4) for x in d] for a, d in zip(st["options"], dists)}})
        tree.append([{"q": b["step"]["q"], "answer": b["step"]["answer"], "edc": b["edc"], "mi": b["mi"],
                      "q_dist": b["q"], "final_if": b["final_if"]} for b in branches])
        if not branches:
            break
        best = max(branches, key=lambda b: b["edc"])
        if best["edc"] < MIN_EDC:
            break
        path.append(best["step"])
        cur, marginal = best["after"], [round(x, 4) for x in best["pbar"]]
    return path, {"tree": tree, "marginal_probs": marginal}


OP_Q = re.compile(r"place (.+?) would look to find the (.+?) given the story")
FIXED_Q = {"initial": "Where was the {obj} initially located before it was moved?",   # what the tree tended to keep
           "lastseen": "Where did {person} last see the {obj}?"}                      # the belief question MuSR asks for


def run_fixed(mode, rec, examples, example_qs):
    """Controls (object placements only): one fixed step, no generation and no search."""
    person, obj = OP_Q.search(rec["question"]).groups()
    step = {"q": FIXED_Q[mode].format(person=person, obj=obj), "options": [*rec["choices"], "unclear"]}
    return [kev_answer(rec["narrative"], step)], {}


def run(mode: str, tag: str, per_subset: int, workers: int, subsets=SUBSETS):
    recs = load()
    by_id = {r["id"]: r for r in recs}
    hold = {r["id"] for r in held_out(recs)}
    examples, seen_story = [], set()
    for e in map(json.loads, open(EXAMPLES)):     # one example per story (some stories carry several questions)
        if by_id[e["id"]]["narrative"] not in seen_story:
            seen_story.add(by_id[e["id"]]["narrative"])
            examples.append(e)
    example_qs = {_norm(s["q"]) for e in examples for s in e["steps"]}
    pilot = [r for s in subsets for r in [x for x in recs if x["subset"] == s and x["id"] not in hold][:per_subset]]
    out_f = OUT / f"{tag}_{mode}.jsonl"
    done = {json.loads(l)["id"] for l in open(out_f)} if out_f.exists() else set()
    todo = [r for r in pilot if r["id"] not in done]
    print(f"{mode}: {len(todo)} to run ({len(done)} done); {len(examples)} example chains; writer {GEN_URL}", flush=True)
    lock = threading.Lock()

    def one(r):
        t = time.time()
        ex = [example_block(e, by_id) for e in examples if e["subset"] == r["subset"]]
        try:
            d, dp = kev_choose(r["narrative"], r["question"], r["choices"])
            if mode == "tot_sep":
                path, extra = run_tot_sep(r, ex, example_qs)
            elif mode in FIXED_Q:
                path, extra = run_fixed(mode, r, ex, example_qs)
            else:
                path, extra = (run_chain if mode == "chain" else run_tot)(r, ex, example_qs)
            pick, probs = kev_choose(with_path(r["narrative"], path), r["question"], r["choices"])
        except Exception as e:   # never saved; rerun resumes it
            print(f"  ✗ {r['id']}: {type(e).__name__}: {e}", flush=True)
            return
        out = {"id": r["id"], "subset": r["subset"], "choices": r["choices"], "answer_index": r["answer_index"],
               "direct": d, "direct_probs": [round(p, 4) for p in dp], "pick": pick,
               "probs": [round(p, 4) for p in probs], "direct_correct": d == r["answer_index"],
               "correct": pick == r["answer_index"], "path": path, "seconds": round(time.time() - t, 1), **extra}
        with lock, open(out_f, "a") as f:
            f.write(json.dumps(out) + "\n")
        print(f"  {'=' if pick == d else '≠'} {out['seconds']:5.1f}s {len(path)} steps {r['id']}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    report(f"{tag}_{mode}")


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def report(name: str):
    rows = [json.loads(l) for l in open(OUT / f"{name}.jsonl")]
    print(f"\n{name}: {len(rows)} questions (paired against Kev-4B direct on the same questions)")
    for sub in (*SUBSETS, "all"):
        g = [r for r in rows if sub == "all" or r["subset"] == sub]
        if not g:
            continue
        n, a, b = len(g), sum(r["direct_correct"] for r in g), sum(r["correct"] for r in g)
        fx = sum(r["correct"] and not r["direct_correct"] for r in g)
        br = sum(r["direct_correct"] and not r["correct"] for r in g)
        steps = sum(len(r["path"]) for r in g) / n
        print(f"  {sub:<18} n={n:3d}  direct {a / n:6.1%} -> {b / n:6.1%}  fixed {fx:2d} broke {br:2d} "
              f"(McNemar p = {mcnemar_p(fx, br):.3f})  changed {sum(r['pick'] != r['direct'] for r in g):2d}  "
              f"steps/q {steps:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["examples", "run", "report"])
    ap.add_argument("--mode", choices=["chain", "tot", "tot_sep", "initial", "lastseen"], default="chain")
    ap.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    ap.add_argument("--tag", default="kev4b")
    ap.add_argument("--per-subset", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "examples":
        make_examples()
    elif a.cmd == "run":
        run(a.mode, a.tag, a.per_subset, a.workers, tuple(a.subsets))
    else:
        report(a.tag)


if __name__ == "__main__":
    main()
