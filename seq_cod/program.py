"""
Dependency programs for sequential Chain of Decisions (CoD).

A program is a short chain of typed sub-decisions (2-3 steps). Step 1 is asked as written; every later step
branches on the value produced by an earlier step, so its question/options depend on that value.
The final decision (choosing among the ORIGINAL frozen candidates) is made outside this module.

Pure logic only — no model or network calls — so it can be unit-tested:
  build_generator_prompt()  prompt for the local program generator (never receives gold or baseline outcome)
  extract_json()            strict JSON extraction from free text
  validate_program()        schema, dependency, branch-coverage, grounding and leakage checks
  execute_program()         interpreter; `ask` is an injected callable that answers one question
  render_transcript() / render_state()   the two final-decider input formats
"""

from __future__ import annotations

import json
import re
from typing import Callable

SCHEMA_VERSION = "seq-cod-v1"
UNDETERMINED = "undetermined"
NOUL_VALUES = ("yes", "no", UNDETERMINED)
NOUL_YES, NOUL_NO = 0.65, 0.35          # Noul p >= 0.65 -> yes, <= 0.35 -> no, otherwise undetermined
MAX_STEPS, MIN_DEP_STEPS = 3, 2
MAX_OPTIONS = 6
ALLOWED_PROGRAM_KEYS = {"has_dependency", "decision_type", "rationale_for_dependency", "steps"}
ALLOWED_STEP_KEYS = {"id", "kind", "question", "options", "output_var", "depends_on", "branches"}
ALLOWED_BRANCH_KEYS = {"question", "options"}
DECISION_TYPES = {"context_conditioned", "category_conditioned", "condition_limit", "exception_override",
                  "updated_preference", "granularity", "other"}
GENERIC_OPTIONS = {UNDETERMINED, "yes", "no", "none of these", "other", "insufficient_evidence",
                   "insufficient evidence", "not applicable", "unknown"}
_LEADING = re.compile(r"\b(which|what) (option|candidate|answer) (is|would be) (correct|right|best)\b|"
                      r"\bis option \d|\bcorrect (option|candidate|answer)\b", re.I)
_VAR = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_STOP = set("""a an the and or of to for in on at by with from as is are was were be been this that these those
user users usual typical preferred their his her its it they them which what when where who how does do did
has have had not no yes than then into over under per more most less least any all some each other""".split())


# ── Generator prompt ──────────────────────────────────────────────────────────

GENERATOR_INSTRUCTIONS = """You design a short chain of DEPENDENT sub-decisions that helps resolve one vague phrase in a web task,
using only the task text, the user's history entries, and the candidate options shown.

First decide whether this slot has a REAL multi-step dependency, where the answer to one sub-decision
changes which question should be asked next. Typical real dependencies:
  - context_conditioned:  which context applies (e.g. work vs personal) -> which historical preference applies in that context
  - category_conditioned: which item category the task is about -> which preference the user has for that category
  - condition_limit:      whether a condition holds -> which limit or value applies under it
  - exception_override:   whether a newer or exceptional preference overrides the usual one -> the effective value
  - updated_preference:   whether the preference changed over time -> which period's value applies
If the slot is simple, the history has a single consistent value, or the sub-decisions would not depend on
each other, return {"has_dependency": false, ...} — do NOT force a dependency.

If there is a real dependency, write 2 or 3 steps:
  - Step "d1" has no dependency: a "choice" (with options) or a "noul" (yes/no) question.
  - Every later step depends on exactly one earlier step and gives a different question for EACH possible
    value of that step, in "branches". A "noul" step's values are "yes", "no", "undetermined"; a "choice"
    step's values are its options. Every value, including "undetermined", needs a branch.
  - Branches must really differ (different question and/or options), and each branch must make sense for
    the value it is conditioned on.
  - Every choice step must include "undetermined" among its options.
  - Each step writes one variable ("output_var") that a later step or the final decision uses.

Rules:
  - Ground every option in the supplied task, history, or candidates; never invent facts.
  - Be neutral: never ask which candidate/option is correct, and do not presuppose that any one candidate
    is right. Intermediate questions are about the user's situation or the task, not the final answer.
  - Do not add requirements the history and task do not support.
  - Avoid drifting from a broad preference to a narrower one (e.g. a city to a specific campus) unless the
    task asks for the narrow one.

Return ONLY a JSON object with this schema:
{"has_dependency": true|false,
 "decision_type": "context_conditioned|category_conditioned|condition_limit|exception_override|updated_preference|granularity|other",
 "rationale_for_dependency": "one sentence",
 "steps": [
   {"id": "d1", "kind": "choice", "question": "...", "options": ["...", "...", "undetermined"],
    "output_var": "snake_case_name", "depends_on": []},
   {"id": "d2", "kind": "choice", "output_var": "snake_case_name", "depends_on": ["d1"],
    "branches": {"<each d1 value>": {"question": "...", "options": ["...", "undetermined"]}}}
 ]}
When has_dependency is false, use "steps": []."""

GENERIC_EXAMPLE = """Example (different user, for format only):
Task: "Book a table at my usual restaurant for my usual party size"
Slot: "my usual party size"
{"has_dependency": true, "decision_type": "context_conditioned",
 "rationale_for_dependency": "The user books for different party sizes for family and work dinners.",
 "steps": [
  {"id": "d1", "kind": "choice", "question": "Which kind of occasion does this booking request most resemble in the user's history?",
   "options": ["family meal", "work dinner", "undetermined"], "output_var": "occasion", "depends_on": []},
  {"id": "d2", "kind": "choice", "output_var": "party_size_for_occasion", "depends_on": ["d1"],
   "branches": {
     "family meal": {"question": "What party size does the user usually book for family meals?", "options": ["2", "4", "undetermined"]},
     "work dinner": {"question": "What party size does the user usually book for work dinners?", "options": ["4", "6", "undetermined"]},
     "undetermined": {"question": "Does the user's history show one party size across all occasions?", "options": ["yes", "no", "undetermined"]}}}]}"""


def build_generator_prompt(intent: str, phrase: str, candidates: list[str], evidence_lines: list[str],
                           feedback: list[str] | None = None) -> str:
    """Only task text, slot phrase, frozen candidates and frozen evidence go in. No gold, no baseline outcome."""
    opts = "\n".join(f"  {i + 1}. {c}" for i, c in enumerate(candidates))
    hist = "\n".join(f"  E{i + 1:02d} {e}" for i, e in enumerate(evidence_lines))
    fb = ""
    if feedback:
        fb = "\n\nYour previous program was invalid. Fix these problems:\n" + "\n".join(f"  - {f}" for f in feedback)
    return (f"{GENERATOR_INSTRUCTIONS}\n\n{GENERIC_EXAMPLE}\n\n"
            f'Task: "{intent}"\nSlot to resolve: "{phrase}"\nCandidate values (final decision chooses among these):\n'
            f"{opts}\n\nUser history:\n{hist}{fb}")


# ── Parsing ───────────────────────────────────────────────────────────────────

def extract_json(text: str) -> dict:
    """First top-level JSON object in `text` (handles code fences / surrounding prose)."""
    if text is None:
        raise ValueError("empty generator output")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        return json.loads(fenced.group(1))
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in generator output")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object in generator output")


# ── Validation ────────────────────────────────────────────────────────────────

def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9$][a-z0-9$.+/-]*", s.lower()) if len(w) >= 3 and w not in _STOP}


def step_values(step: dict) -> list[str]:
    """The values a step can output (what downstream branches must cover)."""
    if step["kind"] == "noul":
        return list(NOUL_VALUES)
    return [_norm(o) for o in step["options"]]


def _clean_options(opts, errors: list[str], where: str) -> list[str]:
    if not isinstance(opts, list) or not all(isinstance(o, (str, int, float)) for o in opts):
        errors.append(f"{where}: options must be a list of strings")
        return []
    out = list(dict.fromkeys(str(o).strip() for o in opts if str(o).strip()))
    if UNDETERMINED not in {_norm(o) for o in out}:
        out.append(UNDETERMINED)               # normalisation (recorded by caller via `normalised`)
    if len(out) < 2 or len(out) > MAX_OPTIONS + 1:
        errors.append(f"{where}: needs 2-{MAX_OPTIONS} options plus 'undetermined' (got {len(out)})")
    return out


def validate_program(program: dict, *, intent: str, phrase: str, candidates: list[str],
                     evidence_lines: list[str]) -> tuple[dict | None, list[str], list[str]]:
    """
    Returns (normalised_program | None, errors, notes).
    normalised_program is None when invalid. A valid has_dependency=false program is returned as
    {"has_dependency": False, ...} with no steps (the caller falls back to direct Jev).
    """
    errors: list[str] = []
    notes: list[str] = []
    if not isinstance(program, dict):
        return None, ["program is not a JSON object"], notes
    extra = set(program) - ALLOWED_PROGRAM_KEYS
    if extra:
        errors.append(f"unexpected top-level keys {sorted(extra)} (no answers/labels allowed)")
    if not isinstance(program.get("has_dependency"), bool):
        errors.append("has_dependency must be true or false")
        return None, errors, notes
    dtype = str(program.get("decision_type", "other")).strip()
    if dtype not in DECISION_TYPES:
        notes.append(f"unknown decision_type {dtype!r} -> other")
        dtype = "other"
    if not program["has_dependency"]:
        if errors:
            return None, errors, notes
        return {"has_dependency": False, "decision_type": dtype,
                "rationale_for_dependency": str(program.get("rationale_for_dependency", "")), "steps": []}, [], notes

    steps_in = program.get("steps")
    if not isinstance(steps_in, list) or not (MIN_DEP_STEPS <= len(steps_in) <= MAX_STEPS):
        errors.append(f"a dependent program needs {MIN_DEP_STEPS}-{MAX_STEPS} steps")
        return None, errors, notes

    grounding_vocab = _content_words(" ".join([intent, phrase, *candidates, *evidence_lines]))
    steps: list[dict] = []
    ids: dict[str, dict] = {}
    out_vars: set[str] = set()
    for k, s in enumerate(steps_in):
        where = f"step {k + 1}"
        if not isinstance(s, dict):
            errors.append(f"{where}: not an object")
            continue
        extra = set(s) - ALLOWED_STEP_KEYS
        if extra:
            errors.append(f"{where}: unexpected keys {sorted(extra)}")
        sid = str(s.get("id", "")).strip()
        kind = str(s.get("kind", "")).strip().lower()
        var = str(s.get("output_var", "")).strip()
        deps = s.get("depends_on", [])
        if not sid or sid in ids:
            errors.append(f"{where}: missing or duplicate id")
        if kind not in ("choice", "noul"):
            errors.append(f"{where}: kind must be 'choice' or 'noul' (score is not supported)")
            continue
        if not _VAR.match(var) or var in out_vars:
            errors.append(f"{where}: output_var must be a new snake_case name")
        if not isinstance(deps, list):
            errors.append(f"{where}: depends_on must be a list")
            deps = []
        step = {"id": sid, "kind": kind, "output_var": var, "depends_on": [str(d) for d in deps]}
        if k == 0:
            if deps:
                errors.append("step 1 must not depend on anything")
            q = str(s.get("question", "")).strip()
            if not q:
                errors.append("step 1: missing question")
            step["question"] = q
            if kind == "choice":
                step["options"] = _clean_options(s.get("options"), errors, where)
        else:
            if len(deps) != 1:
                errors.append(f"{where}: must depend on exactly one earlier step")
                continue
            parent = ids.get(str(deps[0]))
            if parent is None:
                errors.append(f"{where}: depends on unknown or later step {deps[0]!r}")
                continue
            branches_in = s.get("branches")
            if not isinstance(branches_in, dict) or not branches_in:
                errors.append(f"{where}: needs 'branches' keyed by the values of {parent['id']}")
                continue
            branches: dict[str, dict] = {}
            for key, br in branches_in.items():
                bwhere = f"{where} branch {key!r}"
                if not isinstance(br, dict) or not str(br.get("question", "")).strip():
                    errors.append(f"{bwhere}: needs a question")
                    continue
                if set(br) - ALLOWED_BRANCH_KEYS:
                    errors.append(f"{bwhere}: unexpected keys {sorted(set(br) - ALLOWED_BRANCH_KEYS)}")
                b = {"question": str(br["question"]).strip()}
                if kind == "choice":
                    b["options"] = _clean_options(br.get("options"), errors, bwhere)
                branches[_norm(key)] = b
            missing = [v for v in step_values(parent) if v not in branches]
            unknown = [b for b in branches if b not in step_values(parent)]
            if missing:
                errors.append(f"{where}: no branch for {parent['id']} value(s) {missing}")
            if unknown:
                errors.append(f"{where}: branches for values {parent['id']} cannot output: {unknown}")
            renders = {json.dumps(b, sort_keys=True) for v, b in branches.items() if v in step_values(parent)}
            if len(renders) < 2:
                errors.append(f"{where}: all branches are identical, so the step does not depend on {parent['id']}")
            step["branches"] = {v: branches[v] for v in step_values(parent) if v in branches}
        steps.append(step)
        if sid:
            ids[sid] = step
        out_vars.add(var)

    # Grounding and neutrality over every rendered question/options
    for step in steps:
        renders = [step] if "question" in step else list(step.get("branches", {}).values())
        for r in renders:
            if _LEADING.search(r.get("question", "")):
                errors.append(f"step {step['id']}: leading question {r['question']!r}")
            for o in r.get("options", []):
                if _norm(o) in GENERIC_OPTIONS or re.fullmatch(r"[$\d.,\s+-]+", str(o)):
                    continue
                if not (_content_words(str(o)) & grounding_vocab):
                    errors.append(f"step {step['id']}: option {o!r} is not grounded in the task/history/candidates")

    if errors:
        return None, errors, notes
    return {"has_dependency": True, "decision_type": dtype,
            "rationale_for_dependency": str(program.get("rationale_for_dependency", "")), "steps": steps}, [], notes


# ── Execution ─────────────────────────────────────────────────────────────────

AskFn = Callable[[str, str, list[str] | None], dict]
"""ask(kind, question, options) -> {"value": str, "distribution": {value: prob}, "p_yes": float|None}"""


def render_step(step: dict, state: dict) -> dict:
    """Question/options for this step given the upstream state (branch chosen by the parent's value)."""
    if not step["depends_on"]:
        return {"branch": None, "question": step["question"], "options": step.get("options")}
    parent_var = state["_var_of"][step["depends_on"][0]]
    parent_value = _norm(state[parent_var]["value"])
    branch = step["branches"].get(parent_value) or step["branches"].get(UNDETERMINED)
    return {"branch": parent_value if parent_value in step["branches"] else UNDETERMINED,
            "question": branch["question"], "options": branch.get("options")}


def execute_program(program: dict, ask: AskFn, forced: dict[str, str] | None = None) -> tuple[dict, list[dict]]:
    """
    Run the steps in order. Each later step's question/options come from the branch selected by the value its
    parent produced. `forced` overrides a step's value (branch-intervention diagnostic) without asking it.
    Returns (resolved_state {var: {"value", "confidence", "distribution"}}, trace).
    """
    state: dict = {"_var_of": {s["id"]: s["output_var"] for s in program["steps"]}}
    trace: list[dict] = []
    for step in program["steps"]:
        r = render_step(step, state)
        if forced and step["id"] in forced:
            value = _norm(forced[step["id"]])
            ans = {"value": value, "distribution": {value: 1.0}, "p_yes": None, "forced": True}
        else:
            ans = ask(step["kind"], r["question"], r["options"])
            ans["value"] = _norm(ans["value"])
        conf = max(ans["distribution"].values()) if ans.get("distribution") else None
        state[step["output_var"]] = {"value": ans["value"], "confidence": conf,
                                     "distribution": ans.get("distribution")}
        trace.append({"id": step["id"], "kind": step["kind"], "output_var": step["output_var"],
                      "branch": r["branch"], "question": r["question"], "options": r["options"], **ans})
    return {k: v for k, v in state.items() if k != "_var_of"}, trace


def noul_value(p: float | None) -> str:
    if p is None:
        return UNDETERMINED
    return "yes" if p >= NOUL_YES else ("no" if p <= NOUL_NO else UNDETERMINED)


# ── Final-decider input formats ───────────────────────────────────────────────

def render_transcript(trace: list[dict]) -> str:
    """jc_seq_text: chronological Q&A transcript of the executed chain."""
    lines = ["Earlier sub-decisions, answered in order from the user's history (each later question depended on "
             "the earlier answer):"]
    for t in trace:
        conf = f" ({max(t['distribution'].values()):.2f})" if t.get("distribution") else ""
        lines.append(f"  {t['id']}. Q: {t['question']}")
        if t.get("options"):
            lines.append(f"      options: {'; '.join(t['options'])}")
        lines.append(f"      A: {t['value']}{conf}")
    return "\n".join(lines)


def render_state(state: dict) -> str:
    """jc_seq_state: typed intermediate state as data, uncertainties preserved."""
    data = {var: {"value": v["value"],
                  "confidence": round(v["confidence"], 3) if v["confidence"] is not None else None}
            for var, v in state.items()}
    return "Resolved intermediate state from earlier sub-decisions (JSON):\n" + json.dumps(data, indent=1)


def parallel_questions(program: dict) -> list[dict]:
    """jc_parallel: the same program's questions asked independently (every branch variant), no conditioning."""
    qs = []
    for step in program["steps"]:
        renders = [("", {"question": step["question"], "options": step.get("options")})] \
            if not step["depends_on"] else list(step["branches"].items())
        for branch, r in renders:
            qs.append({"step": step["id"], "branch": branch or None, "kind": step["kind"],
                       "question": r["question"], "options": r.get("options")})
    return qs


def render_parallel(answers: list[dict]) -> str:
    lines = ["Clarifying questions answered independently from the user's history:"]
    for a in answers:
        lines.append(f"  Q: {a['question']}")
        if a.get("options"):
            lines.append(f"      options: {'; '.join(a['options'])}")
        lines.append(f"      A: {a['value']}")
    return "\n".join(lines)
