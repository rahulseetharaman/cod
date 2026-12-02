# Sequential Chain of Decisions (CoD) on Persona2Web

Does having Jev execute a short chain of **dependent** typed sub-decisions — where an earlier answer selects
the next question and its options — improve the final decision over direct Jev and over independent Q&A?

Real Persona2Web tasks and user histories only. Candidates, slots, and per-slot gold labels are the frozen ones
in `p2w_qbank_cache.json`; evidence (15 MiniLM-retrieved history entries per slot, the 24-line site evidence
for websites) is frozen once into `results/sequential_cod_p2w/frozen_inputs.jsonl` and reused by every arm.

## Arms

| Arm | What the final Jev `Choice` (over the original candidates) sees |
|---|---|
| `jc_noq` | task + history (direct Jev) |
| `jc_parallel` | + every question of the same program asked independently (all branch variants, no conditioning) |
| `jc_seq_text` | + chronological Q&A transcript of the executed chain |
| `jc_seq_state` | + typed intermediate state as JSON (values and confidences) |

A local LLM (qwen3.5:9b via Ollama, thinking off) writes the dependency program from the task, slot, frozen
candidates and frozen evidence only. Programs are validated (schema, acyclic single-parent dependencies, branch
coverage of every upstream value including `undetermined`, branches must differ, option grounding, no leading
questions, no answer/gold fields); invalid output is retried up to 3 times with the validation errors as
feedback, then falls back to direct Jev. `has_dependency=false` also falls back. Jev executes the chain step by
step; the interpreter picks each later step's branch from its parent's value. No model-generated code runs.

Not implemented: `jc_oneshot_structured` (the spec runs it only if `jc_seq_state` helps) and `jc_seq_oracle`
(needs intermediate answers annotated without seeing final labels).

## Splits

Predeclared and blind to correctness: a persona is in `dev` if `int(sha1(persona), 16) % 3 == 0`, else `eval`.
Develop on `dev`, freeze the generator prompt (its hash is recorded with every program), then run `eval`.
All 149 tasks were explored in earlier experiments, so even `eval` is within-benchmark, not an untouched test set.

## Commands

Run from the repo root with the project environment. Needs `TYPESAFE_API_KEY` (Jev) and an Ollama server with
`qwen3.5:9b`. `OPENAI_API_KEY` must also be set because the shared pipeline module creates its client on
import, although this experiment makes no OpenAI calls.

```bash
PY=browser_env/bin/python3

$PY -m seq_cod.run inputs                         # freeze evidence + candidates (once)
$PY -m seq_cod.run generate --split dev           # local LLM writes programs (cached, append-only)
$PY -m seq_cod.run execute  --split dev           # all arms with Jev
$PY -m seq_cod.run interventions --split dev --n 20
$PY -m seq_cod.analyze --split dev                # -> results/sequential_cod_p2w/metrics_dev.md

# held-out personas, after freezing the prompt
$PY -m seq_cod.run generate --split eval && $PY -m seq_cod.run execute --split eval
$PY -m seq_cod.run interventions --split eval --n 20 && $PY -m seq_cod.analyze --split eval

# tests (no network)
$PY -m unittest discover -s seq_cod/tests -t .
```

Options: `--limit-tasks N` (first N tasks of the split), `--concurrency K` (parallel decisions for Jev),
`QGEN_BASE_URL` / `QGEN_MODEL` to change the generator, `DECIDER_BASE_URL` / `ANSWERER_BASE_URL` to point the
decider/answerer at a local Kev server instead of cloud Jev.

## Outputs (`results/sequential_cod_p2w/`)

| File | Contents |
|---|---|
| `frozen_inputs.jsonl` | per decision: task, slot, candidates (frozen order), evidence lines — no gold |
| `programs.jsonl` | generated programs keyed by decision, with schema version, generator model, prompt hash, every attempt and validation error |
| `decisions_<split>.jsonl` | per decision: all arm picks and probabilities, program status, executed trace (questions, branch taken, answer distributions), parallel answers, Jev call counts, timing; gold and correctness only under `eval` |
| `interventions_<split>.jsonl` | forced-D1 and irrelevant-state diagnostics |
| `config_<split>.json` | models, prompt hash, thresholds, split rule, package versions |
| `metrics_<split>.md` | the analysis tables |
