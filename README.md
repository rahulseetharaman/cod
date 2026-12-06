# cod — clarification questions and reasoning before decisions

Does a decision model (cloud Jev, or the open Kev family) decide better if it first works through intermediate
steps (clarification questions, chains of decisions, tree of thought), and does it matter who writes and who
answers them? Tested on Persona2Web (149 personalised web tasks), MuSR (747 narrative reasoning questions),
CLadder (500 causal-inference questions), BIG-Bench Hard (506) and CRUXEval-O (500), with Kev-4B, Kev-9B and Jev.

**Results:**
- **Reasoning helps most when the model that reasons also gives the answer** (reasoning-to-readout,
  arXiv 2610.03935): a 4B model gains +9 points on MuSR and +28 on CLadder over Kev-4B.
- **Feeding reasoning steps to a decision head helps little.** Kev-4B's own tree of thought gave small,
  question-type-specific gains (+2.4 on MuSR, +3.8 on CLadder, flat on Persona2Web).
- **The same tree hurt Jev** (−2.1 on MuSR, −4.0 on CLadder).
- **Clarification questions:** multiple-choice questions significantly helped Kev-0.6B on Persona2Web, but not
  Kev-4B or Jev.
- **Jev in one pass** is the strongest method on MuSR and CLadder.

Start with **[reasoning_findings.md](reasoning_findings.md)** (all benchmarks). Per-benchmark details are in
[question_findings.md](question_findings.md), [musr/RESULTS.md](musr/RESULTS.md),
[cladder/RESULTS.md](cladder/RESULTS.md), [bench/RESULTS.md](bench/RESULTS.md) and [seq_cod/RESULTS.md](seq_cod/RESULTS.md).

## Layout

| Path | What |
|---|---|
| `question_findings.md` | Findings: setup, results, analysis, recommendations |
| `p2w_qbank_eval.py` | Pipeline: slots → candidates → questions → Jev answers → Jev decision → scoring |
| `question_bank.json` | Hand-written question bank (slot types and templates) |
| `p2w_qbank_analyze.py` | Per-question informativeness and cross-fitted "learned bank" |
| `p2w_qbank_rescore.py` | Re-score saved results with per-slot labels |
| `p2w_qbank_cache.json` | Frozen slots, candidates, generated questions, and per-slot labels for all 149 tasks |
| `oracle_cod/` | Oracle experiment: blind hand-written questions and verified answers |
| `reasoning_findings.md` | Cross-benchmark findings: reasoning, tree of thought, Jev vs Kev, proposed distillation |
| `seq_cod/` | Sequential chain of decisions on Persona2Web (program generator, interpreter, tests, results) |
| `kev_cot/` | Kev-only reasoning on Persona2Web (CoT, decomposition, chain, tree, graph of thought); `gen_modal.py` Modal text generation + `/readout` endpoint; `paired_qbank.py` paired scorer |
| `musr/` | MuSR: Kev direct, chain / tree of thought / fixed-question controls, reasoning-to-readout |
| `cladder/` | CLadder: Kev direct, reasoning-to-readout, tree of thought with Kev or Jev deciding |
| `bench/` | One grid over MuSR, CLadder, BIG-Bench Hard and CRUXEval-O: Kev-4B / Kev-9B / Jev, direct vs tree of thought vs reasoning readout, full traces (`run_bench.py`), Modal runner (`modal_runner.py`), tree-of-thought diagnosis (`diagnose_tot.py`); results in `bench/RESULTS.md` |
| `results/` | Raw results for every run (Persona2Web question runs, Kev-0.6B / Kev-4B reasoning runs, MuSR, CLadder) |

## Setup

Requires Python 3.12 and the Persona2Web data checked out at `Persona2Web/browser-use/` (uses `task/` and the
`cache/*_memories.pkl` memory banks).

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...       # candidate generation, gpt-4o judge
export TYPESAFE_API_KEY=...     # Jev
```

Optional local question generator (any OpenAI-compatible server, e.g. Ollama):

```bash
export QGEN_BASE_URL=http://localhost:11434/v1 QGEN_MODEL=qwen3.5:9b
```

Optional local decider / answerer: a [Kev](https://huggingface.co/jaredpalmer/kev-0.6b) server speaks the same
API as Jev. Unset means cloud Jev (`jev-1.14.0`).

```bash
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.6b --port 8009   # in the Kev repo
export DECIDER_BASE_URL=http://localhost:8009     # Kev decides
export ANSWERER_BASE_URL=http://localhost:8009    # Kev answers the questions (omit for Jev)
```

## Reproduce

```bash
# full runs (candidates are read from p2w_qbank_cache.json, so pools are identical)
python p2w_qbank_eval.py --arms noq    --out results/p2w_qbank_full_noq.json      # no questions
python p2w_qbank_eval.py --arms q      --out results/p2w_qbank_full_q.json        # bank yes/no questions
python p2w_qbank_eval.py --arms choiceq --out results/p2w_qbank_full_choiceq.json # generated multiple choice

# Kev decides (set DECIDER_BASE_URL; add ANSWERER_BASE_URL for Kev-answered questions)
python p2w_qbank_eval.py --arms q       --out results/p2w_qbank_kev_jevans_full_q.json
python p2w_qbank_eval.py --arms choiceq --out results/p2w_qbank_kev_jevans_full_choiceq.json

# 20-task pilot with every arm
python p2w_qbank_eval.py --tasks 20 --out results/pilot.json

# oracle experiment (ORACLE_OUT picks the output file, e.g. oracle_results_kev.json)
python oracle_cod/run_oracle.py

# per-question analysis
python p2w_qbank_analyze.py results/p2w_qbank_full_q.json
```

MuSR and CLadder data (not included):

```bash
hf download TAUR-Lab/MuSR --type dataset --local-dir data/musr_raw
hf download causal-nlp/CLadder data/full_v1.5_default.csv --type dataset --local-dir data/cladder_raw
hf download cruxeval-org/cruxeval --type dataset --local-dir data/crux_raw
# BIG-Bench Hard: the bbh/*.json files of github.com/suzgunmirac/BIG-Bench-Hard into data/bbh_raw/
```

Kev-4B was served on Modal with the Kev skill's `kev_modal.py` (L40S, bearer key in `KEV_API_KEY`); text generation
and readout endpoints come from `kev_cot/gen_modal.py`. Set `KEV_URL`, `GEN_URL`, `TEACHER_URL` and `KEV_API_KEY` to
your own endpoints. For Jev as the decider set `KEV_URL=https://api.typesafe.ai`, `DECIDER_MODEL=jev-1.14.0` and
`DECIDER_API_KEY`.
