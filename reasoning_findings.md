# Does reasoning help decision models? — findings across Persona2Web, MuSR and CLadder

**Question:** can a decision model (cloud Jev, or the open Kev family) decide better if it first works through
intermediate steps (clarification questions, chains of decisions, tree of thought), and does it matter who writes
and who answers those steps?

**Short answer:** reasoning helps a lot when **the model that reasons also gives the answer** (reasoning-to-readout,
arXiv 2610.03935): +9 points on MuSR and +28 on CLadder for a 4B model over Kev-4B. Feeding reasoning steps to a
decision model's head helps little or not at all. Kev-4B's own tree of thought gave small, question-type-specific
gains (+2.4 MuSR, +3.8 CLadder, flat to negative on Persona2Web). With Jev deciding, the same tree hurt (−2.1 MuSR,
−4.0 CLadder). Jev in a single pass remained the strongest method on both new benchmarks.

Details per benchmark: [question_findings.md](question_findings.md) (Persona2Web),
[musr/RESULTS.md](musr/RESULTS.md), [cladder/RESULTS.md](cladder/RESULTS.md),
[seq_cod/RESULTS.md](seq_cod/RESULTS.md) (sequential chain of decisions on Persona2Web).

---

## Models

| Model | What it is | Answers by |
|---|---|---|
| Jev (`jev-1.14.0`) | closed decision model (TypeSafe cloud API) | one pass, scores options |
| Kev-0.6B / Kev-4B | open decision models: Qwen3-0.6B-Base / Qwen3.5-4B-Base + LoRA + pointer decision head, fitted temperature | one pass, scores options |
| Kev's backbone | the same base model with the adapter off (text generation) | writes steps |
| Qwen3.5-4B | post-trained (instruction + RL) version of Kev-4B's base, with a thinking mode | reasons, then reads out p(option label) |

## Results at a glance

### MuSR (747 questions: murder mysteries, object placements, team allocation)

| Method | Murder | Objects | Teams | **All** |
|---|---|---|---|---|
| **Jev direct** | **73.7%** | **62.5%** | **80.6%** | **72.2%** |
| Jev + tree of thought (Kev-4B backbone writes the steps) | 73.7% | 58.9% | 78.1% | 70.1% |
| Qwen3.5-4B thinking → readout (2 chains averaged) | 69.2% | 51.8% | 73.3% | 64.7% |
| Kev-4B + one fixed question on objects ("where was it initially?") | 56.7% | 57.7% | 62.8% | 59.0% |
| Kev-4B + tree of thought (confidence selection) | 55.9% | 57.3% | 61.1% | 58.1% |
| Kev-4B + tree of thought (information-gain selection) | 57.1% | 48.2% | 63.2% | 56.1% |
| **Kev-4B direct** | 56.7% | 47.8% | 62.8% | **55.7%** |
| Chance | 50.0% | 28.1% | 33.3% | 37.1% |

### CLadder (500 sampled causal yes/no questions)

| Method | Rung 1 | Rung 2 | Rung 3 | **All** |
|---|---|---|---|---|
| **Jev direct** | 93.0% | 80.0% | **91.8%** | **88.8%** |
| Jev + tree of thought (Kev-4B backbone writes the steps) | 90.6% | 71.7% | 89.7% | 84.8% |
| Qwen3.5-4B thinking → readout | **95.3%** | **82.1%** | 75.5% | 84.2% |
| Kev-4B + tree of thought | 63.2% | 57.2% | 59.8% | 60.2% |
| **Kev-4B direct** | 59.1% | 57.2% | 53.3% | **56.4%** |
| Chance | 50% | 50% | 50% | 50% |

### Persona2Web (offline decisions, 149 tasks)

| Decider | Method | Slots | Websites |
|---|---|---|---|
| Jev | direct → Qwen-9B multiple-choice questions | 85.4% → 81.9% (4 / 13 fixed / broke) | 2 / 4 |
| Kev-0.6B | direct → Qwen-9B multiple-choice questions, Jev answering | 63.8% → **71.2%** (26 / 7, p = 0.001) | 17 / 5 (p = 0.02) |
| Kev-4B | direct → Qwen-9B multiple-choice questions, Jev answering | 78.1% → 78.5% (12 / 11) | 11 / 7 |
| Kev-4B | direct → chain of decisions (all 543 decisions) | 78.1% → 76.5% (7 / 11) | 4 / 5 |
| Kev-4B | direct → tree of thought (dev, 192 decisions) | 75.8% → 75.8% (5 / 5) | 0 / 2 |

## Kev-4B tree of thought: consistent gains?

| Benchmark | Direct → tree | Fixed / broke | p | Where the change comes from |
|---|---|---|---|---|
| Persona2Web (dev) | slots 75.8 → 75.8%, websites 77.5 → 72.5% | 5 / 5, 0 / 2 | 1.0, 0.5 | flat / slightly worse |
| MuSR | 55.7 → 58.1% | 72 / 55 | 0.13 | all from object placements (+9.5); murder −0.4, teams −2.0 |
| CLadder | 56.4 → 60.2% | 50 / 31 | 0.045 | mostly rung 3 (+6.5) |

Not consistent. Positive on two of three benchmarks, borderline significant on one, and concentrated in
specific question types where one useful intermediate question exists (on MuSR objects a single fixed question
captures the whole gain). Small next to reasoning-to-readout (+9 to +28) and about 10× the calls of a direct
decision.

## Findings

1. **Reasoning helps when the reasoner answers.** Qwen3.5-4B with thinking beat Kev-4B by +9.0 on MuSR
   (123 / 56, p < 0.0001) and +27.8 on CLadder (151 / 12). The same model without thinking scores below Kev, so
   the gain is the reasoning.
2. **Decision heads mostly ignore reasoning they are given.** On MuSR, Kev-4B's final probability shifts a median of
   0.06 across different answers to a step. On Persona2Web, verified answers to good questions changed nothing.
   Steps help only when they make the decider state a fact it otherwise would not use (MuSR objects: writing
   Kev's own step answer into the state flipped its pick in 180 of 510 cases).
3. **Steps written by a weaker model hurt a stronger decider.** Jev lost 2–4 points with a tree from Kev-4B's
   backbone, as it lost slot accuracy with small-model questions on Persona2Web.
4. **The benefit of extra steps shrinks with decider strength.** Qwen-9B questions gave Kev-0.6B +5 to +7 on
   Persona2Web slots, Kev-4B about 0, Jev −3.5.
5. **Branch selection matters and neither rule tested is right.** Selecting by the decider's confidence rewards
   confirmation; selecting by expected information gain rejects confirmation but also the one helpful step,
   because Kev's knowledge and its decision are inconsistent.
6. **Calibration and accuracy are separate.** Kev-4B is the best calibrated arm on MuSR (ECE 0.128) but less
   accurate; the reasoning readout is the most accurate and least calibrated (ECE 0.225), with a slightly better
   Brier score.
7. **Jev in one pass beats a 4B model that reasons**, overall on both MuSR (72.2% vs 64.7%) and CLadder (88.8% vs
   84.2%); the 4B reasoner is ahead only on CLadder rungs 1–2.

## Kev-9B, BIG-Bench Hard and CRUXEval (100 questions per dataset; details in [bench/RESULTS.md](bench/RESULTS.md))

| Method | MuSR | CLadder | BBH | CRUXEval | **Pooled (400)** |
|---|---|---|---|---|---|
| Qwen3.5-9B thinking → readout | 67.0% | 87.0% | 87.0% | 98.0% | **84.8%** |
| Qwen3.5-4B thinking → readout | 65.0% | 86.0% | 84.0% | 99.0% | 83.5% |
| Jev + ToT (Kev-9B backbone writes) | 70.0% | 90.0% | 86.0% | 82.0% | 82.0% |
| Jev direct | 71.0% | 88.0% | 88.0% | 79.0% | 81.5% |
| Jev + ToT (Kev-4B backbone writes) | 68.0% | 85.0% | 86.0% | 80.0% | 79.8% |
| Kev-9B direct | 52.0% | 68.0% | 65.0% | 64.0% | 62.3% |
| Kev-9B + ToT | 50.0% | 67.0% | 65.0% | 65.0% | 61.8% |
| Kev-4B + ToT | 52.0% | 66.0% | 64.0% | 57.0% | 59.8% |
| Kev-4B direct | 52.0% | 61.0% | 64.0% | 56.0% | 58.2% |

- **Tree of thought does not help Kev at either size** (pooled: Kev-4B +1.6, p = 0.54; Kev-9B −0.5, p = 0.89).
- **A bigger Kev helps a little** (+4.1 pooled, p = 0.08); **reasoning-to-readout helps a lot** (+22 to +25, p < 0.0001),
  and at 9B it edges past Jev (84.8% vs 81.5%, p = 0.13), mainly on CRUXEval.
- **Better step writers stop the tree hurting Jev** (9B writer +0.5 vs 4B writer −1.7), but do not help it measurably.

### Why Kev-4B's small tree gains do not transfer to Kev-9B (diagnosis, 400 questions)

Holding each tree's kept steps fixed and swapping who answers them and who decides (`bench/diagnose_tot.py`):

| Steps written by | Answered by | Decided by | Direct → with steps |
|---|---|---|---|
| 9B backbone | Kev-4B | Kev-4B | 58.2 → 61.0% (+2.8) |
| 9B backbone | Kev-9B | Kev-9B | 61.8 → 61.8% (0.0) |
| 9B backbone | **Jev** | Kev-4B | 58.2 → **67.2% (+9.0, p < 0.001)** |
| 9B backbone | **Jev** | Kev-9B | 61.8 → **65.8% (+4.0, p = 0.06)** |

- **Not the questions:** Kev-9B's backbone writes steps at least as useful as Kev-4B's.
- **The step answers are the bottleneck at both sizes:** with Jev answering, the tree becomes a real gain; Kev-9B
  answers steps no better than Kev-4B (82% vs 81% agreement with Jev) and more confidently, so its wrong step
  answers cancel its right ones (27 fixed / 27 broken).
- **Kev-9B has less to fix:** half of the 4B tree's fixes are questions Kev-9B already gets right, and Kev-4B's
  CLadder gain was mostly correcting its own "no" bias (35% yes vs 52% gold), which Kev-9B does not have. Both
  deciders react to steps about equally (a step flips the pick 22% vs 25% of the time).
- **Implication:** improve step answering (distil a stronger answerer into Kev), not step writing.

### Better tree search: information gain, backtracking, ensembling (400 questions; details in [bench/RESULTS.md](bench/RESULTS.md))

Steps are scored by expected decision change (how much the decider's answer would move across the step's possible
answers), a step is kept only if it scores ≥ 0.05 (no forced first step), and steps that re-ask the final question
are filtered.

| Decider | Direct | Greedy confidence tree | Information gain | Backtracking | Ensemble |
|---|---|---|---|---|---|
| Kev-4B | 58.2% | 59.8% | **63.7%** (p = 0.028) | **63.5%** (p = 0.015) | **63.2%** (p = 0.029) |
| Kev-9B | 62.3% | 61.8% | 63.5% | **65.8%** (p = 0.087) | **65.8%** (p = 0.16) |

- **The search rule was part of the problem:** all three beat the greedy confidence tree at both sizes.
- **The gain comes mainly from better reasoning on the questions Kev is unsure about** (net +14 to +22 there, against
  −2 to +11 for the greedy tree), by picking steps that would change the decision and not trusting shaky step
  answers.
- **Questions are skipped** (no step kept, direct answer stands) 15–36% of the time, mostly when Kev is already
  confident; skipping itself is worth only 0–5 questions.
- **Backtracking is the most consistent and cheapest** (about 2.4 writer calls per question). The best Kev tree
  (65.8%) is still about 19 points below the reasoning readout (84.8%).

## Next experiment (proposed, not run): distilling into Kev

Distilling Jev's intermediate steps so that Kev + tree of thought reaches Jev would be a strong result only if
decomposition is a *better distillation target* than final answers. Jev + tree of thought is itself below Jev
direct, so the target should be Jev's quality, and Kev must also learn to decide with the steps in its input
(it currently ignores them).

| Arm | Training | Inference |
|---|---|---|
| A | none (Kev-4B) | direct |
| B (key control) | Jev's final answers | direct |
| C | Jev's step answers + final answers with the steps in the state | tree of thought |
| D | reasoning-readout probabilities (the paper's self-distillation) | direct |

Strong if C beats B significantly on held-out questions and closes most of the gap to Jev on more than one
benchmark; weak if C ≈ B. Training and test questions must be disjoint (split MuSR by story; better, train on
other decision data and test on MuSR and CLadder). Check Jev's terms before training on its outputs. Cheapest
first test: B vs C on MuSR split by story.

## Code

| Path | What |
|---|---|
| `p2w_qbank_eval.py` | Persona2Web question pipeline; decider / answerer set by `DECIDER_BASE_URL`, `ANSWERER_BASE_URL`, `KEV_API_KEY` |
| `seq_cod/` | Sequential chain of decisions on Persona2Web |
| `kev_cot/` | Kev-only reasoning on Persona2Web (CoT, decomposition, chain, tree, graph), `gen_modal.py` (Modal text generation + `/readout`), `paired_qbank.py` |
| `musr/` | MuSR runners: direct, chain / tree / fixed-question controls (`run_musr_chain.py`), reasoning readout (`run_readout.py`) |
| `cladder/` | CLadder runner (direct, readout, tree with Kev or Jev deciding) |
| `results/` | Raw per-decision results for every run above |

Serving: Kev-4B on Modal via the Kev skill's `kev_modal.py` (L40S, bearer key); text generation and readout via
`kev_cot/gen_modal.py` (`kev-backbone` = Qwen3.5-4B-Base, `kev-teacher` = Qwen3.5-4B). Data:
`hf download TAUR-Lab/MuSR --type dataset --local-dir data/musr_raw`;
`hf download causal-nlp/CLadder data/full_v1.5_default.csv --type dataset --local-dir data/cladder_raw`.
