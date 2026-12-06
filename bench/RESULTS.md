# Kev-4B vs Kev-9B vs Jev, with and without reasoning — MuSR, CLadder, BIG-Bench Hard, CRUXEval

Code: `bench/run_bench.py` (all arms, datasets, tracing), `bench/modal_runner.py` (runs the grid on Modal),
`bench/run_grid.sh` (local driver, superseded). Every run has a results file
`results/bench/<dataset>/<run>.jsonl`, a config `<run>.config.json`, and a full trace `traces/<run>.jsonl`.
0 failed calls in every run.

## Setup

| Arm | What happens |
|---|---|
| Kev-4B / Kev-9B direct | the decision model reads the problem and chooses among the options in one pass |
| Kev + tree of thought | Kev's own backbone (Qwen3.5-4B-Base / Qwen3.5-9B-Base, adapter off) proposes 3 steps per depth, shown 3 example chains Qwen 9B wrote for held-out items; Kev answers each step and decides; the branch with the highest Kev confidence is kept (beam 1, ≤ 3 steps) |
| Jev direct | cloud Jev (`jev-1.14.0`) in one pass (the first call of a Jev tree run) |
| Jev + tree of thought | the same tree with Jev answering and deciding; steps from Kev-4B's or Kev-9B's backbone |
| Qwen thinking → readout | Qwen3.5-4B / Qwen3.5-9B (post-trained, thinking) reasons ≤ 1,536 tokens, then p(option label) is read after "The correct answer is ("; 2 chains averaged (arXiv 2610.03935) |

| Dataset | Full set | Notes |
|---|---|---|
| MuSR | 747 | murder mysteries, object placements, team allocation; 3 stories per subset held out |
| CLadder | 500 | random sample (seed 0) of causal yes/no questions; rungs 1–3 |
| BIG-Bench Hard | 506 | 22 per task × the 23 tasks with a closed answer set (free-form tasks excluded: dyck_languages, multistep_arithmetic_two, object_counting, word_sorting); 2 per task held out |
| CRUXEval-O | 500 | output prediction as a 4-way choice: the true output + 3 wrong outputs written by Qwen 9B, checked to differ in value (`ast.literal_eval`, code never executed); 3 held out. Input prediction not used: several inputs can give the same output, and checking would need running the code |

**Trim.** For cost (Modal allowed ~10 GPUs at once and the 9B readout needs ~4 GPU-minutes per question), the
tree and readout arms were run on a fixed **100-question subset per dataset**: stratified by subset / task
(largest-remainder proportional allocation), ordered by sha1(question id), chosen without looking at results.
Direct arms ran on the full sets. All comparisons below are on the same 100 questions unless marked "full".

## Leaderboard — 100 questions per dataset

| Method | MuSR | CLadder | BBH | CRUXEval | **Pooled (400)** |
|---|---|---|---|---|---|
| **Qwen3.5-9B thinking → readout** | 67.0% | 87.0% | 87.0% | **98.0%** | **84.8%** |
| Qwen3.5-4B thinking → readout | 65.0% | 86.0% | 84.0% | **99.0%** | 83.5% |
| Jev + ToT (Kev-9B backbone writes) | 70.0% | **90.0%** | 86.0% | 82.0% | 82.0% |
| **Jev direct** | **71.0%** | 88.0% | **88.0%** | 79.0% | 81.5% |
| Jev + ToT (Kev-4B backbone writes) | 68.0% | 85.0% | 86.0% | 80.0% | 79.8% |
| **Kev-9B direct** | 52.0% | 68.0% | 65.0% | 64.0% | 62.3% |
| Kev-9B + ToT | 50.0% | 67.0% | 65.0% | 65.0% | 61.8% |
| Kev-4B + ToT | 52.0% | 66.0% | 64.0% | 57.0% | 59.8% |
| **Kev-4B direct** | 52.0% | 61.0% | 64.0% | 56.0% | 58.2% |
| Chance | 37% | 50% | ~30% | 25% | |

Full-set direct accuracy (for scale): Kev-4B 55.7 / 56.4 / 64.6 / 57.8 and Kev-9B 55.8 / 61.2 / 65.2 / 62.6 on
MuSR / CLadder / BBH / CRUXEval; Jev 72.2 (MuSR, 747) and 88.8 (CLadder, 500).

## Paired comparisons, pooled over the 400 questions

| Comparison | Accuracy | Fixed / broke | McNemar p |
|---|---|---|---|
| Kev-4B: direct → ToT | 58.2 → 59.8% | 36 / 30 | 0.54 |
| Kev-9B: direct → ToT | 62.3 → 61.8% | 26 / 28 | 0.89 |
| Direct: Kev-4B → Kev-9B | 58.2 → 62.3% | 46 / 30 | 0.08 |
| Jev: direct → ToT, Kev-9B backbone writes | 81.5 → 82.0% | 16 / 14 | 0.86 |
| Jev: direct → ToT, Kev-4B backbone writes | 81.5 → 79.8% | 12 / 19 | 0.28 |
| Kev-4B direct → Qwen3.5-4B readout | 58.2 → 83.5% | 110 / 9 | < 0.0001 |
| Kev-9B direct → Qwen3.5-9B readout | 62.3 → 84.8% | 105 / 15 | < 0.0001 |
| Readout: 4B → 9B | 83.5 → 84.8% | 24 / 19 | 0.54 |
| Jev direct → Qwen3.5-9B readout | 81.5 → 84.8% | 38 / 25 | 0.13 |

Per dataset (each tree against its own decider's direct answer, 100 questions): Kev-4B ToT fixed / broke
9 / 9, 13 / 8, 5 / 5, 7 / 6; Kev-9B ToT 4 / 6, 6 / 7, 10 / 9, 6 / 5; Jev ToT (9B writer) 5 / 6, 3 / 3, 1 / 3,
5 / 1; Jev ToT (4B writer) 4 / 7, 2 / 5, 2 / 4, 4 / 3 (MuSR / CLadder / BBH / CRUXEval). None is significant.

Persona2Web with Kev-9B as the decider (all 149 tasks, Qwen-9B multiple-choice questions): slots 78.1 → 79.2%
(Kev answering, 10 / 7) and 78.1 → 79.2% (Jev answering, 12 / 9); websites 87.1 → 90.3% (6 / 2) and
87.1 → 88.7% (6 / 4). Not significant. Kev-9B's direct slot accuracy equals Kev-4B's (78.1%) by coincidence:
131 slot picks differ.

## Findings

1. **Tree of thought does not help Kev at either size.** Pooled over four benchmarks, Kev-4B +1.6 (p = 0.54) and
   Kev-9B −0.5 (p = 0.89). Fixes and breaks balance on every dataset. The earlier small gains (MuSR objects,
   CLadder on 500) do not show up as a general effect.
2. **A bigger Kev helps a little; reasoning helps a lot.** Kev-9B is +4.1 over Kev-4B pooled (p = 0.08; +4.8
   CLadder, +4.8 CRUXEval on the full sets, ~0 on MuSR and BBH). Letting the same-size Qwen reason and read out
   its own answer adds +22 to +25 points over Kev (p < 0.0001 at both sizes).
3. **The reasoning readout matches or beats Jev.** Pooled, Qwen3.5-9B with thinking scores 84.8% vs Jev's 81.5%
   (p = 0.13), driven by CRUXEval (98% vs 79%), where executing the code step by step is exactly what reasoning
   does. Jev stays ahead on MuSR (71% vs 67%) and level on CLadder and BBH.
4. **4B vs 9B reasoner barely differ** (83.5% vs 84.8%, p = 0.54). At this budget the gain comes from reasoning,
   not from size.
5. **Who writes the steps matters for Jev.** With Kev-4B's backbone writing, the tree costs Jev 1.7 points
   (consistent with the earlier −2.1 on MuSR and −4.0 on CLadder at full size). With Kev-9B's backbone it is
   neutral (+0.5) and slightly positive on CRUXEval (5 / 1) and CLadder rung 2. Better steps stop hurting a strong
   decider, but do not yet help it measurably.
6. **Kev's decision head is the bottleneck, not its size.** Kev-9B's own backbone writes better steps than
   Kev-4B's, yet Kev-9B gains nothing from them: consistent with the earlier finding that Kev's head largely
   ignores reasoning in its input.

**Caveats.** 100 questions per dataset gives ±9–10 points per arm per dataset; the pooled comparisons are the
reliable ones. CRUXEval distractors were written by Qwen 9B, the same family as the readout models, which could
make wrong options easier for Qwen to reject; CRUXEval is also public, so contamination of all models is possible.
Readout chains were cut at 1,536 tokens (only 48 of 100 CRUXEval questions had both 9B chains finish).

## Traces

Each line of `traces/<run>.jsonl` is one question: `{"id", "run", "events": [...]}`, events in order:
- `generate`: a step-writer call — prompt tail (story replaced by `<STORY>`), n, sampling, raw outputs, parsed steps, seconds
- `validate`: each proposed step — kept or not, and why (re-asks the final question, ungrounded name, repeat, verbatim example)
- `decide`: every decider call — state (story replaced by `<STORY>`), question, options, full probabilities, pick, seconds
- `readout`: the reasoner's full chains (untruncated), per-chain probabilities, whether thinking finished, token counts

Totals: 25 trace files; e.g. MuSR Jev ToT 4,122 decider calls, 631 generations, 1,892 step validations.

## Diagnosis: why Kev-4B's small tree-of-thought gains do not transfer to Kev-9B

`bench/diagnose_tot.py`. The kept path of every Kev tree run (400 questions = 100 per dataset) is held fixed, and only
the step answering and the final decision are re-run with a different model, so that the question source, the
step answers and the decider can be separated. 3,200 cell runs, 0 failed calls; every step answer is logged in
`results/bench/diagnose/cells.jsonl`.

| Steps written by | Steps answered by | Final decision by | Direct → with steps | Fixed / broke | p |
|---|---|---|---|---|---|
| Kev-4B's backbone | Kev-4B | Kev-4B | 58.2 → 59.8% (+1.6) | 34 / 28 | 0.53 |
| Kev-4B's backbone | Kev-9B | Kev-9B | 61.8 → 59.8% (−2.0) | 29 / 37 | 0.39 |
| Kev-9B's backbone | Kev-4B | Kev-4B | 58.2 → 61.0% (+2.8) | 38 / 27 | 0.22 |
| Kev-9B's backbone | Kev-9B | Kev-9B | 61.8 → 61.8% (0.0) | 27 / 27 | 1.0 |
| Kev-4B's backbone | **Jev** | Kev-4B | 58.2 → **64.8% (+6.6)** | 55 / 29 | **0.006** |
| Kev-4B's backbone | **Jev** | Kev-9B | 61.8 → 64.0% (+2.2) | 37 / 28 | 0.32 |
| Kev-9B's backbone | **Jev** | Kev-4B | 58.2 → **67.2% (+9.0)** | 57 / 21 | **< 0.001** |
| Kev-9B's backbone | **Jev** | Kev-9B | 61.8 → 65.8% (+4.0) | 40 / 24 | 0.06 |

The rows where each Kev answers and decides with its own writer's steps reproduce the original runs. Kev-9B direct
is 61.8% here vs 62.3% originally: 2 picks differ on repeat calls.

**1. The questions are not the bottleneck.** Kev-9B's backbone writes steps that are at least as useful as Kev-4B's:
with them Kev-4B gains +2.8 (vs +1.6 with its own backbone's steps), and with Jev answering them +9.0 (vs +6.6).
The two writers' kept steps look alike: similar length (16 vs 16 words), similar rate of near-copies of an example
step (18% each), and they almost never ask the same question for the same item (mean Jaccard 0.02).

**2. The step answers are the main bottleneck, at both sizes.** Replacing Kev's own step answers with Jev's turns
the tree from neutral into a significant gain for Kev-4B (+6.6, +9.0) and a near-significant one for Kev-9B (+4.0,
p = 0.06). The gain is largest on CRUXEval (+11 to +17: tracing a value through code) and CLadder (Kev-4B). Kev-9B is
not a better step answerer than Kev-4B: on the same steps, their answers agree with Jev's equally often (82–83% vs
81%). About one step in five is answered differently from Jev, and Kev-9B answers its steps more confidently
(median 0.91 vs 0.81), so a wrong step answer moves its decision as much as a right one: its own tree ends with
fixes and breaks equal (27 / 27).

**3. The decider is not ignoring the steps, but Kev-9B has less to fix.** The final decision moves about as much
with steps for both sizes (mean shift in the final distribution 0.23 vs 0.25; a branch flips the pick in 22% vs
25%). When Jev's last step answer names a different option from Kev's direct pick, Kev-9B switches to it 56% of the
time vs 50% for Kev-4B. But with the same Jev answers Kev-9B fixes 26% of its wrong answers vs 34% for Kev-4B.
Kev-9B's remaining errors are the harder ones:
- **Half of the 4B tree's fixes are questions Kev-9B already gets right directly** (17 of 34).
- **Kev-4B's CLadder gain is mostly a bias correction.** Kev-4B says "yes" on 35% of CLadder questions against 52%
  gold. Its tree raises this to 39%, and the gains are almost all on gold-"yes" questions (33 fixed / 12 broken;
  gold-"no" 17 / 19). Kev-9B is unbiased (48% yes), so this gain does not exist for it.
- **On MuSR object placements Kev-9B is worse on both counts** (34 questions, suggestive only): it answers the
  "initial location" step correctly less often (43% vs 54%) and follows that answer less (47% vs 79%).

**4. With good step answers both sizes converge.** Kev-4B and Kev-9B with Jev answering the 9B steps reach 67.2% and
65.8%. The tree's ceiling is set by step-answer quality, not by Kev's size; and both stay far below letting a model
reason and read out its own answer (84–85% on the same questions).

**Implication.** To make the tree help Kev, improve how the steps are answered, not how they are written: distil
a stronger answerer's step answers into Kev (arm C of the distillation proposal in `reasoning_findings.md`), or
answer the steps with a stronger model. Since the step answers already decide the outcome, the cheaper route is
the reasoning readout.
