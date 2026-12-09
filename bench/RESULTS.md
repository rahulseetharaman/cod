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

## Better tree search: information gain, backtracking, ensembling (100 questions per dataset)

`run_tot_ig`, `run_tot_bt`, `run_tot_ens` in `musr/run_musr_chain.py`; arms `tot_ig`, `tot_bt`, `tot_ens` in
`bench/run_bench.py`. Same step writers (each Kev's own backbone), examples and 100-question subsets as above.
24 runs, 0 failed calls, $36 of Modal GPU (billing report, Dec 7–8). All settings were fixed before any result was seen.

Shared changes from the greedy confidence tree:
- **Step score = expected decision change (EDC):** for each proposed step, the decider's final distribution is
  computed for every possible answer; EDC = Σ_a q_T(a) · TVD(p(C | path + a), p(C | path)), with the decider's
  step-answer distribution q tempered (T = 2) so an overconfident step answer does not zero the score.
- **No forced first step:** a step is kept only if EDC ≥ 0.05; otherwise the direct answer stands.
- **New filter:** steps that re-ask the final question in other words ("what is the final return value of
  f(…)?") are rejected. The greedy tree had kept such steps on 61 of 100 CRUXEval questions for Kev-4B, but they
  were net neutral there (6 fixed / 5 broken; reverting them to direct changes its score 59.8% → 59.5%), so the filter
  alone does not explain the gains below.

| Variant | Search | Answer |
|---|---|---|
| Information gain | greedy, keep the highest-EDC step, ≤ 3 steps | decider's answer with the path (also logged: a hedged answer averaging over the last step's possible answers) |
| Backtracking | depth-first, steps tried by EDC; a step the decider cannot answer reliably ("unclear" or p < 0.5) is a dead end → try the next step, else go back up; ≤ 5 writer calls | the first path that ends without a dead end, else direct |
| Ensemble | every informative first step (≤ 3) starts its own path, each extended greedily by EDC | average of the paths' final distributions (also logged: majority vote) |

| Decider | Method | MuSR | CLadder | BBH | CRUXEval | **Pooled (400)** | vs direct: fixed / broke | p |
|---|---|---|---|---|---|---|---|---|
| Kev-4B | direct | 52.0% | 61.0% | 64.0% | 56.0% | 58.2% | — | — |
| Kev-4B | greedy confidence tree | 52.0% | 66.0% | 64.0% | 57.0% | 59.8% | 36 / 30 | 0.54 |
| Kev-4B | **information gain** | 57.0% | 68.0% | 65.0% | 65.0% | **63.7%** | 57 / 35 | **0.028** |
| Kev-4B | **backtracking** | 53.0% | 67.0% | 66.0% | 68.0% | **63.5%** | 45 / 24 | **0.015** |
| Kev-4B | **ensemble** | 57.0% | 68.0% | 64.0% | 64.0% | **63.2%** | 48 / 28 | **0.029** |
| Kev-9B | direct | 52.0% | 68.0% | 65.0% | 64.0% | 62.3% | — | — |
| Kev-9B | greedy confidence tree | 50.0% | 67.0% | 65.0% | 65.0% | 61.8% | 26 / 28 | 0.89 |
| Kev-9B | information gain | 54.0% | 65.0% | 65.0% | 70.0% | 63.5% | 39 / 34 | 0.64 |
| Kev-9B | **backtracking** | 60.0% | 71.0% | 67.0% | 65.0% | **65.8%** | 36 / 22 | 0.087 |
| Kev-9B | **ensemble** | 55.0% | 71.0% | 68.0% | 69.0% | **65.8%** | 49 / 35 | 0.16 |

Alternative answers (pooled): information gain, hedged answer: Kev-4B 63.2% (56 / 36, p = 0.047), Kev-9B 63.2%
(39 / 35); ensemble, majority vote: Kev-4B 62.0%, Kev-9B 64.5%. Averaging the paths beats voting for both sizes.

How often each variant reasoned (400 questions):

| | Steps / question | Questions with no step (direct answer) | Picks changed | Search behaviour |
|---|---|---|---|---|
| Kev-4B greedy | 2.07 | 17 | 91 | — |
| Kev-4B info gain | 2.05 | 59 | 116 | — |
| Kev-4B backtracking | 1.45 | 142 | 86 | 2.3 writer calls / q, 298 dead ends, 161 backtracks |
| Kev-4B ensemble | 1.94 | 74 | 93 | paths per question: 0: 74, 1: 75, 2: 90, 3: 161 |
| Kev-9B greedy | 1.99 | 16 | 71 | — |
| Kev-9B info gain | 2.05 | 73 | 92 | — |
| Kev-9B backtracking | 1.75 | 110 | 74 | 2.4 writer calls / q, 183 dead ends, 76 backtracks |
| Kev-9B ensemble | 2.08 | 71 | 103 | paths per question: 0: 71, 1: 75, 2: 108, 3: 146 |

Per dataset fixed / broke against direct (MuSR, CLadder, BBH, CRUXEval): Kev-4B information gain 13/8, 16/9, 10/9,
18/9; backtracking 12/11, 11/5, 4/2, 18/6; ensemble 12/7, 16/9, 8/8, 12/4. Kev-9B information gain 11/9, 5/8, 11/11,
12/6; backtracking 13/5, 8/5, 8/6, 7/6; ensemble 13/10, 11/8, 14/11, 11/6.

**Findings**

1. **The search rule was part of the problem.** All three variants beat the greedy confidence tree for both sizes.
   For Kev-4B each is significant on its own (+5.0 to +5.5, p = 0.015–0.029), against +1.6 for the greedy tree.
   For Kev-9B, backtracking and the ensemble reach +3.5 (p = 0.09 and 0.16), against −0.5 for the greedy tree.
2. **The common ingredient is not trusting every step.** All three variants can decline to reason when no step is
   informative (59–142 of 400 questions end with no step, against 16–17 for the greedy tree), and none rewards
   confirmation. Backtracking also drops steps Kev cannot answer reliably (183–298 dead ends), and the ensemble
   averages over several paths, so one wrong step answer counts for less. All three work around the bottleneck the
   diagnosis found, wrong step answers, instead of trusting them.
3. **Backtracking is the most consistent across sizes** (+5.3 Kev-4B, +3.5 Kev-9B) and the cheapest (2.3–2.4
   writer calls per question, against about 7 for the ensemble). For Kev-9B its gains are on MuSR (13 / 5) and
   CLadder (8 / 5), where Kev-9B has no answer lean to correct, so this is not the bias correction behind the
   greedy tree's 4B gain.
4. **Part of Kev-4B's gain is still bias correction.** Kev-4B's lean towards option A on CRUXEval (mismatch with
   the gold distribution 0.15) drops to 0.05 with information gain and 0.07 with the ensemble. Backtracking's CRUXEval
   gain (18 / 6) is not explained this way: the lean only moves 0.15 → 0.13.
5. **Still far from reasoning-to-readout.** The best Kev tree (65.8% for Kev-9B) remains about 19 points below
   Qwen3.5-9B reasoning and reading out its own answer (84.8%) on the same questions.

**Where the gain comes from: skipping vs better steps.** A question is *skipped* when the tree ends with no step kept, so the reported answer is Kev's direct answer, with nothing added to its input. The questions a variant skips are mostly ones Kev already
gets right (direct accuracy 67–85%, confidence 0.67–0.88) and the ones it reasons on are its uncertain ones (direct
accuracy 53–58%, confidence 0.61–0.68), so the score routes reasoning to where it can help. Why questions were
skipped: no step reached EDC ≥ 0.05 (48–60 per run); for backtracking, every informative step was a dead end (79
for Kev-4B, 35 for Kev-9B); all proposals filtered out (11–18). But skipping itself is worth little: on the skipped
questions the old greedy tree was only net −5 to 0. Most of the gain is better reasoning on the questions where the
variants do reason. Net fixes on those same questions (fixed − broke):

| | Old greedy tree on the skipped questions | Old greedy tree on the reasoned-on questions | New variant on the reasoned-on questions |
|---|---|---|---|
| Kev-4B info gain | −1 | +7 | **+22** |
| Kev-4B backtracking | −5 | +11 | **+21** |
| Kev-4B ensemble | −2 | +8 | **+21** |
| Kev-9B info gain | −1 | −1 | +5 |
| Kev-9B backtracking | −2 | 0 | **+14** |
| Kev-9B ensemble | 0 | −2 | **+14** |

So finding 2 should be read mainly as "pick informative steps and do not trust unreliable answers"; declining to
reason is a minor part.

**When exactly a question is skipped.** For each proposed step the decider's final distribution is computed for
every possible step answer; the step's score (EDC) is how far those distributions move from the current one,
weighted by the decider's (tempered) probability of each step answer. A question is skipped when:
- information gain and ensemble: none of the first 3 proposals scores EDC ≥ 0.05, or all 3 are filtered out;
- backtracking: the same, or every step with EDC ≥ 0.05 was a dead end (the decider answered it "unclear" or with
  p < 0.5), so the search backed out to the root.

Neither rule looks at the confidence of the final answer. But when Kev is already sure, no step answer moves it,
so skipping concentrates on confident questions. Skip rate by Kev's direct confidence (400 questions):

| | conf < 0.5 | 0.5–0.7 | 0.7–0.9 | 0.9–1.0 |
|---|---|---|---|---|
| Kev-4B info gain | 5% (5/97) | 5% (7/142) | 16% (18/113) | **60%** (29/48) |
| Kev-4B backtracking | 34% (33/97) | 27% (38/142) | 36% (41/113) | **62%** (30/48) |
| Kev-4B ensemble | 6% (6/97) | 13% (18/142) | 19% (21/113) | **60%** (29/48) |
| Kev-9B info gain | 5% (3/61) | 6% (7/117) | 14% (19/134) | **50%** (44/88) |
| Kev-9B backtracking | 16% (10/61) | 16% (19/117) | 23% (31/134) | **57%** (50/88) |
| Kev-9B ensemble | 3% (2/61) | 5% (6/117) | 13% (18/134) | **51%** (45/88) |

Backtracking also skips many low-confidence questions through its dead-end exit: its dead ends have a median
step-answer confidence of 0.43 (Kev-4B, 298 dead ends, 76 answered "unclear") and 0.46 (Kev-9B, 183, 68 "unclear").
It is unsure about a sub-question, not about the final answer.

Skipped questions per run, by dataset and by reason:

| Decider | Variant | Skipped (of 400) | MuSR | CLadder | BBH | CRUXEval | No step with EDC ≥ 0.05 | All informative steps dead ends | All proposals filtered |
|---|---|---|---|---|---|---|---|---|---|
| Kev-4B | information gain | 59 (15%) | 15 | 17 | 17 | 10 | 48 | — | 11 |
| Kev-4B | backtracking | 142 (36%) | 20 | 47 | 45 | 30 | 51 | 79 | 12 |
| Kev-4B | ensemble | 74 (19%) | 19 | 24 | 19 | 12 | 60 | — | 14 |
| Kev-9B | information gain | 73 (18%) | 13 | 22 | 20 | 18 | 55 | — | 18 |
| Kev-9B | backtracking | 110 (28%) | 16 | 39 | 38 | 17 | 60 | 35 | 15 |
| Kev-9B | ensemble | 71 (18%) | 13 | 20 | 22 | 16 | 53 | — | 18 |
| Kev-4B / Kev-9B | old greedy tree | 17 / 16 (4%) | | | | | — | — | 17 / 16 |

**Caveats.** Six variant-vs-direct tests: with a Bonferroni correction (× 6) the Kev-4B results become
p ≈ 0.09–0.17, so individually they are suggestive. That three different searches agree, for both sizes, is
stronger evidence than any single p-value. 100 questions per dataset; the pooled numbers are the reliable ones.
