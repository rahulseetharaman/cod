# MuSR with Kev — results

## Leaderboard

All rows use Kev-4B (`jaredpalmer/kev-4b`) as the decider. Every method's steps are written by Kev-4B's own
backbone (Qwen3.5-4B-Base, adapter off) and answered by Kev-4B's head, except the fixed-question rows, which use
one hand-written question. "Fixed / broke" counts questions a method gets right that direct gets wrong, and the
reverse; p is an exact McNemar test against direct. One direct baseline run is used for every row (the
standalone run; repeat direct calls differ on 2 of 747 questions).

**Full benchmark: 747 questions** (all 756 except the 9 in held-out example stories)

| # | Method | Murder (247) | Objects (253) | Teams (247) | **All (747)** | Fixed / broke | p |
|---|---|---|---|---|---|---|---|
| J1 | **Jev direct** (`jev-1.14.0`; first call of the Jev tree run) | **73.7%** | **62.5%** | **80.6%** | **72.2%** | — | — |
| J2 | Jev + tree of thought (steps from Kev-4B's backbone) | 73.7% | 58.9% | 78.1% | 70.1% | vs Jev direct: 27 / 42 | 0.09 |
| 1 | **Qwen3.5-4B reasons, then reads out its own answer** (2 thinking chains, averaged; arXiv 2610.03935) | **69.2%** | 51.8% | **73.3%** | **64.7%** | 123 / 56 | **< 0.0001** |
| 2 | Average of #1's and Kev-4B's probabilities | 62.3% | 49.8% | 72.1% | 61.3% | 91 / 49 | 0.0005 |
| 3 | Fixed question on objects ("where was it initially?"), Kev direct elsewhere | 56.7% | **57.7%** | 62.8% | 59.0% | 56 / 31 | 0.010 |
| 4 | Fixed question on objects ("where did {person} last see it?"), Kev direct elsewhere | 56.7% | 55.3% | 62.8% | 58.2% | 53 / 34 | 0.053 |
| 5 | Kev tree of thought, confidence selection | 55.9% | 57.3% | 61.1% | 58.1% | 73 / 55 | 0.13 |
| 6 | Kev tree of thought, information-gain selection | 57.1% | 48.2% | 63.2% | 56.1% | 27 / 24 | 0.78 |
| 7 | **Kev-4B direct (baseline)** | 56.7% | 47.8% | 62.8% | **55.7%** | — | — |
| 8 | Qwen3.5-4B-Base (Kev-4B's backbone, no adapter), readout without reasoning | 59.1% | 49.4% | 56.7% | 55.0% | 84 / 89 | 0.76 |
| 9 | Qwen3.5-4B, readout without reasoning | 55.1% | 50.2% | 52.2% | 52.5% | 89 / 113 | 0.11 |
| — | Random guessing | 50.0% | 28.1% | 33.3% | 37.1% | | |

Rows J1–J2 use cloud Jev as the decider (fixed / broke against Jev direct, not Kev). Rows 1, 2, 8 and 9 use a generative model's own answer readout instead of Kev's decision head (see the section
"Reasoning-to-readout" below). Rows 3–7 decide with Kev-4B's head; in rows 5–6 Kev-4B's backbone writes the steps.
Rows 3–4 combine two measured runs per question (the fixed-question run on object placements, the direct run
elsewhere). The fixed questions were tested only on object placements, where they fit the question type. Among Kev-decided rows only row 3
is significant overall, and all of its gain is on object placements.

**Pilot: first 50 questions per subset** (the only set the chain was run on)

| Method | Murder (50) | Objects (50) | Teams (50) | **All (150)** | Fixed / broke | p |
|---|---|---|---|---|---|---|
| Tree of thought, confidence selection | 60.0% | **58.0%** | **62.0%** | **60.0%** | 22 / 11 | 0.08 |
| Tree of thought, information-gain selection | 58.0% | 46.0% | 60.0% | 54.7% | 8 / 5 | 0.58 |
| **Kev-4B direct (baseline)** | 60.0% | 38.0% | 60.0% | 52.7% | — | — |
| Chain of decisions | 60.0% | 32.0% | 58.0% | 50.0% | 16 / 20 | 0.62 |

For reference, the MuSR paper reports GPT-4 with chain of thought at roughly 80 / 61 / 68 on the three subsets.
These figures are from memory and were not re-run or checked here.

**Benchmark:** MuSR (`TAUR-Lab/MuSR`), 756 multiple-choice questions over ~1,000-token narratives: murder
mysteries (250, 2 suspects), object placements (256, 2–5 locations), team allocation (250, 3 assignments).
Each answer requires combining several facts scattered through the story.

**Setup:** `musr/run_musr.py`. Kev reads the narrative as its state and chooses among the question's options
(System One `choice`), with no reasoning and no examples. Scored on exact accuracy.

## Kev-4B direct baseline

`jaredpalmer/kev-4b` on the Modal L40S endpoint, all 756 questions, 0 failed calls (53 s total).

| Subset | n | Kev-4B | 95% CI | Chance | Mean confidence |
|---|---|---|---|---|---|
| Murder mysteries | 250 | 57.2% | [51.0, 63.2] | 50.0% | 0.72 |
| Object placements | 256 | 47.7% | [41.6, 53.8] | 28.2% | 0.69 |
| Team allocation | 250 | 63.2% | [57.1, 68.9] | 33.3% | 0.58 |
| **All** | 756 | **56.0%** | [52.4, 59.5] | 37.1% | 0.66 |

- **Murder mysteries are barely above chance**, and Kev over-picks the second suspect (166 of 250 picks vs 125
  gold). Confidence does not track correctness (59% accurate above 0.8 confidence vs 49% below 0.6).
- **Object placements and team allocation are well above chance.** Team allocation has the most useful
  confidence: 87% accurate above 0.8, 58% below 0.6.
- **Reference points (from the MuSR paper, as recalled, not re-run):** GPT-4 with chain of thought scored about
  80 / 61 / 68 on the three subsets, and humans about 92–100. Kev-4B is close to GPT-4 on team allocation, well
  behind on object placements, and far behind on murder mysteries.
- **Headroom for reasoning** is largest on murder mysteries, which need the most multi-step inference
  (means, motive, opportunity), and on object placements (tracking who saw each move).

Raw results: `results/musr/kev4b_direct.jsonl`.

## Chain of decisions and tree of thought — Kev-4B pilot (first 50 questions per subset)

`musr/run_musr_chain.py`. One Kev model throughout: Kev-4B's backbone (Qwen3.5-4B-Base, adapter off, Modal
endpoint `kev_cot/gen_modal.py`) writes each step; Kev-4B's head answers it (story + earlier steps as state) and
makes the final choice with the path in view. Few-shot examples: chains written by Qwen 9B for the last 3
stories of each subset (held out), shown **with their stories**. Without the stories the 4B base copied example
steps verbatim, including names absent from the target story. Filters, all label-free: steps that re-ask the final
question are rejected; every capitalised name in a step must occur in the target story; verbatim example steps
are rejected. Chain: greedy, up to 3 steps (3 samples tried if the greedy step is rejected). Tree: 3 sampled
steps per depth, keep the branch with the highest Kev confidence on the final question, stop when confidence
stops rising. 0 failed calls.

| Subset | n (stories) | Direct | Chain | Chain fixed / broke | Tree | Tree fixed / broke |
|---|---|---|---|---|---|---|
| Murder mysteries | 50 (50) | 58.0% | 60.0% | 8 / 7 | 60.0% | 5 / 4 |
| Object placements | 50 (13) | 38.0% | 32.0% | 6 / 9 | **58.0%** | **14 / 4 (p = 0.03)** |
| Team allocation | 50 (50) | 60.0% | 58.0% | 2 / 3 | 62.0% | 3 / 2 |
| **All** | 150 | 52.0% | 50.0% | 16 / 19 | **60.0%** | 22 / 10 (p = 0.05) |

95% CIs, bootstrapped by story (object-placement questions share stories, 13 stories for 50 questions):
tree on object placements +20.0 [+4.0, +36.5]; tree overall +8.0 [+0.0, +15.8]; chain overall −2.0 [−9.1, +5.3].

**What the tree does on object placements.** It usually keeps a single step, "Where was the X initially located
before Y moved it?" (69 of 150 tree paths have one step). Kev answers it, then picks that location in 18 of the
19 changed decisions. MuSR's object-placement questions ask where a person would *look*. When that person did
not see the object being moved, the answer is where they last saw it, often the initial location, so this step acts
as a belief-tracking cue. It also explains the breaks: when the person did see the move (e.g.
`object_placements/18`), "initial location" is wrong. The confidence-based branch choice favours this step
because it names a single location.

**The chain does not help.** It writes 3 steps almost every time (149 of 150). In object placements the steps
follow the object's actual movements ("to which location did Danny move it?"), which is MuSR's built-in trap:
it confuses where the object is with where the person thinks it is.

**Caveats.** This is a pilot: 6 subset × method comparisons, so p = 0.03 on one of them is suggestive, not
established. The 50 object-placement questions come from only 13 stories. The tree uses up to 9 extra Kev
calls and 3 generations per question.

**Next:** run the tree on all object-placement questions (253 after hold-out) to confirm. A control that always
asks only "where was the object before it was moved?" would show whether the gain comes from the tree search or
from that one question.

## Object placements — full run and controls (all 253 questions, 64 stories)

All 256 object-placement questions minus the 3 held-out example stories' questions. Kev-4B throughout, paired
against Kev-4B direct on the same questions; 0 failed calls. CIs bootstrapped by story.

| Arm | What Kev sees before deciding | Accuracy | Fixed / broke | McNemar p | Δ [95% CI] |
|---|---|---|---|---|---|
| Direct | the story | 47.8% | — | — | — |
| Tree of thought | the best of 3 generated steps per depth (1.2 steps on average) | **57.3%** | 44 / 20 | 0.004 | +9.5 [+3.6, +15.4] |
| Control: "initial location" | one fixed step, *"Where was the {object} initially located before it was moved?"*, answered by Kev | **57.7%** | 56 / 31 | 0.010 | +9.9 [+3.2, +16.4] |
| Control: "last seen" | one fixed step, *"Where did {person} last see the {object}?"*, answered by Kev | 55.3% | 53 / 34 | 0.053 | +7.5 [+1.6, +13.0] |

Head to head on the same 253 questions: tree vs "initial location" 13 / 14 (only one arm right), tree vs
"last seen" 32 / 27, "last seen" vs "initial location" 24 / 30. None of these differ significantly.

**Findings**

1. **The gain is real but smaller than the pilot suggested.** On the 203 questions not in the pilot, the tree went
   50.2% → 57.1% (30 fixed / 16 broken). Over all 253 it is +9.5 points, significant even with clustering by story.
   The pilot's +20 was partly luck: its 50 questions came from 13 stories, and direct Kev did unusually badly on
   them (38% vs 48% overall).
2. **The search adds nothing beyond one question.** The tree's first kept step asks for the object's initial or
   earlier location in 204 of 253 questions. A fixed version of that single question, with no generation and no
   search, does just as well (57.7% vs 57.3%; 14 vs 13 questions where only one is right) at a fraction of the cost.
3. **The useful part is the question, not reasoning.** Kev's final pick equals its answer to the one step in
   about 89% of questions (224 / 253 and 227 / 253). The step works because it makes Kev name a specific earlier
   location, which is often where the person would look.
4. **Asking the "right" belief question did not do better.** "Where did {person} last see it?" is what MuSR's
   question really asks, yet Kev answered it correctly less often (133 vs 143 of 253 step answers matched the
   gold location) and the arm gained a little less. Kev-4B cannot reliably track what a particular person saw.
   It answers a question about the object's history better than one about a person's perspective.
5. **Implication for the decomposition idea.** On MuSR, as on Persona2Web, the benefit comes from asking Kev one
   well-chosen intermediate question that it can answer, not from multi-step chains (the chain hurt: 32% vs 38% in
   the pilot) or from search. The tree's value here is that it *found* that question automatically, choosing it by
   Kev's confidence.

## Full benchmark — Kev-4B direct vs tree of thought (747 questions)

All MuSR questions except the 9 belonging to the held-out example stories. The direct baseline is the same
across runs: the tree file's direct pick matches the standalone baseline run on 745 of 747 questions, and both
give 55.7%. 0 failed calls. CIs bootstrapped by story.

| Subset | n (stories) | Chance | Direct | Tree of thought | Fixed / broke | McNemar p | Δ [95% CI] | Steps / q |
|---|---|---|---|---|---|---|---|---|
| Murder mysteries | 247 (247) | 50.0% | 56.3% | 55.9% | 17 / 18 | 1.00 | −0.4 [−5.3, +4.0] | 2.3 |
| Object placements | 253 (64) | 28.1% | 47.8% | **57.3%** | 44 / 20 | 0.004 | **+9.5 [+3.6, +15.4]** | 1.2 |
| Team allocation | 247 (247) | 33.3% | 63.2% | 61.1% | 11 / 16 | 0.44 | −2.0 [−6.1, +2.0] | 1.8 |
| **All** | 747 (558) | 37.1% | **55.7%** | **58.1%** | 72 / 54 | 0.13 | +2.4 [−0.5, +5.4] | 1.8 |

- **Overall the tree is +2.4 points, not significant.** All of the gain comes from object placements, where a
  single fixed question does as well (see above). On murder mysteries and team allocation the tree is flat to
  slightly negative, confirming the pilots.
- **Murder mysteries stay near chance (56% vs 50%)** with or without the tree. The means / motive / opportunity
  steps are answered by the same Kev that cannot solve the mystery, so they do not add the missing inference.
- **Team allocation, Kev's strongest subset, loses a little** (not significant). A possible reason, not yet
  checked against the traces: steps about one person's skill may pull the decision away from the pairwise
  teamwork cues the answer also depends on.

## Tree of thought with information-gain selection (`tot_sep`, all 747 questions)

Same tree as above, but each candidate step is scored by its expected information gain about the final choice
under Kev's own model, instead of by Kev's confidence: I(A; C) = Σ_a q(a) · KL(p(C | path + answer a) ‖ p̄),
where q is Kev's distribution over the step's answers and p(C | …) is Kev's final distribution if the answer were
a. This score does not depend on which answer Kev gives, so confirming steps score ~0. The tree stops when no
branch gains more than 0.01 nats (fixed before any result was seen). 0 failed calls.

| Subset | n | Direct | Tree, confidence selection | Tree, information-gain selection | Info-gain fixed / broke | Questions with 0 steps |
|---|---|---|---|---|---|---|
| Murder mysteries | 247 | 56.3% | 55.9% | 57.1% | 6 / 4 (p = 0.75) | 218 |
| Object placements | 253 | 47.8% | **57.3%** | 48.2% | 20 / 19 (p = 1.0) | 151 |
| Team allocation | 247 | 63.2% | 61.1% | 63.2% | 0 / 0 | 241 |
| **All** | 747 | 55.7% | 58.1% | 56.1% | 26 / 23 (p = 0.78) | 610 |

**The fix removed confirmation and also removed the gain.**

1. **Kev's final decision barely depends on the step answers.** For most steps, Kev decides almost the same way
   whatever the answer is (e.g. 97.0% vs 96.6% vs 96.3% on the same suspect whether the step says Mackenzie, Ana or
   both were at the scene; median largest shift 0.06). So expected gain is near zero, and the tree adds no step on
   610 of 747 questions, falling back to the direct answer. On team allocation it never reasoned at all (241 of 247
   with no step, 0 changes).
2. **On object placements the useful step is one information gain cannot see.** The "initial location" steps that
   gave the earlier +9.5 were proposed 510 times but cleared the bar only 143 times (median gain 0.004). Kev is
   fairly sure of their answer (median 0.87), so under Kev's own model they carry little information. Yet writing
   Kev's *own* answer into the state flips its final pick in 180 of those 510 cases. The step helps by making Kev
   state a fact it does not use when deciding directly; its knowledge and its decision are inconsistent. Information
   gain assumes they are consistent, so it ranks the step low.
3. **What the two rules show together.** Confidence selection found the helpful step for the wrong reason: it
   names a single location, which makes Kev confident. Information-gain selection correctly rejects confirmation
   but also rejects the helpful step. Neither measures what actually helps: how much an explicit intermediate
   answer *changes* the decision compared with deciding directly. A rule that scores that change, e.g. the
   probability that stating Kev's own step answer changes its pick, would keep the object-placement gain. It
   would also reward any step that moves Kev, right or wrong, so it would need checking on held-out data.

**Conclusion for MuSR.** Neither selection rule makes Kev-4B's reasoning help on murder mysteries or team
allocation. The only reliable gain is the object-placement "initial location" question (+10), which a single
fixed question captures. Kev-4B does not combine intermediate answers into its decision: it mostly ignores them,
except when a step surfaces a fact it would otherwise not use.


## Reasoning-to-readout (insight from arXiv 2610.03935, all 747 questions)

The paper ("General Decision Models: Benchmarking and Insights Beyond Jev") reports that reasoning helps decision
tasks when the **same model that reasons also produces the answer**: after its chain it reads out p(label) at the
token following "The correct answer is (", restricted to the option labels, averaged over two sampled chains. It
then distils that readout into a one-pass decision model. `musr/run_readout.py`, endpoints from
`kev_cot/gen_modal.py` (`/readout`); Qwen3.5-4B (post-trained, thinking) as the reasoner, ≤ 1,536 thinking tokens
per chain, temperature 0.6; options rendered as (A), (B), …. 0 failed calls.

| Arm | Murder | Objects | Teams | All | vs Kev-4B: fixed / broke, p |
|---|---|---|---|---|---|
| Kev-4B direct | 56.7% | 47.8% | 62.8% | 55.7% | — |
| Qwen3.5-4B, no reasoning | 55.1% | 50.2% | 52.2% | 52.5% | 89 / 113, p = 0.11 |
| Qwen3.5-4B, 1 thinking chain (chain 1 / chain 2) | 67.2 / 66.4% | 51.0 / 53.0% | 71.3 / 71.3% | 63.1 / 63.5% | — |
| **Qwen3.5-4B, 2 thinking chains averaged** | **69.2%** | 51.8% | **73.3%** | **64.7%** | **123 / 56, p < 0.0001** |
| 2 chains averaged with Kev-4B | 62.3% | 49.8% | 72.1% | 61.3% | 91 / 49, p = 0.0005 |
| Qwen3.5-4B-Base (Kev's backbone), no reasoning | 59.1% | 49.4% | 56.7% | 55.0% | 84 / 89, p = 0.76 |

Story-clustered 95% CIs for 2 chains vs Kev-4B: murder +12.6 [+5.7, +19.4], objects +4.0 [−2.4, +10.2],
teams +10.5 [+5.3, +15.8], all **+9.0 [+5.6, +12.5]**.

1. **This is the first large, general gain on MuSR.** +9 points overall, and +12.6 on murder mysteries and +10.5 on
   team allocation, the two subsets where every Kev-based method failed.
2. **The gain comes from reasoning, not from a different model.** The same Qwen3.5-4B without reasoning scores
   52.5%, below Kev. Thinking adds 12 points. Kev's raw backbone without reasoning matches Kev (55.0% vs 55.7%).
3. **Two chains help a little.** Each single chain gets about 63%, and averaging the two gives 64.7%. The chains
   agree on 623 of 747 questions.
4. **Most chains were cut off and still worked.** Only 32 of 747 questions had both chains finish within 1,536
   tokens (71.9% accuracy). The other 664, where neither chain finished, were read out mid-reasoning and still
   scored 64.8%. A larger budget may help further.
5. **Averaging with Kev dilutes the gain** (61.3%). Kev is confidently wrong where the reasoner is right, so Kev's
   probabilities pull the average back.
6. **Objects remain the exception**: reasoning gives only +4 (not significant), less than the single fixed
   "initial location" question with Kev (+9.9). The reasoner falls for the same "where the object is vs. where
   the person thinks it is" trap.

**Why this works when feeding reasoning to Kev did not.** Here the model that reasons is the model that answers,
directly after its own chain, in the format it was trained on. Our Kev methods handed reasoning text to a decision
head trained only on state → decision, and it largely ignored it. The paper's next step makes the gain usable in
one pass: fine-tune Kev on the teacher's averaged readout distribution (self-distillation), so Kev never needs
the reasoning at inference. Here that would need training questions outside the evaluation set, e.g. a split by
story, or other decision datasets.

## Models compared, and calibration

| | Qwen3.5-4B (the reasoner above) | Kev-4B |
|---|---|---|
| Starts from | Qwen3.5-4B-Base | the same Qwen3.5-4B-Base |
| Further training | Qwen's post-training: instruction tuning and RL, with a thinking mode | LoRA (rank 16) + pointer decision head, trained on labelled decision data |
| How it answers | writes reasoning (thinking on, ~1,500 tokens per chain), then answers | one forward pass that scores the options; never generates text |
| Built for reasoning | yes | no: built to choose, with calibrated confidence |
| Calibration | nothing specific | temperature fitted on held-out decisions (2.41) |

Calibration on all 747 questions (ECE: 10 bins over top-choice confidence; Brier: over all options, lower is better):

| Arm | Accuracy | Mean confidence | ECE | Brier | Confidence > 0.9: n, accuracy |
|---|---|---|---|---|---|
| **Kev-4B direct** | 55.7% | 0.66 | **0.128** | 0.589 | 67, 70% |
| Qwen3.5-4B-Base, no reasoning | 55.0% | 0.72 | 0.166 | 0.610 | 127, 65% |
| Qwen3.5-4B, no reasoning | 52.5% | 0.72 | 0.198 | 0.638 | 156, 62% |
| Qwen3.5-4B, 2 thinking chains | **64.7%** | 0.87 | 0.225 | **0.585** | 457, 69% |

- **Kev is the best calibrated** (lowest ECE), as its training intends, but it is still overconfident on MuSR (0.66
  confidence vs 55.7% accuracy). Its temperature was fitted on everyday decisions, not puzzles.
- **The reasoner is the most accurate and the least calibrated** (0.87 confidence vs 64.7% accuracy). Its Brier
  score is still slightly better than Kev's, because its accuracy outweighs its overconfidence.
- Calibration and accuracy are separate properties. The paper's distillation aims to combine them: train Kev on
  the reasoner's averaged readout, with a term keeping it close to its original output, then refit the temperature.

## Kev-4B + tree of thought vs reasoning-to-readout

| | Murder | Objects | Teams | **All** |
|---|---|---|---|---|
| Kev-4B direct | 56.7% | 47.8% | 62.8% | 55.7% |
| Kev-4B + tree of thought, confidence selection | 55.9% | **57.3%** | 61.1% | 58.1% |
| Kev-4B + tree of thought, information-gain selection | 57.1% | 48.2% | 63.2% | 56.1% |
| **Qwen3.5-4B reasoning → readout** | **69.2%** | 51.8% | **73.3%** | **64.7%** |

Head to head on the same questions (number each method gets right that the other gets wrong):

| Subset | Readout only vs confidence tree only | p | Readout only vs info-gain tree only | p |
|---|---|---|---|---|
| Murder | 55 vs 22 | 0.0002 | 55 vs 25 | 0.001 |
| Objects | 30 vs **44** | 0.13 | 40 vs 31 | 0.34 |
| Teams | 40 vs 10 | < 0.0001 | 35 vs 10 | 0.0002 |
| **All** | **125 vs 76** | **0.0007** | **130 vs 66** | **< 0.0001** |

**Why Kev's tree falls short:**

| | Kev + tree of thought | Reasoning → readout |
|---|---|---|
| Amount of reasoning | ~37 words per question (1–3 short multiple-choice steps on the kept path) | ~3,000 tokens per question (2 chains × ~1,500) |
| Who writes it | Kev's base backbone imitating 9B examples; never trained to reason | Qwen3.5-4B in thinking mode, trained to reason |
| Who answers each step | Kev in one pass: the same ability that fails on the final question | the reasoner, which works through the evidence, re-reads passages and checks itself |
| Step format | one option per step ("Who had the motive? A / B / unclear") | free text; can express "both had motive, only one had opportunity" |
| Who combines the steps | Kev's decision head, which mostly ignores them (median largest shift in its final probability across step answers: 0.06) | the same model, answering straight after its own reasoning |
| Path selection | Kev's confidence (rewards confirmation) or information gain (declines to reason on 610 of 747) | none: 2 chains averaged |

Every link in Kev's tree is limited by Kev itself. Its step answers name the murderer 60% of the time against 56%
directly, and its decision head barely uses them, so the tree cannot get past Kev's own ability. The readout brings in
an ability Kev lacks, a trained reasoner, and lets that reasoner give the answer.

**Objects are the exception.** Kev's confidence tree finds the "where was it initially?" cue, which fits how MuSR
builds these questions. The reasoner falls for the built-in trap of confusing where the object is with where the
person thinks it is. A single fixed question captures this gain (57.7%).

**Complementarity (estimate, not a measured run).** The methods are right on different questions (125 vs 76), so
picking by subset (readout on murder and teams, Kev + "initial location" on objects) would give
(171 + 146 + 181) / 747 ≈ **66.7%**. This is assembled from per-question results of separate runs, and choosing the
method by subset uses knowledge of the benchmark. The general route is distillation: train Kev on the reasoner's
answer probabilities so it gets the gain in one pass.


## Jev as the decider in the tree of thought (all 747 questions)

Same confidence-selection tree as above: Kev-4B's backbone (Qwen3.5-4B-Base) writes 3 candidate steps per depth
with the same Qwen-9B example chains, but cloud Jev (`jev-1.14.0`) answers each step and makes the final choice,
and branches are kept by Jev's confidence. Jev's direct answer is the first call of the same run. 0 failed calls.

| | Murder | Objects | Teams | **All** |
|---|---|---|---|---|
| Kev-4B direct | 56.7% | 47.8% | 62.8% | 55.7% |
| Kev-4B + tree of thought | 55.9% | 57.3% | 61.1% | 58.1% |
| Qwen3.5-4B thinking → readout | 69.2% | 51.8% | 73.3% | 64.7% |
| **Jev direct** | **73.7%** | **62.5%** | **80.6%** | **72.2%** |
| Jev + tree of thought | 73.7% | 58.9% | 78.1% | 70.1% |

Jev tree vs Jev direct, story-clustered 95% CI: murder 14 / 14 [−4.5, +4.0]; objects 11 / 20 (p = 0.15)
[−7.7, +0.4]; teams 2 / 8 (p = 0.11) [−4.9, +0.0]; **all 27 / 42 (p = 0.09) [−4.2, +0.1]**; 1.6 steps per question.

1. **Jev is the strongest method on MuSR (72.2%)**, ahead of the 4B reasoning readout (64.7%; 107 questions only
   Jev gets right vs 51 only the readout gets right, p < 0.0001).
2. **The tree does not help Jev and leans negative (−2.1).** Even on objects, where the "initial location" step
   helped Kev by +9.5, it costs Jev 3.6 points (not significant). Jev already handles these questions well; why the steps hurt it
   has not been checked against the traces.
3. **Same pattern as CLadder (`cladder/RESULTS.md`) and Persona2Web:** steps written by a small model help a weak
   decider at best a little and hurt a strong one. The large gains come only when a model reasons and then gives
   the answer itself, and Jev in one pass beats a 4B model that reasons.
