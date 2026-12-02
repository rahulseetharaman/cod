# CLadder — results

**Benchmark:** CLadder (`causal-nlp/CLadder`, `full_v1.5_default.csv`, 10,112 questions). Each question
describes a small causal graph with given probabilities and asks a yes/no causal question at one of three rungs:
1 association, 2 intervention, 3 counterfactual. **Sample:** 500 questions drawn at random (seed 0): 171 rung 1,
145 rung 2, 184 rung 3; 52% "yes". Chance is 50%.

Code: `cladder/run_cladder.py` (reuses `musr/run_musr_chain.py` and `musr/run_readout.py`). 0 failed calls in
every run.

## Leaderboard (500 questions)

| # | Method | Rung 1 (171) | Rung 2 (145) | Rung 3 (184) | **All (500)** | vs Kev-4B direct: fixed / broke, p |
|---|---|---|---|---|---|---|
| 1 | **Jev direct** (`jev-1.14.0`) | 93.0% | 80.0% | **91.8%** | **88.8%** | 184 / 22, p < 0.0001 |
| 2 | Jev + tree of thought (steps from Kev-4B's backbone) | 90.6% | 71.7% | 89.7% | 84.8% | 161 / 19, p < 0.0001 |
| 3 | **Qwen3.5-4B thinking → readout** (2 chains averaged; arXiv 2610.03935) | **95.3%** | **82.1%** | 75.5% | 84.2% | 151 / 12, p < 0.0001 |
| 4 | Kev-4B + tree of thought | 63.2% | 57.2% | 59.8% | 60.2% | 51 / 32, p = 0.048 |
| 5 | **Kev-4B direct (baseline)** | 59.1% | 57.2% | 53.3% | **56.4%** | — |
| — | Chance | 50% | 50% | 50% | 50% | |

Arms:
- **Kev-4B direct:** Kev reads the scenario and chooses yes / no in one pass.
- **Qwen3.5-4B thinking → readout:** the post-trained Qwen3.5-4B reasons (≤ 1,536 thinking tokens), then p((A) yes)
  vs p((B) no) is read at the token after "The correct answer is ("; 2 sampled chains averaged.
- **Tree of thought (Kev or Jev deciding):** the confidence-selection tree from MuSR. Kev-4B's backbone
  (Qwen3.5-4B-Base, adapter off) proposes 3 steps per depth, shown 3 example chains Qwen 9B wrote for 9 held-out
  questions (3 per rung, outside the sample). The decider (Kev-4B or Jev) answers each step and makes the final
  choice; the branch with the highest decider confidence is kept.
- **Jev direct** comes from the same Jev run: its first call on each question is the direct decision.

## Tree of thought against its own decider's direct answer

| Decider | Rung 1 | Rung 2 | Rung 3 | All | Fixed / broke | p | Steps / q |
|---|---|---|---|---|---|---|---|
| Kev-4B | 60.2 → 63.2% | 55.9 → 57.2% | 53.3 → **59.8%** | 56.4 → **60.2%** | 50 / 31 | **0.045** | 2.3 |
| Jev | 93.0 → 90.6% | 80.0 → **71.7%** | 91.8 → 89.7% | 88.8 → **84.8%** | 12 / 32 | **0.004** | 1.7 |

(Kev's direct pick inside the tree run matches the standalone direct run on 496 of 500 questions.)

## By query type

| Query type | n | Kev-4B | Kev + tree | Readout | Jev | Jev + tree |
|---|---|---|---|---|---|---|
| marginal | 68 | 62% | 71% | **99%** | 94% | 94% |
| correlation | 93 | 54% | 55% | **92%** | 91% | 87% |
| exp_away | 10 | 90% | 90% | 100% | 100% | 100% |
| ate | 54 | 83% | 83% | 93% | **96%** | **96%** |
| backadj | 86 | 41% | 40% | **76%** | 69% | 56% |
| collider_bias | 5 | 60% | 80% | 80% | 100% | 80% |
| det-counterfactual | 69 | 42% | 52% | 72% | **91%** | 87% |
| ett | 67 | 54% | 57% | 76% | **91%** | 90% |
| nde | 11 | 64% | 73% | 82% | 91% | 91% |
| nie | 37 | 70% | 76% | 78% | **95%** | **95%** |

## Findings

1. **Kev-4B is barely above chance on causal inference (56.4%).** It also leans "no" (says yes 35% of the time,
   against 52% gold). CLadder needs arithmetic over the given probabilities and knowledge of causal rules, which a
   one-pass decision head does not do.
2. **Reasoning-to-readout gives the biggest jump: +27.8 points (84.2%).** It is near perfect on rung 1
   (marginal 99%, correlation 92%), where the answer is a short calculation, and weakest on rung 3
   counterfactuals (75.5%). Only 8 of 500 questions had both chains finish within 1,536 tokens; the readout
   mid-reasoning still works, but a larger budget may help rung 3.
3. **Kev's own tree of thought helps a little here (+3.8, p = 0.045)**, mainly on rung 3 (+6.5, 21 fixed / 9
   broken). This is the first benchmark where it helped Kev outside a single question type, but the gain is small
   next to the readout's +27.8, and with several comparisons it is borderline.
4. **Jev is the strongest decider (88.8%)**, ahead of the reasoning readout overall and far ahead on rung 3
   (91.8% vs 75.5%). The readout is ahead on rung 1 and 2 (95.3% vs 93.0%; 82.1% vs 80.0%).
5. **The tree of thought hurts Jev (−4.0, p = 0.004)**, worst on rung 2 (−8.3; backdoor adjustment 69% → 56%).
   The traces have not been inspected yet; a likely reason is that steps from a 4B base model frame the question
   wrongly and Jev follows them. This matches Persona2Web, where
   questions hurt Jev, and MuSR (see `musr/RESULTS.md`).
6. **Pattern across deciders:** the tree helps a weak decider a little and hurts a strong one. The large gain
   comes only when the reasoning model gives the answer itself.

Raw results: `results/cladder/{direct,think2,tot,tot_jev}.jsonl`; example chains `results/cladder/examples_9b.jsonl`.
