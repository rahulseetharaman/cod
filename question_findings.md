# Clarification questions before decisions — findings

**Question:** if a decision model is given yes/no (or multiple-choice) clarification questions answered from
the user's history before it decides, does it decide better?

**Short answer:** not for Jev, but yes for a weaker decider. Across every question format, generator, and
selection rule tested, adding questions never beat letting Jev decide without them; at full scale (149 tasks)
they made Jev's slot decisions measurably worse. With the small local Kev-0.6B as the decider,
multiple-choice questions significantly improved both slot and website decisions — most when Jev answered
them — but only when a capable model (Qwen 9B) wrote them; text from 0.6B models did not help. With Kev-4B,
which already decides almost as well as Jev, the same questions no longer helped: the gain shrinks as the
decider gets stronger.

---

## Setup

- **Benchmark:** Persona2Web, 149 tasks. Each level-1 task has vague phrases ("my usual budget", "my area")
  whose true values are given in the level-3 version of the task.
- **Decisions per task:** the website, plus one value per vague phrase ("slot"). 421 slot decisions in total.
- **Candidates:** for each slot, gpt-4o-mini proposes up to 5 values copied from the user's history
  (15 entries retrieved with MiniLM). Website candidates are the sites in the retrieved history.
- **Decider:** Jev (`jev-1.14.0`) `Choice` over the candidates.
- **Answerer:** Jev answers each question from the same 15 history entries (`Noul` for yes/no,
  `Choice` for multiple choice).
- **Control:** `jc_noq`, the same Jev decider with no questions.
- **Metric:** share of slot decisions where Jev picks a correct candidate. Each slot is judged only against
  its own ground-truth value, and only slots whose candidate pool contains a correct value count
  (260 of 421 at full scale). Plan-level preference accuracy (GPT-4o judge) is also reported.
- **Offline only:** no browser runs; these measure decision quality, not task success.

Code: `p2w_qbank_eval.py` (pipeline and all arms), `question_bank.json` (hand-written bank),
`p2w_qbank_analyze.py` (per-question informativeness), `p2w_qbank_rescore.py` (per-slot re-scoring),
`oracle_cod/` (oracle experiment).

---

## Results

### Full runs — all 149 tasks (260 scored slot decisions)

| Arm | Slot decisions correct | Slots fixed / broke vs no questions | Websites fixed / broke |
|---|---|---|---|
| **No questions (`jc_noq`)** | **85.4%** | — | — |
| Bank yes/no questions (`jc_q`) | 81.5% | 4 / 14 (sign test p = 0.03) | 3 / 15 |
| Qwen multiple-choice questions (`jc_choiceq`) | 81.9% | 4 / 13 (p = 0.05) | 2 / 4 (p = 0.69) |

Run-to-run noise of the control: 5 of 260 picks change between identical runs (~2%), so these effects are
real.

### Pilots — 20 tasks (37 scored slot decisions)

| Arm | How questions were made | No questions | With questions | Fixed / broke |
|---|---|---|---|---|
| Bank yes/no | `question_bank.json` templates, full Q/A text in the prompt | 86.5% | 86.5% | — |
| Comparisons + requirement checks | "is A better supported than B", both orders; "meets k of n requirements" | 86.5% | 75.7% | — |
| Generated yes/no | gpt-4o-mini, up to 6 per decision | 86.5% | 81.1% | 1 / 3 |
| Generated, confident answers only | keep the 3–5 most confidently answered | 86.5% | 78.4% | — |
| Generated yes/no | qwen3.5:9b (Ollama), first prompt | 83.8% | 75.7% | 1 / 4 |
| Generated yes/no | qwen3.5:9b, prompt built from oracle question types | 86.5% | 78.4% | 0 / 3 |
| Multiple choice | qwen3.5:9b, 3–5 per decision | 83.8% | 81.1% | 1 / 2 |
| Mixed yes/no + multiple choice | qwen3.5:9b | 83.8% | 81.1% | 1 / 2 |
| Answers only, no decider call | argmax of hypothesis-question scores | ~86% | 54–70% | — |

The 83.8% vs 86.5% control values differ by one decision (Jev is slightly non-deterministic).

### Oracle experiment — 24 decisions

12 decisions Jev got wrong and 12 it got right, shuffled. 3–5 questions per decision were written by hand
(by Claude) **blind to the answer and to Jev's result**, from the same 15 history entries, each with a
verified answer citing entries.

| Condition | Result |
|---|---|
| Oracle questions, Jev answers them (Oracle-Q) | fixed 1, broke 0 |
| Oracle questions, verified answers given (Oracle-QA) | fixed 1, broke 0 (identical to Oracle-Q) |
| Jev's answers vs verified answers | **99% agree** (306 / 309) |

Of the 12 "errors", only 3 were genuine decision errors once scored per slot; the rest were scoring
artifacts or cases where the history does not support the ground truth.

### Kev-0.6B as the decider — all 149 tasks (260 scored slot decisions)

Same tasks, frozen candidates, questions, and per-slot scoring as the Jev runs; only the decider changes to
Kev-0.6B (the smallest Kev, served locally), and the questions are answered either by Kev or by cloud Jev.
Kev without questions is right on 63.5–63.8% of scorable slot decisions (Jev: ~85%).

| Answerer | Questions | Slots: no questions → with | Slots fixed / broke | Websites fixed / broke |
|---|---|---|---|---|
| Kev | bank yes/no | 63.5% → 60.8% | 12 / 19 (p = 0.28) | 5 / 27 |
| Jev | bank yes/no | 63.8% → 62.3% | 16 / 20 (p = 0.62) | 8 / 25 |
| Kev | Qwen multiple choice | 63.8% → **68.8%** | **22 / 9 (p = 0.03)** | 12 / 6 (p = 0.24) |
| Jev | Qwen multiple choice | 63.8% → **71.2%** | **26 / 7 (p = 0.001)** | **17 / 5 (p = 0.02)** |

The same questions with Jev deciding, for comparison: bank yes/no fixed 4 / broke 14 slots and 3 / 15
websites; Qwen multiple choice fixed 4 / broke 13 slots and 2 / 4 websites.

**Oracle questions with Kev** (19 decisions scorable per slot): fixed 1, broke 0 (68.4% → 73.7%). Kev's
answers agreed with the verified answers 77% of the time (Jev: 99%), yet giving Kev the verified answers
changed nothing — question quality, not answering, is again the limiting factor.

### Small models helping Kev — all 543 decisions (260 scorable slots, 117 scorable websites)

Can a model as small as Kev's own backbone do the thinking? Kev-0.6B is Qwen3-0.6B-Base + a LoRA adapter + a
pointer decision head. In each setup a 0.6B model writes text, then Kev's head chooses among the original
candidates with that text added; paired against Kev deciding directly on the same frozen inputs.

| Who writes | What it writes | Slots: Kev direct → with | Slots fixed / broke | Websites: Kev direct → with | Websites fixed / broke |
|---|---|---|---|---|---|
| Kev's own backbone (Qwen3-0.6B-Base, adapter off) | free-form step-by-step reasoning | 64.2% → 68.5% | 29 / 18 (p = 0.14) | 66.7% → **56.4%** | 12 / 24 (p = 0.07) |
| Qwen3-0.6B (instruction-tuned) | 2–4 multiple-choice sub-questions; Kev answers them | 64.2% → 62.7% | 3 / 7 (p = 0.34) | 66.7% → 67.5% | 6 / 5 (p = 1.0) |
| *for reference:* Qwen 9B | multiple-choice questions; Kev answers | 63.8% → 68.8% | 22 / 9 (p = 0.03) | — | 12 / 6 |
| *for reference:* Qwen 9B | multiple-choice questions; Jev answers | 63.8% → 71.2% | 26 / 7 (p = 0.001) | — | 17 / 5 (p = 0.02) |

Persona-bootstrap 95% CIs: reasoning, slots +4.2 [−1.1, +9.5] and websites −10.3 [−19.7, −0.8];
sub-questions, slots −1.5 [−3.9, +0.8] and websites +0.9 [−4.7, +6.1].

**Chain of thought.** The reasoning changed Kev's pick in 265 of 543 decisions. An audit of the first 36
traces found that when the reasoning ends with "So the best option is X", Kev picks X 20 of 21 times, but
those conclusions were right less often than Kev alone (11/18 vs 14/18). Failure types: invented
justifications for the wrong website ("ticketcenter has seating information", "OpenTable" for a hotel task),
repetition loops under greedy decoding, recitations of the history with no conclusion, details copied from
the prompt's worked example, and choosing the most-mentioned entity. No trace invented numbers. Using the
reasoning only when Kev is unsure (top probability < 0.6, fixed before seeing results) removes the website
damage (5 / 5) but shrinks the slot gain to +2.3 (22 / 16, p = 0.42).

**Question decomposition.** With Kev's base backbone as the question writer, sub-questions were generic or
off-topic ("has anyone recommended chino shorts?"), largely caused by a repetition penalty that in Hugging
Face also penalises prompt tokens (removing it made questions on-topic), and limited by a 0.6B base model's
inability to tell what separates the candidates. The instruction-tuned Qwen3-0.6B followed the format but
usually restated the final decision with the candidates as options; those were filtered, leaving no usable
sub-question in 347 of 543 decisions, so picks changed in only 61.

### Kev-4B as the decider — all 149 tasks (260 scorable slots, 124 scorable websites)

Same frozen candidates and the same cached Qwen 9B multiple-choice questions as the Kev-0.6B runs; only the
decider changes to `jaredpalmer/kev-4b` (Qwen3.5-4B-Base + LoRA + pointer head), served on a Modal L40S.
Both runs completed all 149 tasks with zero failed calls. Scored with `kev_cot/paired_qbank.py`, which
reproduces the Kev-0.6B numbers above exactly.

| Decider | Answerer | Slots: no questions → with | Slots fixed / broke | Websites: no questions → with | Websites fixed / broke |
|---|---|---|---|---|---|
| Kev-0.6B | Kev-0.6B | 63.8% → 68.8% | **22 / 9 (p = 0.03)** | 69.4% → 74.2% | 12 / 6 (p = 0.24) |
| Kev-0.6B | Jev | 63.8% → 71.2% | **26 / 7 (p = 0.001)** | 68.5% → 78.2% | **17 / 5 (p = 0.02)** |
| Kev-4B | Kev-4B | 78.1% → 76.5% | 9 / 13 (p = 0.52) | 82.3% → 82.3% | 9 / 9 (p = 1.0) |
| Kev-4B | Jev | 78.1% → 78.5% | 12 / 11 (p = 1.0) | 82.3% → 85.5% | 11 / 7 (p = 0.48) |
| *Jev (reference)* | Jev | 85.4% → 81.9% | 4 / 13 (p = 0.05) | — | 2 / 4 |

Persona-bootstrap 95% CIs for Kev-4B: Kev answering, slots −1.5 [−5.3, +2.3] and websites +0.0 [−6.5, +7.3];
Jev answering, slots +0.4 [−4.1, +5.0] and websites +3.2 [−4.1, +10.7].

Going from 0.6B to 4B lifts direct slot accuracy by 14 points (63.8% → 78.1%) and websites by 13
(69.4% → 82.3%), which is more than the questions ever added to Kev-0.6B. With the larger decider the
questions change about as many decisions (18–23 per category) but fix and break them in roughly equal
numbers.

### Chain of decisions and tree of thought — Kev-0.6B vs Kev-4B

One Kev model does everything: its own backbone (adapter off) writes each decision step after seeing the
previous answers, shown 3 example chains written by Qwen 9B (other personas only); Kev's head answers each
step and makes the final choice over the original candidates. Tree of thought samples 3 alternative next steps
at each depth and keeps the branch Kev is most confident about (beam 1, up to 3 steps). Backbones:
Qwen3-0.6B-Base (local) and Qwen3.5-4B-Base (Modal endpoint `kev_cot/gen_modal.py`); deciders served as above.
Code: `kev_cot/run_chain.py --mode chain|tot [--tag _4b]`; results in `results/kev_chain*/`, `results/kev_tot*/`.

| Model | Method | Decisions | Slots: direct → method | Slots fixed / broke | Websites: direct → method | Websites fixed / broke |
|---|---|---|---|---|---|---|
| Kev-0.6B | chain | all 543 | Δ −0.4 | 8 / 9 | Δ +6.0 | 11 / 4 (p = 0.12) |
| Kev-4B | chain | all 543 | 78.1% → 76.5% | 7 / 11 (p = 0.48) | 81.2% → 80.3% | 4 / 5 (p = 1.0) |
| Kev-0.6B | chain | dev 192 | 65.3% → 62.1% | — | 62.5% → 70.0% | — |
| Kev-4B | chain | dev 192 | 75.8% → 73.7% | 4 / 6 | 77.5% → 80.0% | 2 / 1 |
| Kev-0.6B | tree | dev 192 | 65.3% → 69.5% | 6 / 2 | 62.5% → 67.5% | 3 / 1 |
| Kev-4B | tree | dev 192 | 75.8% → 75.8% | 5 / 5 (p = 1.0) | 77.5% → 72.5% | 0 / 2 (p = 0.5) |

(Websites here: 117 scorable over all decisions, 40 on dev.) Nothing is significant at either size. The 4B
backbone writes clearly better steps than the 0.6B one — on-topic, history-grounded, rarely restating the
candidates — but Kev-4B changes its pick less often (116 of 543 for the chain) and the changes cancel out.
At 0.6B the tree leaned positive on dev (+4.2 slots, +5.0 websites); at 4B it is flat on slots and slightly
negative on websites. Like the 9B questions, self-generated decision chains stop helping once the decider is
strong.

### Why reasoning does not help Kev-4B — trace analysis (chain, all 543 decisions)

1. **No new information.** Every step is written by Kev's backbone and answered by Kev's head from the same 15
   history entries Kev already decides from. A chain reorganises that evidence but cannot add to it. This
   matches the earlier results: Jev's answers helped Kev-0.6B more than Kev's own (+7.4 vs +5.0 on slots)
   because they carried something Kev had not extracted, while Jev gained nothing from its own answers.
2. **Most remaining errors are not reasoning errors.** Kev-4B is wrong on 79 of 377 scorable decisions, and
   only 11 of those 79 were fixed by the chain. Many errors are near-equivalent wordings judged strictly ("a
   group of 4" → "4" counted as broken; two phrasings of the same San Diego commute), or cases where the
   history does not support the gold value (the earlier oracle audit found only 3 genuine decision errors in
   12). Picks moving between near-equivalent candidates fix and break about equally (7 / 11).
3. **Steps rarely target what separates the candidates.** Most are generic confirmations ("Does the user's
   history show a consistent pattern of …?" → "Yes"). 118 of the 427 multi-step chains repeat the same
   question (greedy decoding loops; the tree removes duplicates, the chain does not), and 120 of 1,320
   step answers are "unclear". A step that actually separates the top two candidates (e.g. "under $50 for
   tops and $70 for leggings" vs "under $70") is rare; that case was one of the real fixes.
4. **Changes land on coin-flip decisions.** The chain changed Kev's pick in 116 of 543 decisions, mostly where
   Kev's direct confidence was already ~0.4–0.5 (mean top probability 0.48 when wrong vs 0.59 when right).
   There, any extra text tips the pick either way, often on surface cues such as a site or brand named in a
   step. Kev's head was trained on history → decision, not history + reasoning, so the reasoning text is
   out-of-distribution input it reacts to superficially (at 0.6B it copied a stated conclusion 20 of 21 times).
5. **Why 0.6B gained a little and 4B does not.** The small model struggled to pull the relevant fact out of 15
   history entries; an explicit question pointing at it helped. Kev-4B already does that, so the structure is
   redundant.

**What would more likely help:** information the decider has not seen (the live page during browsing, a
stronger answerer, or the user); steps generated only for low-confidence decisions and aimed at the top two
candidates; merging near-duplicate candidates and fixing labels, where much of the remaining error is; and,
to make Kev use reasoning rather than react to it, training the head on reasoning-augmented states.

---

## Findings

1. **No question format beats deciding without questions.** Yes/no questions hurt both slot and website
   decisions; multiple-choice questions no longer hurt website decisions but still hurt slot decisions.

2. **The answers carry no new information.** The same model answers from the same evidence the decider
   already reads. Answers favoured the option the decider already picked 66% of the time; otherwise they
   add framing noise.

3. **Jev answers well; the questions are the weak link.** With well-posed questions Jev's answers match
   verified ones 99% of the time, and handing it verified answers changes nothing. Hand-written questions
   broke no correct decisions; generated questions broke 2–5 per 37.

4. **How generated questions go wrong:**
   - **Yes-bias:** Jev answers yes to ~67% of yes/no questions (13% no), so whatever a question names tends
     to be confirmed.
   - **Non-discriminative questions:** ~30% of bank questions get the same answer for every option;
     "has the user ever…" questions are yes for everything.
   - **Leading, wording, and off-topic questions:** e.g. "is the area defined by proximity to the campus
     rather than the city?", "does the user write 'near' before landmarks?", seating questions while
     deciding a city.
   - **Detail over correctness:** many breaks swap a correct general value for a more detailed one the
     history emphasises ("Charlotte" → "near the UNC Charlotte campus", "same-day delivery" →
     "same-day service in San Francisco").

5. **Multiple choice is the best format tested.** Forcing a choice among named alternatives removes the
   yes-bias and left website decisions intact (2 fixed / 4 broken vs 3 / 15 for yes/no). It does not stop
   slot breaks driven by the history favouring a more detailed value.

6. **Selecting by answer confidence does not help.** A confident answer is not an informative one; keeping
   only the most confident answers changed one decision, for the worse.

7. **There is little headroom for questions with Jev.** Without questions Jev is right on 85% of scorable
   slot decisions; the remaining limit is the candidate pool (the correct value is missing for 57 slots,
   capping plan-level preference accuracy at ~76%).

8. **Questions help a weak decider.** The same multiple-choice questions that hurt Jev improved Kev-0.6B by
   5–7 points on slots (22–26 fixed vs 7–9 broken). Whether questions help depends on how much room the
   decider has, not only on the questions.

9. **Answers help when they carry information the decider lacks.** Jev's answers helped Kev more than Kev's
   own (+7.4 vs +5.0 points on slots), and only Jev-answered questions significantly improved Kev's website
   decisions. This is the flip side of finding 2: Jev gains nothing from its own answers, but a much smaller
   decider gains from Jev's.

10. **Format matters as much as answer quality.** Yes/no questions hurt website decisions for both deciders
    (25–27 broken vs 5–8 fixed with Kev), even when Jev answers them; multiple choice does not.

11. **Who writes the questions matters most for a weak decider.** Questions from Qwen 9B significantly
    improved Kev; text written by 0.6B models did not. Kev's own backbone reasoning was a noisy override
    (slots +4.2, not significant; websites −10.3), and an instruction-tuned 0.6B mostly restated the decision.

12. **A stated conclusion becomes the decision.** Kev's head follows an explicit "so the best option is X" in
    its input almost always (20 of 21 audited traces), so a weaker reasoner's conclusion replaces Kev's own
    judgment. Text that informs without concluding is safer.

13. **The benefit shrinks with decider strength.** The same 9B multiple-choice questions gave Kev-0.6B +5 to
    +7 points on slots but Kev-4B −1.5 to +0.4 (not significant), and Jev −3.5. Kev-4B's baseline (78%) is
    close to Jev's (85%), so there is little left for questions answered from the same history to fix. Only
    Jev-answered questions on websites still lean positive for Kev-4B (+3.2, not significant).

14. **Kev's own reasoning does not help at 4B either.** A chain of decisions and a tree of thought written by
    Kev-4B's own backbone were neutral to slightly negative (chain −1.5 slots / −0.9 websites on all decisions;
    tree 0.0 / −5.0 on dev), even though the steps themselves were much better than the 0.6B backbone's.

---

## Methodology notes

- **Per-slot scoring was essential.** The first scoring counted a candidate as correct if it matched *any*
  of the task's ground-truth preferences, which made some slots unwinnable and penalised values the ground
  truth bundles ("3–5 hours/week over 4–6 weeks" covers both workload and course length). All numbers
  above use the corrected per-slot scoring; 104 of 421 slot decisions have no ground-truth value and are
  excluded.
- **Candidates must be frozen.** Regenerating candidates moved the control by 13 points between runs.
  Candidates, slots, and labels are cached in `p2w_qbank_cache.json`.
- **Local generator settings:** qwen3.5:9b via Ollama rejects JSON mode, and its thinking step made calls
  25–260 s; `reasoning_effort="none"` brings this to 2–10 s.
- **Failed calls must never become decisions.** The first Kev runs hit timeouts when the machine ran out of
  memory, and the pipeline silently picked the first option on a failed call, corrupting 196 decisions in one
  run. Calls now retry with longer timeouts; a task with any failed call is not saved and is rerun. All Kev
  numbers above have zero failed calls.
- **Configuration:** the decider and answerer are set independently (`DECIDER_BASE_URL`,
  `ANSWERER_BASE_URL`; unset = cloud Jev `jev-1.14.0`). Kev runs used `jaredpalmer/kev-0.6b` via
  `kev.serve` on port 8009.
- **Caveats:** offline, plan-level evaluation only; the oracle questions were written by a much stronger
  model than the generators, and two oracle cases had been seen earlier in the analysis. Kev-0.6B and
  Kev-4B were tested with the 9B questions; the Kev-only reasoning methods were tested with Kev-0.6B only.
- **Kev-4B serving:** `jaredpalmer/kev-4b` deployed with the Kev skill's `scripts/kev_modal.py` on an L40S,
  with bearer auth (`KEV_API_KEY`, read by `p2w_qbank_eval.py` and `kev_cot/` when set). The image needed
  `triton==3.7.1` and the Kev lockfile versions (`transformers==5.17.0`, `torch==2.8.0`) pinned; newer
  versions crash at startup.

---

## Recommendations

1. **Do not add pre-execution questions to a strong decider like Jev** on this benchmark.
2. **Do use multiple-choice questions with a weak or small decider**, ideally answered by a stronger model
   (Kev-0.6B deciding with Jev answering gained 7.4 points on slots). Not worth it from about Kev-4B up,
   where the decider is already near Jev and the gain disappears. Never use yes/no questions for website
   decisions.
3. **Use a capable model to write the questions.** Neither Kev's own 0.6B backbone (as a reasoner) nor an
   instruction-tuned 0.6B (as a question writer) helped; if a small model must reason, strip its final
   conclusion and only let it influence low-confidence decisions. To find the smallest workable writer, try
   mid-size instruction-tuned models (1.7B–4B).
4. **If continuing the idea, move questions into browsing**, answered from the live page — a source the
   decider has not seen — and use the multiple-choice format.
5. **Generate questions to separate the current top options** (expected information gain), chosen before
   looking at the evidence, rather than writing a fixed batch.
6. **Invest in candidate generation**, which now limits accuracy more than the decision does.
