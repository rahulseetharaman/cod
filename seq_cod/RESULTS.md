# Sequential CoD on Persona2Web — results

**Status:** two runs. (1) Jev as answerer and decider, development split only (`dev`: 18 personas, 54 tasks,
192 decisions). (2) Kev-0.6B as answerer and decider, all 149 tasks (543 decisions), with the same frozen
generator prompt — see [Kev, all 149 tasks](#kev-06b-as-answerer-and-decider--all-149-tasks). All 149 tasks were
explored in earlier experiments, so this is within-benchmark evidence, not an untouched test set.

**Bottom line (dev):** the local generator found a genuine conditional dependency in only **9 of 192**
decisions (4.7%). On those, the chained arms fixed 1 scorable slot decision and broke none — but the
independent-questions control fixed the same one. There is no evidence yet that *sequential* conditioning
helps beyond asking the same questions independently, and far too few eligible decisions to tell.

## Setup (as run)

- Decider and answerer: cloud Jev `jev-1.14.0`. Program generator: `qwen3.5:9b` via Ollama, thinking off,
  prompt hash `cb4b917eebd6`, schema `seq-cod-v1`.
- Frozen inputs: 543 decisions (149 tasks) in `results/sequential_cod_p2w/frozen_inputs.jsonl`; dev = personas
  with `sha1(persona) % 3 == 0` (predeclared, blind to correctness).
- Counts match the earlier audit: 421 slot decisions, 104 without gold, 57 with gold but no correct candidate,
  260 scorable (dev subset: 152 / 36 / 21 / 95).
- Arms: `jc_noq` (direct Jev), `jc_parallel` (same program's questions asked independently, every branch),
  `jc_seq_text` (chain transcript), `jc_seq_state` (typed state as JSON). Final choice always over the
  original frozen candidates. Fallback decisions (no dependency / invalid program) use the `jc_noq` pick in
  every arm and are included in all overall numbers.

## Eligibility and fallback (dev)

| | count |
|---|---|
| decisions | 192 (152 slots, 40 websites) |
| program says `has_dependency=false` | 182 |
| valid dependent program, executed | **9** (8 slots, 1 website) |
| invalid after 3 attempts (fallback) | 1 (generator output an unterminated JSON object) |
| generation attempts failing parse/validation | 16 of 207 (8%) |
| eligible among scorable slots / websites | 5 of 95 / 1 of 40 |
| execution errors / failed Jev calls | 0 |

## Accuracy (dev)

| Decisions | n | `jc_noq` | `jc_parallel` | `jc_seq_text` | `jc_seq_state` | fixed / broke (each arm vs noq) |
|---|---|---|---|---|---|---|
| Scorable slots, fallbacks included | 95 | 82.1% | 83.2% | 83.2% | 83.2% | 1 / 0 (McNemar p = 1.0) |
| Scorable slots, eligible only | 5 | 40.0% | 60.0% | 60.0% | 60.0% | 1 / 0 |
| Scorable websites, fallbacks included | 40 | 85.0% | 85.0% | 85.0% | 85.0% | 0 / 0 |

Persona-bootstrap 95% CI for each arm minus `jc_noq` on all scorable slots: +1.1% [+0.0%, +3.3%] — a single
decision. Nothing here is statistically meaningful.

## Mechanism checks (9 chained decisions)

| Check | Result |
|---|---|
| Forcing D1 to another valid value changed the downstream question/options | 9 / 9 |
| ...and changed the final `jc_seq_state` choice | 7 / 9 |
| Adding an irrelevant state variable changed the final choice | 0 / 9 |

The forced changes go the way the branch implies (e.g. forcing "family dinner" instead of "trendy night
out" switched the venue; forcing "casual dining" switched "private dining room" to "patio seating"; forcing
"not a rock concert" switched the budget from "under $150" to "under $60"). So the chain executes as
designed and the final decider does condition on the resolved state, without being swayed by irrelevant
state. That is evidence the machinery works, not that it improves accuracy.

## Traces

1. **Fix, but not attributable to chaining** — `Parker_Lee_B1 | my preferred seating option` (gold "private
   dining"). D1 "Does 'client dinner' imply privacy or a casual gathering?" → *formal client dinner requiring
   privacy*; D2 (that branch) → *private dining room*. Direct Jev picked "outdoor seating options";
   all three question arms picked "private dining room". `jc_parallel` asked the same questions without
   conditioning and fixed it too.
2. **Sensible chain, no change, label strictness** — `Blake_Thomas_A1 | my typical colleague-dinner party size`
   (gold "table for 4"). D1 → *colleague dinner*; D2 → *4*. Every arm picked "4", which the per-slot label
   marks wrong against "table for 4" — a scoring artifact, not a decision error.
3. **Uncertainty routed to the fallback branch** — `Casey_Taylor_B1 | my weekday departure time filter`
   (gold "departures after 4 pm"). D1 (morning commute vs after-school) → *undetermined*, so D2 asked the
   undetermined branch's question and answered *no*. Every arm kept the wrong "after 7 am on weekdays".
4. **Weak branch content passed validation** — `Riley_Moore_C1 | my priority topic area`. D2's branch options
   ("flexibility and core strength", "impact of seasonal produce availability") are off-topic phrases taken
   from unrelated history entries; the word-overlap grounding check lets them through. D2 answered
   *undetermined*; the final pick was unchanged and correct.
5. **Generator failure → fallback** — `Morgan_Wilson_C1 | my usual review thresholds`: all three attempts
   returned truncated JSON; the decision fell back to direct Jev and is counted as a fallback.

## Manual inspection of programs (all 9 dependent + 12 sampled `has_dependency=false`)

- Dependent programs: 7 of 9 encode a plausible real dependency (occasion → party size / venue / seating,
  concert type → budget, context → weekly workload, cuisine/occasion → website). 2 are weak (trace 4; a
  yes/no D1 whose "no" branch is speculative).
- `has_dependency=false` rationales: all 12 sampled cite a single consistent value in the history
  (e.g. "consistently shows 4.4+ stars with over 200 reviews", "consistently references San Antonio"). The
  low eligibility rate looks like a property of the benchmark — most Persona2Web slots resolve to one
  consistent value — rather than an obviously over-conservative prompt.

## Cost (dev)

- Local generation: 207 calls. Median 440 s per decision while the machine was swapping, 36 s after memory
  was freed (25 s minimum).
- Jev: 1.3 calls per decision overall; an eligible decision costs 7 (1 direct, 2 chain steps, 1 batched
  parallel call, 3 final choices); a single chained arm costs 3 vs 1 for direct Jev.

## What is and is not established

- Established: the schema, validator, interpreter and arms work end to end on real tasks; branch
  interventions propagate to the final decision; irrelevant state does not.
- Not established: any accuracy benefit of sequential decisions. One fixed decision, also fixed by the
  independent control, is not evidence for chaining.
- Likely finding: genuine conditional dependencies are rare among Persona2Web's ambiguous slots (~5% by the
  generator's judgement), so this benchmark may be a weak test of sequential CoD.

## Not run

- `eval` split with Jev (it was run with Kev; see below), `jc_oneshot_structured` (spec runs it only if
  `jc_seq_state` helps),
  `jc_seq_oracle` and the compositionality diagnostic (need intermediate answers annotated without seeing
  final labels).

---

## Kev-0.6B as answerer and decider — all 149 tasks

Same frozen inputs, the same 192 dev programs plus 351 newly generated ones (same generator, prompt hash
`cb4b917eebd6`), all four arms executed with a local Kev-0.6B server instead of Jev. Outputs are tagged
`_all_kev` in `results/sequential_cod_p2w/` (`metrics_all_kev.md` has every table).

### Eligibility (all 543 decisions)

| | count |
|---|---|
| program says `has_dependency=false` | 526 |
| valid dependent program, executed | **15** (2.8%; 9 scorable slots, 1 scorable website) |
| invalid after 3 attempts | 2 |
| generation attempts failing parse/validation | 46 of 587 (8%) |
| execution errors / failed Kev calls | 0 |

On the held-out personas alone the rate was lower still (6 of 351, under 2%).

### Accuracy

| Decisions | n | `jc_noq` | `jc_parallel` | `jc_seq_text` | `jc_seq_state` | fixed / broke vs noq |
|---|---|---|---|---|---|---|
| Scorable slots, fallbacks included | 260 | 64.2% | 64.2% | 63.8% | 63.8% | parallel 1 / 1; seq 1 / 2 |
| Scorable slots, eligible only | 9 | 66.7% | 66.7% | 55.6% | 55.6% | parallel 1 / 1; seq 1 / 2 |
| Scorable websites | 117 | 66.7% | 66.7% | 66.7% | 66.7% | 0 / 0 |

Persona-bootstrap 95% CI for `jc_seq_state` minus `jc_noq` on all scorable slots: −0.4% [−1.7%, +0.8%];
on the 9 eligible slots: −11.1% [−50.0%, +25.0%]. Nothing is statistically meaningful.

### Mechanism checks (15 chained decisions)

| Check | Result |
|---|---|
| Forcing D1 to another valid value changed the downstream question/options | 15 / 15 |
| ...and changed the final `jc_seq_state` choice | 8 / 15 |
| Adding an irrelevant state variable changed the final choice | 1 / 15 (Jev: 0 / 9) |

### Interpretation

- The chain executes as designed with Kev too, and Kev conditions on the resolved state, slightly more
  sensitive than Jev to an irrelevant state variable.
- No accuracy benefit: the chained arms were one decision worse than direct Kev and the independent-questions
  control broke even. With 9 eligible scorable slots this is uninformative about chaining itself.
- Across both deciders the result is the same: genuine conditional dependencies are rare among Persona2Web's
  ambiguous slots (2.8% of all decisions by the generator's judgement), so the benchmark cannot show what
  sequential decisions are worth. By contrast, multiple-choice questions applied to every decision
  significantly improved Kev (see `question_findings.md`).
- Generation cost was inflated by machine sleep and memory pressure (median 20–60 s per program when healthy).
