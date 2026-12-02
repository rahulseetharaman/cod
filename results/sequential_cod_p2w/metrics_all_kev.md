# Sequential CoD — split `all`, run `kev`

- tasks: 149, personas: 50
- slot decisions: 421 (no gold: 104; gold but no correct candidate: 57; scorable: 260)
- website decisions: 122 (scorable: 117)

## Eligibility and fallback
- program status: {'no_dependency': 526, 'invalid': 2, 'dependency': 15}
- dependency-eligible and executed: 15 / 543; fallback to jc_noq: 528 (execution errors: 0)
- generator attempts: 587 for 543 decisions; attempts failing parse/validation: 46 (8%)
- eligible among scorable slots: 9 / 260; among scorable websites: 1 / 117

### Slots — all scorable (fallbacks included) (n=260)

| Arm | Accuracy | Fixed | Broke | Unchanged ✓ | Unchanged ✗ | McNemar p | Δ vs noq [95% CI, by persona] |
|---|---|---|---|---|---|---|---|
| jc_noq | 64.2% | — | — | — | — | — | — |
| jc_parallel | 64.2% | 1 | 1 | 166 | 92 | 1.00 | +0.0% [-1.2%, +1.1%] |
| jc_seq_text | 63.8% | 1 | 2 | 165 | 92 | 1.00 | -0.4% [-1.7%, +0.8%] |
| jc_seq_state | 63.8% | 1 | 2 | 165 | 92 | 1.00 | -0.4% [-1.7%, +0.8%] |

### Slots — dependency-eligible only (n=9)

| Arm | Accuracy | Fixed | Broke | Unchanged ✓ | Unchanged ✗ | McNemar p | Δ vs noq [95% CI, by persona] |
|---|---|---|---|---|---|---|---|
| jc_noq | 66.7% | — | — | — | — | — | — |
| jc_parallel | 66.7% | 1 | 1 | 5 | 2 | 1.00 | +0.0% [-33.3%, +30.0%] |
| jc_seq_text | 55.6% | 1 | 2 | 4 | 2 | 1.00 | -11.1% [-50.0%, +25.0%] |
| jc_seq_state | 55.6% | 1 | 2 | 4 | 2 | 1.00 | -11.1% [-50.0%, +25.0%] |

### Websites — all scorable (fallbacks included) (n=117)

| Arm | Accuracy | Fixed | Broke | Unchanged ✓ | Unchanged ✗ | McNemar p | Δ vs noq [95% CI, by persona] |
|---|---|---|---|---|---|---|---|
| jc_noq | 66.7% | — | — | — | — | — | — |
| jc_parallel | 66.7% | 0 | 0 | 78 | 39 | 1.00 | +0.0% [+0.0%, +0.0%] |
| jc_seq_text | 66.7% | 0 | 0 | 78 | 39 | 1.00 | +0.0% [+0.0%, +0.0%] |
| jc_seq_state | 66.7% | 0 | 0 | 78 | 39 | 1.00 | +0.0% [+0.0%, +0.0%] |

## By decision type and depth (eligible, scorable slots)

| Group | n | noq | parallel | seq_text | seq_state |
|---|---|---|---|---|---|
| depth=2 | 9 | 67% | 67% | 56% | 56% |
| type=category_conditioned | 6 | 83% | 83% | 83% | 83% |
| type=condition_limit | 2 | 50% | 50% | 0% | 0% |
| type=context_conditioned | 1 | 0% | 0% | 0% | 0% |

## Cost
- local LLM: 587 generation calls, 2940.5 min total (324.9 s per decision)
- Jev calls: 633 total; per decision 1.2 (jc_noq alone: 1)
- eligible decision, Jev calls by arm: noq 1; seq_text/seq_state 2.0 chain calls (shared) + 1 final each; parallel 1.0 batched calls (4.2 questions) + 1 final

## Diagnostics: branch intervention and irrelevant state
- forced D1 to another valid value in 15 chained decisions
- downstream question/options changed: 15 / 15
- final seq_state choice changed after forcing D1: 8 / 15
- final seq_state choice changed after adding an irrelevant state variable: 1 / 15
