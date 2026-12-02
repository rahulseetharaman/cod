# Sequential CoD — split `dev`

- tasks: 54, personas: 18
- slot decisions: 152 (no gold: 36; gold but no correct candidate: 21; scorable: 95)
- website decisions: 40 (scorable: 40)

## Eligibility and fallback
- program status: {'no_dependency': 182, 'dependency': 9, 'invalid': 1}
- dependency-eligible and executed: 9 / 192; fallback to jc_noq: 183 (execution errors: 0)
- generator attempts: 207 for 192 decisions; attempts failing parse/validation: 16 (8%)
- eligible among scorable slots: 5 / 95; among scorable websites: 1 / 40

### Slots — all scorable (fallbacks included) (n=95)

| Arm | Accuracy | Fixed | Broke | Unchanged ✓ | Unchanged ✗ | McNemar p | Δ vs noq [95% CI, by persona] |
|---|---|---|---|---|---|---|---|
| jc_noq | 82.1% | — | — | — | — | — | — |
| jc_parallel | 83.2% | 1 | 0 | 78 | 16 | 1.00 | +1.1% [+0.0%, +3.3%] |
| jc_seq_text | 83.2% | 1 | 0 | 78 | 16 | 1.00 | +1.1% [+0.0%, +3.3%] |
| jc_seq_state | 83.2% | 1 | 0 | 78 | 16 | 1.00 | +1.1% [+0.0%, +3.3%] |

### Slots — dependency-eligible only (n=5)

| Arm | Accuracy | Fixed | Broke | Unchanged ✓ | Unchanged ✗ | McNemar p | Δ vs noq [95% CI, by persona] |
|---|---|---|---|---|---|---|---|
| jc_noq | 40.0% | — | — | — | — | — | — |
| jc_parallel | 60.0% | 1 | 0 | 2 | 2 | 1.00 | +20.0% [+0.0%, +75.0%] |
| jc_seq_text | 60.0% | 1 | 0 | 2 | 2 | 1.00 | +20.0% [+0.0%, +75.0%] |
| jc_seq_state | 60.0% | 1 | 0 | 2 | 2 | 1.00 | +20.0% [+0.0%, +75.0%] |

### Websites — all scorable (fallbacks included) (n=40)

| Arm | Accuracy | Fixed | Broke | Unchanged ✓ | Unchanged ✗ | McNemar p | Δ vs noq [95% CI, by persona] |
|---|---|---|---|---|---|---|---|
| jc_noq | 85.0% | — | — | — | — | — | — |
| jc_parallel | 85.0% | 0 | 0 | 34 | 6 | 1.00 | +0.0% [+0.0%, +0.0%] |
| jc_seq_text | 85.0% | 0 | 0 | 34 | 6 | 1.00 | +0.0% [+0.0%, +0.0%] |
| jc_seq_state | 85.0% | 0 | 0 | 34 | 6 | 1.00 | +0.0% [+0.0%, +0.0%] |

## By decision type and depth (eligible, scorable slots)

| Group | n | noq | parallel | seq_text | seq_state |
|---|---|---|---|---|---|
| depth=2 | 5 | 40% | 60% | 60% | 60% |
| type=category_conditioned | 3 | 67% | 67% | 67% | 67% |
| type=condition_limit | 1 | 0% | 0% | 0% | 0% |
| type=context_conditioned | 1 | 0% | 100% | 100% | 100% |

## Cost
- local LLM: 207 generation calls, 1788.7 min total (559.0 s per decision)
- Jev calls: 246 total; per decision 1.3 (jc_noq alone: 1)
- eligible decision, Jev calls by arm: noq 1; seq_text/seq_state 2.0 chain calls (shared) + 1 final each; parallel 1.0 batched calls (4.0 questions) + 1 final

## Diagnostics: branch intervention and irrelevant state
- forced D1 to another valid value in 9 chained decisions
- downstream question/options changed: 9 / 9
- final seq_state choice changed after forcing D1: 7 / 9
- final seq_state choice changed after adding an irrelevant state variable: 0 / 9
