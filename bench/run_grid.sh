#!/usr/bin/env bash
# Runs the full grid for bench/run_bench.py in three phases. Logs: /tmp/grid/<run>.log. Resumable: rerun to continue.
# Needs ~/.config/kev/bench_env.sh (endpoint URLs; keys read at runtime).
set -u
cd "$(dirname "$0")/.."
source ~/.config/kev/bench_env.sh
mkdir -p /tmp/grid
R="python3 bench/run_bench.py run"

go() {  # go <log-name> <args...>
  local name=$1; shift
  ( $R "$@" > /tmp/grid/$name.log 2>&1; echo "EXIT $?" >> /tmp/grid/$name.log ) &
}

# ── Phase A: needs nothing new ──
go musr_direct_kev9b      --dataset musr    --arm direct  --decider kev9b --workers 8
go cladder_direct_kev9b   --dataset cladder --arm direct  --decider kev9b --workers 8
go bbh_direct_kev9b       --dataset bbh     --arm direct  --decider kev9b --workers 8
go bbh_direct_kev4b       --dataset bbh     --arm direct  --decider kev4b --workers 8
go musr_readout_q9b       --dataset musr    --arm readout --teacher q9b   --workers 4
go cladder_readout_q9b    --dataset cladder --arm readout --teacher q9b   --workers 4
go bbh_readout_q9b        --dataset bbh     --arm readout --teacher q9b   --workers 4
go bbh_readout_q4b        --dataset bbh     --arm readout --teacher q4b   --workers 8
go musr_tot_w9b_kev9b     --dataset musr    --arm tot --writer 9b --decider kev9b --workers 3
go cladder_tot_w9b_kev9b  --dataset cladder --arm tot --writer 9b --decider kev9b --workers 3
go musr_tot_w9b_jev       --dataset musr    --arm tot --writer 9b --decider jev   --workers 3
go cladder_tot_w9b_jev    --dataset cladder --arm tot --writer 9b --decider jev   --workers 3
( DECIDER_BASE_URL=$KEV9B_URL ANSWERER_BASE_URL=$KEV9B_URL browser_env/bin/python3 p2w_qbank_eval.py --arms choiceq \
    --concurrency 4 --out p2w_qbank_kev9b_full_choiceq.json > /tmp/grid/p2w_kev9b.log 2>&1;
  DECIDER_BASE_URL=$KEV9B_URL browser_env/bin/python3 p2w_qbank_eval.py --arms choiceq \
    --concurrency 4 --out p2w_qbank_kev9b_jevans_full_choiceq.json > /tmp/grid/p2w_kev9b_jevans.log 2>&1;
  echo "EXIT $?" >> /tmp/grid/p2w_kev9b_jevans.log ) &

# ── Phase B: BBH trees, once the BBH example chains exist ──
(
  until [ -f /tmp/crux_ex.log ] || grep -q DONE /tmp/crux_ex.log 2>/dev/null; do sleep 30; done   # bbh examples finished
  go bbh_tot_w4b_kev4b    --dataset bbh --arm tot --writer 4b --decider kev4b --workers 4
  go bbh_tot_w4b_jev      --dataset bbh --arm tot --writer 4b --decider jev   --workers 4
  go bbh_tot_w9b_kev9b    --dataset bbh --arm tot --writer 9b --decider kev9b --workers 3
  go bbh_tot_w9b_jev      --dataset bbh --arm tot --writer 9b --decider jev   --workers 3
  wait
) &

# ── Phase C: CRUXEval, once distractors and example chains exist ──
(
  until grep -q DONE /tmp/crux_ex.log 2>/dev/null; do sleep 30; done
  go crux_direct_kev4b    --dataset crux --arm direct  --decider kev4b --workers 8
  go crux_direct_kev9b    --dataset crux --arm direct  --decider kev9b --workers 8
  go crux_readout_q4b     --dataset crux --arm readout --teacher q4b   --workers 6
  go crux_readout_q9b     --dataset crux --arm readout --teacher q9b   --workers 4
  go crux_tot_w4b_kev4b   --dataset crux --arm tot --writer 4b --decider kev4b --workers 4
  go crux_tot_w4b_jev     --dataset crux --arm tot --writer 4b --decider jev   --workers 4
  go crux_tot_w9b_kev9b   --dataset crux --arm tot --writer 9b --decider kev9b --workers 3
  go crux_tot_w9b_jev     --dataset crux --arm tot --writer 9b --decider jev   --workers 3
  wait
) &

wait
echo "GRID DONE $(date)" > /tmp/grid/ALL_DONE
