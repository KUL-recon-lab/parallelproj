#!/usr/bin/env bash
# Overnight tests for PR #217, in order of priority.  Every configuration runs
# in its own process: if one fails (e.g. out of GPU memory), the next one
# still runs.  Results: results/<config>/{results.json,arrays.npz,*.png,log.txt}
#
#   cd dev/resolution_tests && bash run_overnight.sh 2>&1 | tee overnight.log
#
# Rough GPU memory: one TOF sinogram is 0.7 GB (12 rings), 1.5 GB (18 rings),
# 2.7 GB (24 rings), 4.2 GB (30 rings); a run holds several of them.
set -u
cd "$(dirname "$0")"
run () {
  local name=$1; shift
  echo "=== $(date '+%F %T') start $name: $*"
  python resolution_tests.py --out "results/$name" "$@" || echo "=== $name FAILED (exit $?)"
  echo "=== $(date '+%F %T') end $name"
}
# 1. baseline: the example's scanner (44 mm), with the g_z sweep and noise
run r12_e75 --num-rings 12 --num-evals 75 --noisy
# 2. longer axial FOV: does the z calibration and measurement become reliable?
run r24_e75 --num-rings 24 --num-evals 75 --noisy
run r18_e75 --num-rings 18 --num-evals 75 --noisy
# 3. convergence check on the long scanner
run r24_e200 --num-rings 24 --num-evals 200 --gz-factors 0.25
# 4. if memory allows: even longer
run r30_e75 --num-rings 30 --num-evals 75 --gz-factors 0.25 0.5
python summarize.py results/* > results/summary.txt && echo "=== summary in results/summary.txt"
