#!/usr/bin/env bash
# Second night (PR #217): in-plane direction factors + axial weight calibrated
# on the predicted FWHM, k^4 axial pairs (option 1), designed-spectrum FFT
# priors (option 2), ensemble noise.  In order of priority; every
# configuration in its own process.  Results: results2/<config>/
#
#   cd dev/resolution_tests && bash run_overnight2.sh 2>&1 | tee overnight2.log
#
# Rough GPU time: 12 rings ~0.5 h per configuration with 10 noise
# realisations; 24 rings ~5 h for the last configuration.
set -u
cd "$(dirname "$0")"
run () {
  local name=$1; shift
  echo "=== $(date '+%F %T') start $name: $*"
  python resolution_tests2.py --out "results2/$name" "$@" || echo "=== $name FAILED (exit $?)"
  echo "=== $(date '+%F %T') end $name"
  python summarize2.py results2/* > results2/summary.txt
}
# 1. all methods, 6 mm, 10 noise realisations
run r12_t6_e75 --num-rings 12 --target 6 --noise-reps 10
# 2. convergence: all methods with 300 evaluations, the FFT priors also with 1000
run r12_t6_e300 --num-rings 12 --target 6 --num-evals 300
run r12_t6_e1000 --num-rings 12 --target 6 --num-evals 1000 --methods dir_k4_a1 fft_cubic fft_gauss
# 3. other targets
run r12_t4_e75 --num-rings 12 --target 4 --noise-reps 10
run r12_t8_e75 --num-rings 12 --target 8 --noise-reps 10
# 4. long scanner (96 mm), fewer methods and realisations
run r24_t6_e75 --num-rings 24 --target 6 --noise-reps 3 --methods osem scalar dir_fwhm dir_k4_a1 fft_cubic fft_gauss
echo "=== all done; summary in results2/summary.txt"
