"""Temporary GPU test driver for docs/examples/07_resolution/00_map_target_resolution.py
(OSEM comparison; not part of the docs, delete after use).

Runs variants of the example one after the other (each in its own process),
stops starting new runs after BUDGET_H hours, and writes per run
gpu_test_results_osem/<name>/log.txt and fig<i>.png, and a summary.txt.

usage:  python gpu_tests_osem.py [budget_hours]
"""

import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
EX_DIR = os.path.join(ROOT, "docs", "examples", "07_resolution")
EXAMPLE = os.path.join(EX_DIR, "00_map_target_resolution.py")
BUDGET_H = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
OUT = os.path.join(ROOT, "gpu_test_results_osem")

# in order of priority; values replace the assignments in section 0
RUNS = [
    # 1. body, OSEM with 3 epochs ("3 iterations x 20 subsets"): less converged
    ("body_osem3", {"clinical_epochs": "3"}),
    # 2. brain scanner, OSEM 10 epochs
    ("brain_osem10", {"scanner": '"brain"'}),
    # 3. body, non-TOF data, OSEM 10 epochs
    ("body_nontof_osem10", {"tof_ps": "0.0"}),
    # 4. brain, OSEM 3 epochs
    ("brain_osem3", {"scanner": '"brain"', "clinical_epochs": "3"}),
    # 5. body, non-TOF, OSEM 3 epochs
    ("body_nontof_osem3", {"tof_ps": "0.0", "clinical_epochs": "3"}),
]

WRAPPER = r"""
import os, sys, runpy, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: None
os.chdir({ex_dir!r})
sys.path.insert(0, {ex_dir!r})
t = time.time()
try:
    runpy.run_path({script!r}, run_name="__main__")
finally:
    for i in plt.get_fignums():
        plt.figure(i).savefig(os.path.join({out!r}, f"fig{{i}}.png"), dpi=100)
    print(f"RUN TIME {{(time.time() - t) / 60:.1f}} min", flush=True)
"""


def make_variant(src, overrides):
    for name, value in overrides.items():
        if name == "clinical_epochs":
            pattern = r"^clinical_epochs = iterations_for_device\((?:.|\n)*?\n\)$"
        else:
            pattern = rf"^{name} = .*$"
        src, n = re.subn(pattern, f"{name} = {value}", src, flags=re.M)
        assert n == 1, f"could not set {name}"
    return src


def main():
    os.makedirs(OUT, exist_ok=True)
    src = open(EXAMPLE).read()
    t0 = time.time()
    summary = []
    for name, overrides in RUNS:
        elapsed_h = (time.time() - t0) / 3600
        if elapsed_h > BUDGET_H:
            summary.append(f"{name}: SKIPPED (budget)")
            continue
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        script = os.path.join(EX_DIR, f"_variant_{name}.py")
        with open(script, "w") as f:
            f.write(make_variant(src, overrides))
        code = WRAPPER.format(ex_dir=EX_DIR, script=script, out=d)
        t = time.time()
        print(f"=== {name} {overrides} (elapsed {elapsed_h:.2f} h)", flush=True)
        with open(os.path.join(d, "log.txt"), "w") as log:
            ret = subprocess.run(
                [sys.executable, "-u", "-c", code], stdout=log, stderr=subprocess.STDOUT
            ).returncode
        os.remove(script)
        line = f"{name}: exit {ret}, {(time.time() - t) / 60:.1f} min, {overrides}"
        print(line, flush=True)
        summary.append(line)
        with open(os.path.join(OUT, "summary.txt"), "w") as f:
            f.write("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
