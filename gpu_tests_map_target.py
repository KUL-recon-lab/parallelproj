"""Temporary GPU test driver for docs/examples/07_resolution/00_map_target_resolution.py
(not part of the docs; delete after use).

Runs variants of the example one after the other (each in its own process),
stops starting new runs after BUDGET_H hours, and writes per run:
  gpu_test_results/<name>/log.txt      (all printed output, incl. timings)
  gpu_test_results/<name>/fig<i>.png   (all figures)
and a summary gpu_test_results/summary.txt.

usage:  python gpu_tests_map_target.py [budget_hours] [run_set]
        run_set: "day" (default), "night", "dirs", "gain" or "kappa"; results in gpu_test_results_<run_set>
"""

import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
EX_DIR = os.path.join(ROOT, "docs", "examples", "07_resolution")
EXAMPLE = os.path.join(EX_DIR, "00_map_target_resolution.py")
BUDGET_H = float(sys.argv[1]) if len(sys.argv) > 1 else 2.9
RUN_SET = sys.argv[2] if len(sys.argv) > 2 else "day"
OUT = os.path.join(ROOT, f"gpu_test_results_{RUN_SET}")

# in order of priority; values replace the assignments in section 0
DAY_RUNS = [
    # 1. the new default: body scanner, shift-variant model, 6 mm target
    ("body_sinores_6mm", {}),
    # 2. reference: same scanner, shift-invariant image model only (2 mm)
    ("body_imgonly_6mm", {"crystal_depth_mm": "0.0", "sino_fwhm_mm": "0.0"}),
    # 3. brain scanner with the shift-variant model
    ("brain_sinores_6mm", {"scanner": '"brain"'}),
    # 4. body, more L-BFGS-B evaluations (converged enough?)
    ("body_sinores_6mm_300evals", {"num_evals": "300"}),
    # 5. body, clinical-like crystals (20 mm deep, 4 mm at the centre): 6 mm too ambitious?
    ("body_clinical_6mm", {"crystal_depth_mm": "20.0", "res_fwhm_mm": "(3.5, 3.5, 4.0)"}),
    # 6. body, clinical-like crystals, 8 mm target
    ("body_clinical_8mm", {"crystal_depth_mm": "20.0", "res_fwhm_mm": "(3.5, 3.5, 4.0)", "target_fwhm_mm": "8.0"}),
]

# overnight (with the new direction factors, |a| + |b| <= 0.95)
NIGHT_RUNS = [
    # 1. default body run with the new direction factors (compare: day run 1)
    ("body_sinores_6mm_newdir", {}),
    # 2. brain with the new direction factors (compare: day run 3)
    ("brain_sinores_6mm_newdir", {"scanner": '"brain"'}),
    # 3. clinical-like crystals (20 mm deep, about 4 mm at the centre, 6 mm at the edge)
    ("body_clinical_8mm", {"crystal_depth_mm": "20.0", "res_fwhm_mm": "(3.5, 3.5, 4.0)", "target_fwhm_mm": "8.0"}),
    ("body_clinical_6mm", {"crystal_depth_mm": "20.0", "res_fwhm_mm": "(3.5, 3.5, 4.0)"}),
    # 4. how close to the worst system resolution (4 mm) can we go?
    ("body_sinores_5mm_300evals", {"target_fwhm_mm": "5.0", "num_evals": "300"}),
    # 5. reference without parallax, new direction factors (compare: day run 2)
    ("body_imgonly_6mm_newdir", {"crystal_depth_mm": "0.0", "sino_fwhm_mm": "0.0"}),
    # 6. weaker TOF: more anisotropic information (is the y widening TOF-dependent?)
    ("body_sinores_6mm_tof400", {"tof_ps": "400.0"}),
    # 7. brain, clinical-like crystals (20 mm deep)
    ("brain_clinical_6mm", {"scanner": '"brain"', "crystal_depth_mm": "20.0", "res_fwhm_mm": "(3.5, 3.5, 4.0)"}),
]
# 4 vs 8 in-plane pair directions, 6 mm target; "_pred": LIR prediction only
# (stops before the MAP reconstructions, a few minutes per run)
DIR_RUNS = [
    ("body_4dir_pred", {"_predict_only": True}),
    ("body_8dir_pred", {"in_plane_directions": "8", "_predict_only": True}),
    ("brain_4dir_pred", {"scanner": '"brain"', "_predict_only": True}),
    ("brain_8dir_pred", {"scanner": '"brain"', "in_plane_directions": "8", "_predict_only": True}),
    ("brain_8dir", {"scanner": '"brain"', "in_plane_directions": "8"}),
    ("brain_4dir", {"scanner": '"brain"'}),
    ("body_8dir", {"in_plane_directions": "8"}),
    ("body_4dir", {}),
]
# anisotropy gain: direction factors for gain x (a, b); prediction only
GAIN_RUNS = [
    (f"{sc}_gain{g}_pred", {"scanner": f'"{sc}"', "anisotropy_gain": g, "_predict_only": True})
    for sc in ("body", "brain")
    for g in ("1.0", "1.25", "1.5", "2.0", "3.0")
]
# smoothed kappa (log domain, in the object); prediction only
KAPPA_RUNS = [
    (f"{sc}_ksmooth{k}_pred", {"scanner": f'"{sc}"', "kappa_smooth_mm": k, "_predict_only": True})
    for sc in ("body", "brain")
    for k in ("0.0", "8.0", "16.0", "24.0")
]
RUNS = {"night": NIGHT_RUNS, "day": DAY_RUNS, "dirs": DIR_RUNS, "gain": GAIN_RUNS, "kappa": KAPPA_RUNS}[RUN_SET]

PREDICT_ONLY_TAIL = """
print(f"{'resolution (mm)':16s}{'predicted x/y/z':>20s}")
for k in names:
    print(f"{k:16s}{'/'.join(f'{q:.1f}' for q in pred[k]):>20s}")
_r = np.array(list(pred.values()))
print(f"predicted range {_r.min():.1f}-{_r.max():.1f} mm, in-plane {_r[:, :2].min():.1f}-{_r[:, :2].max():.1f} mm")
_t = (np.abs(np_(a0)) + np.abs(np_(b0)))[np_(obj0) > 0]
print(f"|a|+|b| in the object: median {np.median(_t):.2f}, 95 % {np.percentile(_t, 95):.2f}, "
      f"fraction with gain x (|a|+|b|) > 0.95: {np.mean(anisotropy_gain * _t > 0.95):.3f}")
"""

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
        if name == "_predict_only":
            i = src.index("# %%\n# 5. Measured resolution")
            src = src[:i] + PREDICT_ONLY_TAIL
            continue
        if name == "crystal_depth_mm":
            # after the scanner presets
            src, n = re.subn(
                r"^(crystal_mu = .*)$", rf"\1\ncrystal_depth_mm = {value}", src, flags=re.M
            )
        elif name == "num_evals":
            src, n = re.subn(
                r"^(res_centre_mm = .*\nnum_evals = iterations_for_device\((?:.|\n)*?\n\))$",
                rf"\1\nnum_evals = {value}",
                src,
                flags=re.M,
            )
        else:
            src, n = re.subn(rf"^{name} = .*$", f"{name} = {value}", src, flags=re.M)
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
            ret = subprocess.run([sys.executable, "-u", "-c", code], stdout=log, stderr=subprocess.STDOUT).returncode
        os.remove(script)
        line = f"{name}: exit {ret}, {(time.time() - t) / 60:.1f} min, {overrides}"
        print(line, flush=True)
        summary.append(line)
        with open(os.path.join(OUT, "summary.txt"), "w") as f:
            f.write("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
