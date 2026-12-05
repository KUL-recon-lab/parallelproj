"""Compact summary of results2/*/results.json (send me the output)."""

import json
import sys
from pathlib import Path


def row(vals, keys):
    return "".join("  " + " ".join(f"{x:4.1f}" for x in vals[k]) for k in keys)


for d in sys.argv[1:]:
    f = Path(d) / "results.json"
    if not f.exists():
        continue
    R = json.loads(f.read_text())
    c = R["config"]
    print(
        f"\n######## {Path(d).name}: rings {c['num_rings']}, evals {c['num_evals']}, target {c['target']}, "
        f"image {c['img_shape']}"
    )
    print(
        "beta",
        {k: round(v, 5) for k, v in R["beta"].items()},
        f" g_z (FWHM) {R['g_z']:.4g}, g_z (MTF50) "
        f"{R['g_z_mtf']:.4g}, g_z k4 {R.get('g_z_k4')}, OSEM post-filter {R.get('osem_post_filter_mm', 0):.2f} mm",
    )
    names = list(c["probes"])
    for what, label in (
        ("fwhm", "FWHM of the profiles"),
        ("fw10m", "FW10M of the profiles (tails)"),
        ("mtf50", "MTF50 of the LSF"),
    ):
        for src in ("meas", "pred"):
            D = R.get(f"{src}_{what}", {})
            if not D:
                continue
            print(f"--- {src} {label}, x / y / z (mm)")
            print(f"{'':15s}" + "".join(f"{k[:10]:>17s}" for k in names))
            for m, vals in D.items():
                print(f"{m:15s}" + row(vals, names))
    if "noise" in R:
        print("--- noise (1e6 counts):")
        for m, v in R["noise"].items():
            print(
                f"   {m:15s} reps {v['reps']:2d}  ensemble CoV {v['ensemble_cov']:.4f}  spatial CoV "
                f"{v['spatial_cov']:.4f}  hot {v['hot_mean']:.3f} (4)  cold {v['cold_mean']:.3f} (0.25)"
            )
    print("--- time (min):", {k: round(v / 60, 1) for k, v in R["time_s"].items()})
