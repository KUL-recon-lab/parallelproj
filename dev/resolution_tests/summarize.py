"""Print a compact summary of results/*/results.json (send me this file)."""

import json
import sys
from pathlib import Path

for d in sys.argv[1:]:
    f = Path(d) / "results.json"
    if not f.exists():
        continue
    R = json.loads(f.read_text())
    c = R["config"]
    print(f"\n######## {Path(d).name}: rings {c['num_rings']}, evals {c['num_evals']}, image {c['img_shape']}")
    print(
        f"beta scalar {R['beta_iso']:.4g}  inplane {R['beta_inplane']:.4g}  dir {R['beta_dir']:.4g}  "
        f"g_z {R['g_z']:.4g}  OSEM post-filter {R.get('osem_post_filter_mm', float('nan')):.2f} mm"
    )
    print("predicted x/y/z at the centre vs g_z factor:")
    for k, v in R["gz_curve_pred_centre"].items():
        print(f"   {float(k):6.3f}: " + " ".join(f"{x:5.2f}" for x in v))
    print("anisotropy a/b:", {k: (round(R["anisotropy_a"][k], 2), round(R["anisotropy_b"][k], 2)) for k in R["anisotropy_a"]})
    names = list(R["anisotropy_a"])
    for what in ("meas", "fwhm", "pred"):
        print(f"--- {what} x / y / z (mm)" + {"meas": " [MTF50 of LSF]", "fwhm": " [FWHM of profile]", "pred": ""}[what])
        print(f"{'':12s}" + "".join(f"{k[:10]:>17s}" for k in names))
        for m, vals in R[what].items():
            print(f"{m:12s}" + "".join("  " + " ".join(f"{x:4.1f}" for x in vals[k]) for k in names))
    if "cov" in R:
        print("--- CoV (1e6 counts):", {k: round(v, 4) for k, v in R["cov"].items()})
    print("--- time (min):", {k: round(v / 60, 1) for k, v in R["time_s"].items()})
