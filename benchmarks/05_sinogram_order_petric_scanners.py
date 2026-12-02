"""Sinogram axis order vs. projection speed for PETRIC-like scanner geometries.

Times forward and back projections of one view subset for all requested
sinogram spatial axis orders (``SinogramSpatialAxisOrder``) and image symmetry
axes, for geometries approximating two PETRIC2 data sets (issue #208):

- ``mmr``: Siemens mMR, non-TOF, span 11 (max ring difference 60),
  252 views x 345 radial bins (STIR: 344), image 200 x 200 x 127 (2.086 / 2.031 mm),
  1 of 7 subsets (as in PETRIC);
- ``vision``: Siemens Vision 600, TOF (33 bins of 21.5 mm, 214 ps FWHM),
  span 19 (max ring difference 79), 50 of the 399 unmashed views (every 8th,
  the number of views of the mashed data) x 521 radial bins (STIR: 520), image
  220 x 220 x 88 (3.3 / 3.0 mm), 1 of 5 subsets (as in PETRIC).

The detectors are placed on a circle (one LOR endpoint per polygon side, radius
= inner radius + depth of interaction), as in STIR's cylindrical geometry.  The
geometry only approximates the real data (e.g. odd instead of even number of
radial bins, unmashed instead of mashed views); the data sizes match.

GPU projections are asynchronous: the device is synchronised before every time
stamp.

Examples::

    pixi run -e cuda13 python benchmarks/05_sinogram_order_petric_scanners.py --mode GPU-torch
    pixi run -e cuda13 python benchmarks/05_sinogram_order_petric_scanners.py --mode GPU-torch \
        --scanners vision --sinogram_orders RVP VRP PVR VPR --symmetry_axes 0 1 2
"""

import argparse
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--mode", default="GPU-torch", choices=["GPU", "GPU-torch", "CPU", "CPU-torch"])
parser.add_argument("--scanners", default=["mmr", "vision"], nargs="+", choices=["mmr", "vision"])
parser.add_argument("--sinogram_orders", default=["PVR", "PRV", "VPR", "VRP", "RPV", "RVP"], nargs="+")
parser.add_argument("--symmetry_axes", default=["2"], nargs="+")
parser.add_argument("--num_runs", type=int, default=5)
parser.add_argument("--nontof", action="store_true", help="run the Vision geometry without TOF")
parser.add_argument("--subset_fraction", type=int, default=None,
                    help="override the number of subsets (time 1 of N subsets)")
parser.add_argument("--max_ring_difference", type=int, default=None,
                    help="override the maximum ring difference (smaller = fewer planes, for quick tests)")
parser.add_argument("--output_dir", default="results")
args = parser.parse_args()

if args.mode in ("GPU", "GPU-torch"):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import parallelproj.pet_lors as ppl  # noqa: E402
import parallelproj.pet_scanners as pps  # noqa: E402
import parallelproj.projectors as ppp  # noqa: E402
import parallelproj.tof as ppt  # noqa: E402

if args.mode == "GPU":
    import array_api_compat.cupy as xp

    dev = xp.cuda.Device(0)

    def sync():
        xp.cuda.Device(0).synchronize()

elif args.mode == "GPU-torch":
    import array_api_compat.torch as xp
    import torch

    dev = "cuda"

    def sync():
        torch.cuda.synchronize()

elif args.mode == "CPU-torch":
    import array_api_compat.torch as xp

    dev = "cpu"

    def sync():
        pass

else:
    import array_api_compat.numpy as xp

    dev = "cpu"

    def sync():
        pass


C_MM_PER_NS = 299.792458  # speed of light in mm / ns

# geometry parameters taken from the PETRIC2 Interfile headers (issue #208)
SCANNERS = {
    "mmr": dict(
        num_det=504, radius=328.0 + 7.0, num_rings=64, ring_spacing=4.0625,
        span=11, max_ring_difference=60, num_rad=344, view_step=1,
        img_shape=(200, 200, 127), voxel_size=(2.08626, 2.08626, 2.03125),
        num_subsets=7, tof=None,
    ),
    "vision": dict(
        num_det=798, radius=410.0 + 7.0, num_rings=80, ring_spacing=3.29114,
        span=19, max_ring_difference=79, num_rad=520, view_step=8,
        img_shape=(220, 220, 88), voxel_size=(3.3, 3.3, 3.0),
        num_subsets=5,
        # 33 TOF bins of 8 x 17.9039 ps, timing resolution 214 ps FWHM
        tof=dict(num_tofbins=33, tofbin_ps=8 * 17.9039, fwhm_ps=214.0),
    ),
}


def setup(name: str, symmetry_axis: int, sinogram_order: str):
    p = SCANNERS[name]
    ring_positions = p["ring_spacing"] * (
        xp.arange(p["num_rings"], dtype=xp.float32, device=dev) - (p["num_rings"] - 1) / 2
    )
    scanner = pps.RegularPolygonPETScannerGeometry(
        xp, dev, radius=p["radius"], num_sides=p["num_det"], num_lor_endpoints_per_side=1,
        lor_spacing=1.0, ring_positions=ring_positions, symmetry_axis=symmetry_axis,
    )
    max_rd = p["max_ring_difference"] if args.max_ring_difference is None else args.max_ring_difference
    michelogram = ppl.Michelogram(p["num_rings"], max_rd, span=p["span"])
    # ours: num_rad = num_det - 1 - 2 trim (always odd) -> smallest odd count >= the STIR count
    radial_trim = (p["num_det"] - 1 - p["num_rad"]) // 2
    lor_desc = ppl.RegularPolygonPETLORDescriptor(
        scanner, michelogram, radial_trim=radial_trim,
        sinogram_order=ppl.SinogramSpatialAxisOrder[sinogram_order],
    )

    # image: axes (x, y, z) with the scanner axis at ``symmetry_axis``
    shape_xyz, vox_xyz = p["img_shape"], p["voxel_size"]
    perm = {2: (0, 1, 2), 1: (0, 2, 1), 0: (2, 0, 1)}[symmetry_axis]
    img_shape = tuple(shape_xyz[i] for i in perm)
    voxel_size = tuple(vox_xyz[i] for i in perm)
    proj = ppp.RegularPolygonPETProjector(lor_desc, img_shape=img_shape, voxel_size=voxel_size)

    if p["tof"] is not None and not args.nontof:
        t = p["tof"]
        proj.tof_parameters = ppt.TOFParameters(
            num_tofbins=t["num_tofbins"],
            tofbin_width=t["tofbin_ps"] * 1e-3 * C_MM_PER_NS / 2,
            sigma_tof=t["fwhm_ps"] * 1e-3 * C_MM_PER_NS / 2 / 2.3548,
        )

    # the views of the data (Vision: every 8th unmashed view = 50 views),
    # then one of the PETRIC subsets of these views
    data_views = xp.arange(0, lor_desc.num_views, p["view_step"], device=dev)
    num_subsets = p["num_subsets"] if args.subset_fraction is None else args.subset_fraction
    proj.views = data_views[::num_subsets]

    # test image: uniform cylinder filling 3/4 of the transaxial FOV
    x = xp.zeros(img_shape, dtype=xp.float32, device=dev)
    c = [xp.arange(n, dtype=xp.float32, device=dev) - (n - 1) / 2 for n in img_shape]
    trans = [i for i in range(3) if i != symmetry_axis]
    grid = xp.meshgrid(*[c[i] * voxel_size[i] for i in range(3)], indexing="ij")
    r2 = grid[trans[0]] ** 2 + grid[trans[1]] ** 2
    x = xp.where(r2 < (0.375 * img_shape[trans[0]] * voxel_size[trans[0]]) ** 2, 1.0, 0.0)
    x = xp.astype(x, xp.float32)
    return proj, x, lor_desc, int(proj.views.shape[0])


rows = []
for name in args.scanners:
    for symmetry_axis in [int(a) for a in args.symmetry_axes]:
        for order in args.sinogram_orders:
            proj, x, lor_desc, num_views = setup(name, symmetry_axis, order)
            y = xp.ones(proj.out_shape, dtype=xp.float32, device=dev)
            tof = proj.tof_parameters is not None
            print(f"{name:6s} axis {symmetry_axis} {order}: sinogram {tuple(proj.out_shape)}, "
                  f"{num_views} views, {lor_desc.num_planes} planes, TOF {tof}")
            for run in range(args.num_runs + 1):  # run 0: warm-up (LOR endpoints, kernels)
                sync()
                t0 = time.perf_counter()
                y_fwd = proj(x)
                sync()
                t1 = time.perf_counter()
                x_back = proj.adjoint(y)
                sync()
                t2 = time.perf_counter()
                if run > 0:
                    rows.append({"scanner": name, "TOF": tof, "sinogram order": order,
                                 "symmetry axis": str(symmetry_axis), "run": run,
                                 "t forward (s)": t1 - t0, "t back (s)": t2 - t1})
            del y_fwd, x_back, y, proj
            if args.mode == "GPU-torch":
                torch.cuda.empty_cache()

Path(args.output_dir).mkdir(exist_ok=True, parents=True)
stem = f"sinogram_order_petric__mode_{args.mode}__{'_'.join(args.scanners)}"
with open(Path(args.output_dir) / f"{stem}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["mode"])
    w.writeheader()
    for r in rows:
        w.writerow({**r, "mode": args.mode})

# median over the runs per (scanner, symmetry axis, order)
keys = sorted({(r["scanner"], r["TOF"], r["symmetry axis"], r["sinogram order"]) for r in rows},
              key=lambda k: (k[0], k[2], args.sinogram_orders.index(k[3])))
med = {}
for k in keys:
    rr = [r for r in rows if (r["scanner"], r["TOF"], r["symmetry axis"], r["sinogram order"]) == k]
    tf = np.median([r["t forward (s)"] for r in rr])
    tb = np.median([r["t back (s)"] for r in rr])
    med[k] = (tf, tb)

print("\nmedian times over the runs (one subset), and relative to the fastest order per scanner / axis:")
print(f"{'scanner':8s} {'TOF':5s} {'axis':4s} {'order':5s} {'fwd (s)':>9s} {'back (s)':>9s} {'fwd+back':>9s} {'rel.':>6s}")
for k in keys:
    best = min(sum(med[q]) for q in keys if q[:3] == k[:3])
    tf, tb = med[k]
    print(f"{k[0]:8s} {str(k[1]):5s} {k[2]:4s} {k[3]:5s} {tf:9.4f} {tb:9.4f} {tf + tb:9.4f} {(tf + tb) / best:6.2f}")

groups = sorted({(k[0], k[1]) for k in keys})
fig, ax = plt.subplots(1, len(groups), figsize=(5 * len(groups), 3.5), squeeze=False, layout="constrained")
for a, g in zip(ax[0], groups):
    axes_g = sorted({k[2] for k in keys if k[:2] == g})
    w = 0.8 / len(axes_g)
    for i, sa in enumerate(axes_g):
        ks = [k for k in keys if k[:2] == g and k[2] == sa]
        pos = np.arange(len(ks)) + i * w
        a.bar(pos, [med[k][0] for k in ks], w, label=f"axis {sa}: forward")
        a.bar(pos, [med[k][1] for k in ks], w, bottom=[med[k][0] for k in ks], alpha=0.5,
              label=f"axis {sa}: back")
        a.set_xticks(np.arange(len(ks)) + 0.4 - w / 2, [k[3] for k in ks])
    a.set_title(f"{g[0]} ({'TOF' if g[1] else 'non-TOF'}), one subset, {args.mode}", fontsize=9)
    a.set_ylabel("median time (s), forward + back")
    a.grid(ls=":", axis="y")
    a.legend(fontsize=7)
fig.savefig(Path(args.output_dir) / f"{stem}.png", dpi=150)
print(f"\nwrote {Path(args.output_dir) / stem}.csv and .png")
