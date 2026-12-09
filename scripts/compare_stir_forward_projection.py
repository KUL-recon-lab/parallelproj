"""Compare the forward projection of STIR (>= 6.3) with parallelproj's, bin by bin.

For a PETRIC-style data set directory (``prompts.hs`` and an image, by
default ``OSEM_image.hv``):

1. **STIR** forward-projects the image with ``ProjectorByBinPairUsingParallelproj``
   (the projector of the PETRIC preprocessing and reference images) into
   ``<outdir>/<dataset>_stir_fwd.hs``.  This step needs STIR's Python
   bindings (``conda install -c conda-forge "stir>=6.3"``); it is skipped if
   the file exists, so it can also be run in a separate STIR environment
   (``--stir_only``).
2. **parallelproj** reads that file with
   :func:`parallelproj.io.interfile.read_projdata` (LORs from the header) and
   forward-projects the same image.
3. The two must agree up to the known factor: STIR's projection is
   parallelproj's divided by the x voxel size :math:`\\Delta x` (STIR passes
   coordinates in units of the voxel size).  No scale is fitted: the script
   prints the ratio of the totals (expected 1 after the division by
   :math:`\\Delta x`), the relative L2 difference
   :math:`\\|f / \\Delta x - s\\| / \\|s\\|` of every segment, the
   percentiles of the bin-wise ratios, and writes a figure.

Known results (STIR 6.3, PETRIC 2 data): Mediso AnyScan, Vision 600 and
NeuroLF agree to :math:`< 10^{-4}`; the mMR agrees exactly in segment 0 and
to 0.7 % in its most oblique segments (span 11).

Usage::

    # STIR and parallelproj in one environment; the data set directory is
    # the argument or, without it, $PARALLELPROJ_PETRIC_DATASETDIR
    python scripts/compare_stir_forward_projection.py data/Mediso_NEMA_IQ
    # or in two steps (two environments)
    python scripts/compare_stir_forward_projection.py data/Mediso_NEMA_IQ --stir_only   # STIR env
    python scripts/compare_stir_forward_projection.py data/Mediso_NEMA_IQ                # parallelproj env
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "dataset", type=Path, nargs="?", default=None,
    help="directory with prompts.hs and the image (default: $PARALLELPROJ_PETRIC_DATASETDIR)",
)
parser.add_argument("--image", default="OSEM_image.hv", help="image (.hv, relative to the data set), default OSEM_image.hv")
parser.add_argument("--outdir", type=Path, default=Path("results"))
parser.add_argument("--stir_only", action="store_true", help="only compute the STIR forward projection")
parser.add_argument("--tol", type=float, default=1e-3, help="tolerance of the relative L2 difference per segment")
args = parser.parse_args()
if args.dataset is None:
    if "PARALLELPROJ_PETRIC_DATASETDIR" not in os.environ:
        parser.error("give the data set directory or set PARALLELPROJ_PETRIC_DATASETDIR")
    args.dataset = Path(os.environ["PARALLELPROJ_PETRIC_DATASETDIR"])
for f in ("prompts.hs", args.image):
    if not (args.dataset / f).exists():
        parser.error(f"{args.dataset / f} not found")

args.outdir.mkdir(parents=True, exist_ok=True)
image_file = args.dataset / args.image
stir_file = args.outdir / f"{args.dataset.name}_stir_fwd.hs"

# ---------------------------------------------------------------------------
# 1. STIR
# ---------------------------------------------------------------------------
if not stir_file.exists():
    try:
        import stir
    except ImportError:
        raise SystemExit(
            f"STIR's Python bindings ('import stir') are not installed in this environment, and {stir_file} does not "
            "exist yet.  Create it in an environment with STIR >= 6.3, e.g.\n"
            "    conda create -n stir -c conda-forge 'stir>=6.3' python=3.12\n"
            "    conda activate stir\n"
            f"    python {Path(__file__).name} {args.dataset} --stir_only\n"
            "then run this script again here (without --stir_only)."
        ) from None
    pd = stir.ProjData.read_from_file(str(args.dataset / "prompts.hs"))
    img = stir.FloatVoxelsOnCartesianGrid.read_from_file(str(image_file))
    pp = stir.ProjectorByBinPairUsingParallelproj()
    pp.set_up(pd.get_proj_data_info(), img)
    out = stir.ProjDataInterfile(pd.get_exam_info(), pd.get_proj_data_info(), str(stir_file))
    t0 = time.time()
    pp.get_forward_projector().forward_project(out, img)
    del out  # flush to disk
    print(f"STIR forward projection -> {stir_file} ({time.time() - t0:.0f} s)")
if args.stir_only:
    raise SystemExit(0)

# ---------------------------------------------------------------------------
# 2. parallelproj
# ---------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import parallelproj.projectors  # noqa: E402
from parallelproj import to_numpy_array  # noqa: E402
from parallelproj._examples_utils import suggest_array_backend_and_device  # noqa: E402
from parallelproj.io import interfile  # noqa: E402

xp, dev = suggest_array_backend_and_device()
S = interfile.read_projdata(stir_file, xp=xp, dev=dev)  # STIR's projection, LORs of its header
img, geom = interfile.read_image(image_file)
dx = geom.voxel_size[0]
proj = parallelproj.projectors.RegularPolygonPETProjector(
    S.lor_descriptor, img_shape=geom.shape, voxel_size=geom.voxel_size, img_origin=geom.gantry_origin
)
if S.tof_parameters is not None:
    proj.tof_parameters = S.tof_parameters
t0 = time.time()
f = proj(xp.asarray(img, dtype=xp.float32, device=dev)) / dx  # parallelproj in STIR's units
print(f"parallelproj forward projection ({time.time() - t0:.1f} s), dx = {dx} mm")

# ---------------------------------------------------------------------------
# 3. comparison
# ---------------------------------------------------------------------------
s = xp.asarray(np.asarray(S.data, dtype=np.float32), device=dev)
tot_f, tot_s = float(xp.sum(f)), float(xp.sum(s))
print(f"\n{args.dataset.name}: {proj.out_shape} bins, {'TOF' if S.tof_parameters is not None else 'non-TOF'}")
print(f"total: parallelproj / dx {tot_f:.6g}, STIR {tot_s:.6g}, ratio {tot_f / tot_s:.6f} (expected 1)")

print(f"\n{'segment':>7s} {'ring diff.':>10s} {'planes':>6s} {'rel. L2 diff.':>14s} {'max |diff| / max':>17s}")
rel_l2 = []
for iseg, (sl, rd) in enumerate(zip(S.segment_planes, S.segment_ring_differences)):
    fs, ss = f[:, :, sl, ...], s[:, :, sl, ...]
    d = fs - ss
    r = float(xp.linalg.vector_norm(d)) / max(float(xp.linalg.vector_norm(ss)), 1e-30)
    m = float(xp.max(xp.abs(d))) / max(float(xp.max(ss)), 1e-30)
    rel_l2.append(r)
    print(f"{iseg:7d} {f'{rd[0]}..{rd[1]}':>10s} {sl.stop - sl.start:6d} {r:14.2e} {m:17.2e}")

f_np, s_np = to_numpy_array(f), to_numpy_array(s)
ok = s_np > 1e-3 * s_np.max()
q = np.percentile(f_np[ok] / s_np[ok], [0.1, 1, 50, 99, 99.9])
print("\nratio parallelproj / STIR in the bins with STIR > 1e-3 max, percentiles 0.1/1/50/99/99.9: "
      + " ".join(f"{v:.5f}" for v in q))
worst = int(np.argmax(rel_l2))
passed = max(rel_l2) <= args.tol
print(f"largest rel. L2 difference: {max(rel_l2):.2e} (segment {worst}) -> "
      f"{'PASS' if passed else 'FAIL'} (tolerance {args.tol:g})")

# figure: sums per view / plane, rel. L2 per segment, one plane of the worst segment
sum_tof = (3,) if f_np.ndim == 4 else ()
fig, ax = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
for a, axes, label in [(ax[0, 0], (1, 2) + sum_tof, "view"), (ax[0, 1], (0, 1) + sum_tof, "plane")]:
    rs = f_np.sum(axis=axes) / np.maximum(s_np.sum(axis=axes), 1e-30)
    a.plot(rs)
    a.set_xlabel(label)
    a.set_title(f"sum per {label}: parallelproj / STIR")
    a.ticklabel_format(axis="y", useOffset=False)
    a.grid(alpha=0.3)
ax[0, 2].semilogy(rel_l2, "o-")
ax[0, 2].axhline(args.tol, color="k", ls="--", lw=1)
ax[0, 2].set_xlabel("segment")
ax[0, 2].set_title("relative L2 difference per segment")
ax[0, 2].grid(True, which="both", alpha=0.3)
sl = S.segment_planes[worst]
plane = (sl.start + sl.stop) // 2
pf, ps = f_np[:, :, plane, ...], s_np[:, :, plane, ...]
if sum_tof:
    pf, ps = pf.sum(-1), ps.sum(-1)
for a, im, title in [(ax[1, 0], ps, "STIR"), (ax[1, 1], pf, "parallelproj / dx")]:
    pi = a.imshow(im, aspect="auto", cmap="Greys", interpolation="none")
    a.set_title(f"{title}, plane {plane} (segment {worst})")
    fig.colorbar(pi, ax=a)
vd = max(float(np.abs(pf - ps).max()), 1e-30)
pi = ax[1, 2].imshow(pf - ps, aspect="auto", cmap="seismic", vmin=-vd, vmax=vd, interpolation="none")
ax[1, 2].set_title("difference")
fig.colorbar(pi, ax=ax[1, 2])
for a in ax[1]:
    a.set_xlabel("radial bin")
    a.set_ylabel("view")
fig.suptitle(f"{args.dataset.name}: forward projection of {args.image}, parallelproj vs STIR")
png = args.outdir / f"{args.dataset.name}_stir_vs_parallelproj.png"
fig.savefig(png, dpi=100)
print(f"figure: {png}")
raise SystemExit(0 if passed else 1)
