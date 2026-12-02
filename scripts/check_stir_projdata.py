"""Geometry check (V0, issue #208) of STIR projection data read with parallelproj.

For a PETRIC-style data set directory (``prompts.hs``, ``mult_factors.hs``,
``additive_term.hs``, ``PETRIC/reference_image.hv`` or ``OSEM_image.hv``):

1. read the data with :func:`parallelproj.io.interfile.read_projdata` and the
   image with :func:`~parallelproj.io.interfile.read_image`;
2. forward project the image with parallelproj, model
   ``ybar = m * (c * A x + a)`` and fit the single scale ``c`` (Poisson ML);
3. compare data and model: Poisson deviance per bin, sums per view / plane /
   radial bin / TOF bin, a sinogram;
4. **perturbation scan**: the deviance has to be minimal for the unperturbed
   geometry, and larger for a rotation by +-1/2 view, an axial shift by
   +-1/2 ring, a mirrored radial axis and (TOF) a reversed TOF axis.

The projection scale of STIR differs from parallelproj's by the x voxel size
(STIR 6.3 passes coordinates in units of the voxel size), so ``c`` is expected
to be about ``1 / voxel_size_x``; the check is independent of it.

5. optionally (``--stir_fwd``), a **direct comparison with STIR**: the forward
   projection of the same image computed by STIR (``ProjectorByBinPairUsingParallelproj``)
   must equal ours divided by ``voxel_size_x``, bin by bin.  STIR is only needed
   to create that file, e.g. (STIR >= 6.3 from conda-forge)::

       import stir
       pd = stir.ProjData.read_from_file("prompts.hs")
       img = stir.FloatVoxelsOnCartesianGrid.read_from_file("PETRIC/reference_image.hv")
       pp = stir.ProjectorByBinPairUsingParallelproj()
       pp.set_up(pd.get_proj_data_info(), img)
       out = stir.ProjDataInterfile(pd.get_exam_info(), pd.get_proj_data_info(), "stir_fwd.hs")
       pp.get_forward_projector().forward_project(out, img)

Usage::

    python scripts/check_stir_projdata.py /path/to/Siemens_mMR_NEMA_IQ --view_step 4
    pixi run -e cuda13 python scripts/check_stir_projdata.py /path/to/Siemens_Vision600_thorax --mode GPU-torch

Writes ``<outdir>/<dataset>_v0.png`` and prints a summary.
"""

import argparse
import time
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("dataset", type=Path)
parser.add_argument("--mode", default="CPU", choices=["CPU", "CPU-torch", "GPU-torch", "GPU"])
parser.add_argument("--view_step", type=int, default=4, help="use every n-th view (speed)")
parser.add_argument("--image", default=None, help="image (.hv) to project, default PETRIC/reference_image.hv or OSEM_image.hv")
parser.add_argument("--cache_dir", default=None, help="cache directory for the reordered data (memmap)")
parser.add_argument("--no_scan", action="store_true", help="skip the perturbation scan")
parser.add_argument("--image_scan", action="store_true", help="also perturb the image: +-1/2 voxel shifts and flips in x and y")
parser.add_argument("--stir_fwd", type=Path, default=None, help="STIR forward projection (.hs) of the same image, for a direct comparison")
parser.add_argument("--outdir", type=Path, default=Path("results"))
args = parser.parse_args()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import parallelproj.pet_lors as ppl  # noqa: E402
import parallelproj.projectors as ppp  # noqa: E402
from parallelproj import to_numpy_array  # noqa: E402
from parallelproj.io import interfile  # noqa: E402

if args.mode == "GPU-torch":
    import array_api_compat.torch as xp

    dev = "cuda"
elif args.mode == "CPU-torch":
    import array_api_compat.torch as xp

    dev = "cpu"
elif args.mode == "GPU":
    import array_api_compat.cupy as xp

    dev = xp.cuda.Device(0)
else:
    import array_api_compat.numpy as xp

    dev = "cpu"

d = args.dataset
t0 = time.time()
num_views = interfile.read_projdata(d / "prompts.hs", read_data=False).lor_descriptor.num_views
views_np = np.arange(0, num_views, args.view_step)  # read only these views (memory)
prompts = interfile.read_projdata(d / "prompts.hs", xp=xp, dev=dev, cache_dir=args.cache_dir, views=views_np)
mult = interfile.read_projdata(d / "mult_factors.hs", cache_dir=args.cache_dir, views=views_np).data
add = interfile.read_projdata(d / "additive_term.hs", cache_dir=args.cache_dir, views=views_np).data
image_file = Path(args.image) if args.image else (
    d / "PETRIC" / "reference_image.hv" if (d / "PETRIC" / "reference_image.hv").exists() else d / "OSEM_image.hv"
)
img_np, geom = interfile.read_image(image_file)
print(f"read in {time.time() - t0:.0f} s: sinogram {prompts.data.shape}, image {geom.shape} from {image_file.name}")
print(f"  voxel size {geom.voxel_size}, gantry origin {tuple(round(v, 3) for v in geom.gantry_origin)}")

ld0 = prompts.lor_descriptor
tof = prompts.tof_parameters
views = xp.asarray(views_np, device=dev)
y = np.asarray(prompts.data, dtype=np.float32)
m = np.asarray(mult, dtype=np.float32)
a = np.asarray(add, dtype=np.float32)
img = xp.asarray(img_np, device=dev)


def descriptor(rotate=0.0, z_shift=0.0, mirror_radial=False):
    """the LOR descriptor, optionally perturbed"""
    ts, te = to_numpy_array(ld0.transaxial_start), to_numpy_array(ld0.transaxial_end)
    if rotate:
        c, s = np.cos(rotate), np.sin(rotate)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        ts, te = ts @ rot.T, te @ rot.T
    if mirror_radial:
        ts, te = ts[:, ::-1], te[:, ::-1]
    return ppl.TabulatedSinogramLORDescriptor(
        xp, dev, np.ascontiguousarray(ts), np.ascontiguousarray(te),
        to_numpy_array(ld0.plane_start_z) + z_shift, to_numpy_array(ld0.plane_end_z) + z_shift,
        symmetry_axis=2, sinogram_order=ld0.sinogram_order,
    )


def forward(ld, image=None, origin=None):
    origin = geom.gantry_origin if origin is None else origin
    proj = ppp.RegularPolygonPETProjector(ld, geom.shape, geom.voxel_size, img_origin=origin, views=views)
    if tof is not None:
        proj.tof_parameters = tof
    return to_numpy_array(proj(img if image is None else image)).astype(np.float64)


def fit(f):
    """Poisson-ML scale c of ybar = m (c f + a), and the deviance per bin"""
    mf, ma = m * f, m * a
    c = float((mf * (y - ma)).sum() / (mf * mf).sum())  # least squares start
    for _ in range(30):  # Newton on sum(ybar - y log ybar)
        yb = np.maximum(c * mf + ma, 1e-12)
        g = (mf * (1 - y / yb)).sum()
        hss = (mf * mf * y / yb**2).sum()
        c = max(c - g / hss, 1e-12)
    yb = np.maximum(c * mf + ma, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev_ = 2 * (yb - y + np.where(y > 0, y * np.log(y / yb), 0.0))
    return c, yb, float(dev_.mean())


t0 = time.time()
f0 = forward(ld0)
c0, yb0, dev0 = fit(f0)
print(f"forward projection ({len(views_np)} views) + fit in {time.time() - t0:.0f} s; each perturbation below takes about as long", flush=True)
print(f"fitted scale c = {c0:.4f} (1 / voxel_size_x = {1 / geom.voxel_size[0]:.4f}); deviance per bin {dev0:.4f}")
print(f"counts: data {y.sum():.4g}, model {yb0.sum():.4g}; additive part {(m * a).sum() / y.sum():.3f} of the data")

scan = {}
if not args.no_scan:
    dphi = np.pi / ld0.num_views
    rs = 10 * float(prompts.header["distance between rings (cm)"])
    cases = {
        "rotate +1/2 view": dict(rotate=+dphi / 2),
        "rotate -1/2 view": dict(rotate=-dphi / 2),
        "z shift +1/2 ring": dict(z_shift=+rs / 2),
        "z shift -1/2 ring": dict(z_shift=-rs / 2),
        "mirror radial axis": dict(mirror_radial=True),
    }

    def report(name, dv):
        scan[name] = dv
        print(f"  {name:22s} {dv:.6f}  ({'worse' if dv > dev0 else 'BETTER'} by {dv - dev0:+.6f}, {(dv - dev0) / dev0:+.2%})", flush=True)

    print(f"perturbation scan, deviance per bin (unperturbed {dev0:.6f}):", flush=True)
    for name, kw in cases.items():
        report(name, fit(forward(descriptor(**kw)))[2])
    if tof is not None:
        report("reverse TOF axis", fit(f0[..., ::-1])[2])
    if args.image_scan:
        o = np.asarray(geom.gantry_origin)
        for ax_, name in ((0, "x"), (1, "y")):
            for sgn in (+1, -1):
                o2 = o.copy()
                o2[ax_] += sgn * geom.voxel_size[ax_] / 2
                report(f"image {name} {'+' if sgn > 0 else '-'}1/2 voxel", fit(forward(ld0, origin=tuple(o2)))[2])
            # flip the image along the axis, about the gantry axis (coordinates -> -coordinates)
            n = geom.shape[ax_]
            o2 = o.copy()
            o2[ax_] = -(o[ax_] + (n - 1) * geom.voxel_size[ax_])
            report(f"image flipped in {name}", fit(forward(ld0, image=xp.asarray(np.ascontiguousarray(np.flip(img_np, axis=ax_)), device=dev), origin=tuple(o2)))[2])

if args.stir_fwd is not None:
    s_ = np.asarray(interfile.read_projdata(args.stir_fwd, views=views_np).data, dtype=np.float64)
    r = float(f0.sum() / s_.sum())
    others = lambda arr: tuple(range(1, arr.ndim))  # noqa: E731
    rv = f0.sum(axis=others(f0)) / s_.sum(axis=others(s_)) / r
    big = s_ > 1e-3 * s_.max()
    q = f0[big] / s_[big] / r
    print(f"direct comparison with STIR ({args.stir_fwd.name}):")
    print(f"  ours / STIR = {r:.5f} (voxel_size_x = {geom.voxel_size[0]:.5f})")
    print(f"  per view, relative to that: {rv.min():.4f} .. {rv.max():.4f}")
    print(f"  per bin (STIR > 1e-3 max), 1/50/99 percentiles: {np.round(np.percentile(q, [1, 50, 99]), 4).tolist()}")
    print(f"  relative L2 difference: {np.linalg.norm(f0 / r - s_) / np.linalg.norm(s_):.4f}")
    if tof is not None:
        print(f"  ... with the TOF axis reversed: {np.linalg.norm(f0[..., ::-1] / r - s_) / np.linalg.norm(s_):.4f}")
    del s_

# ----- figure
args.outdir.mkdir(parents=True, exist_ok=True)
sum_axes = lambda arr, keep: arr.sum(axis=tuple(i for i in range(arr.ndim) if i != keep))  # noqa: E731
panels = [("view (subset)", 0), ("radial bin", 1), ("plane", 2)] + ([("TOF bin", 3)] if tof is not None else [])
fig, ax = plt.subplots(1, len(panels) + 2, figsize=(4 * (len(panels) + 2), 3.6), layout="constrained")
for k, (label, axis) in enumerate(panels):
    ax[k].plot(sum_axes(y, axis), label="prompts", lw=1)
    ax[k].plot(sum_axes(yb0, axis), label="model", lw=1)
    if axis == 3:
        ax[k].plot(sum_axes(c0 * m * f0[..., ::-1] + m * a, axis), "--", label="model, TOF reversed", lw=1)
    ax[k].set_xlabel(label)
    ax[k].set_title(f"sum per {label}", fontsize=9)
    ax[k].legend(fontsize=7)
mid = y.shape[2] // 2  # central plane of segment 0
ys = y[:, :, mid].sum(axis=-1) if tof is not None else y[:, :, mid]
ms = yb0[:, :, mid].sum(axis=-1) if tof is not None else yb0[:, :, mid]
vmax = np.percentile(ms, 99.5)
ax[-2].imshow(ys, aspect="auto", vmin=0, vmax=vmax, cmap="Greys")
ax[-2].set_title(f"prompts, plane {mid}", fontsize=9)
ax[-1].imshow(ms, aspect="auto", vmin=0, vmax=vmax, cmap="Greys")
ax[-1].set_title(f"model, plane {mid}", fontsize=9)
fig.suptitle(f"{d.name}: deviance/bin {dev0:.3f}, c = {c0:.4f}" + (f"; scan: {', '.join(f'{k} {v:.3f}' for k, v in scan.items())}" if scan else ""), fontsize=8)
out = args.outdir / f"{d.name}_v0.png"
fig.savefig(out, dpi=90)
print(f"wrote {out}")
