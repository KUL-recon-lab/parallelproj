"""
PETRIC data: geometry, sinograms and forward model
==================================================

:bdg-primary:`real data` :bdg-secondary:`intermediate` :bdg-light:`CPU or GPU`

The `PETRIC <https://github.com/SyneRBI/PETRIC>`_ challenges (2024 and 2025)
published real PET data of several scanners (Siemens mMR and Vision600, GE
Discovery MI, Mediso AnyScan, Positrigo NeuroLF), preprocessed with STIR.
:func:`parallelproj.io.interfile.read_projdata` reads these STIR sinograms
and describes their LORs with a :class:`.TabulatedSinogramLORDescriptor`, so
that they can be reconstructed with the parallelproj projectors -- STIR is
not needed.

This example reads a data set, shows the scanner geometry and the
(non-TOF or TOF) sinograms, and checks the forward model
:math:`\\bar y = m \\odot (A x + a)` by projecting the OSEM image of the data
set.

**You will learn**

- how to read STIR projection data and images with
  :mod:`parallelproj.io.interfile`,
- how the LORs and the sinogram of a real scanner are organised (views,
  radial bins, planes of the segments, TOF bins),
- how the multiplicative factors :math:`m` and the additive term :math:`a`
  enter the forward model, and how STIR's image units relate to
  parallelproj's.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_02_pet_sinogram_projections_01_run_pet_non_tof_sinogram_projector.py`
and
:ref:`sphx_glr_auto_examples_02_pet_sinogram_projections_02_run_pet_tof_sinogram_projector.py`
(sinogram projectors, non-TOF and TOF).

.. note::

    This example needs a PETRIC data set and is **not run** when the
    documentation is built.  Download a data set, e.g. ::

        python scripts/download_petric_data.py Siemens_mMR_NEMA_IQ --outdir data

    and choose it with the environment variables ``PETRIC_DATA`` (the
    directory of the data sets, default ``data``) and ``PETRIC_DATASET``
    (default ``Siemens_mMR_NEMA_IQ``).  All data sets of PETRIC 1 and 2 are
    supported, non-TOF and TOF.  The helpers in `utils.py
    <https://github.com/KUL-recon-lab/parallelproj/blob/main/docs/examples/07_petric/utils.py>`_
    (download it next to this file) read the data and convert the units.
"""

# %%
# 0. Setup
# --------

import matplotlib.pyplot as plt
import numpy as np
from utils import load_petric_data, petric_dataset_dir

from parallelproj import to_numpy_array
from parallelproj._examples_utils import suggest_array_backend_and_device

xp, dev = suggest_array_backend_and_device()

# %%
# 1. Read the data
# ----------------
#
# ``load_petric_data`` (``utils.py``) reads the prompts, the
# multiplicative factors and the additive term with
# :func:`~parallelproj.io.interfile.read_projdata`, the images with
# :func:`~parallelproj.io.interfile.read_image`, and sets up a
# :class:`.RegularPolygonPETProjector` for the LORs of the data and the
# image grid of the OSEM image (``img_origin=geometry.gantry_origin``: STIR
# centres the image axially on the scanner).  The sinograms have the axes
# (view, radial bin, plane) plus a last TOF axis for TOF data.
#
# Pass ``cache_dir=...`` to keep a reordered, memory-mapped copy of the
# data: much faster for repeated reads.

data = load_petric_data(petric_dataset_dir(), xp, dev)
proj = data.projector
lor_desc = proj.lor_descriptor
tof = proj.tof_parameters
h = data.projdata.header

print(f"data set   : {data.name}")
print(f"scanner    : {h.get('originating system', '?')}, {h.get('scanner geometry (blocksoncylindrical/cylindrical/generic)', 'Cylindrical')} geometry")
print(f"sinogram   : {proj.out_shape} ({lor_desc.num_views} views, {lor_desc.num_rad} radial bins, {lor_desc.num_planes} planes)")
print(f"segments   : {len(data.projdata.segment_ring_differences)}, ring differences {data.projdata.segment_ring_differences}")
if tof is not None:
    print(f"TOF        : {tof.num_tofbins} bins of {tof.tofbin_width:.1f} mm, sigma {tof.sigma_tof:.1f} mm")
else:
    print("TOF        : no")
print(f"image      : {data.image_geometry.shape} voxels of {data.voxel_size} mm")
print(f"counts     : {float(xp.sum(data.prompts)):.4g}")

# %%
# 2. Scanner geometry
# -------------------
#
# Left: the LORs of a few views, transaxially, and the image grid (box).
# Every LOR runs from the start to the end point of the tables of the
# :class:`.TabulatedSinogramLORDescriptor` (in mm, gantry-centred).  Right:
# the axial coordinates of the start and end points of all planes, segment
# by segment (direct planes on the diagonal; the oblique segments with
# larger ring differences further away).

ts = to_numpy_array(lor_desc.transaxial_start)
te = to_numpy_array(lor_desc.transaxial_end)
zs = to_numpy_array(lor_desc.plane_start_z)
ze = to_numpy_array(lor_desc.plane_end_z)
g = data.image_geometry
x0, y0, _ = g.gantry_origin
fov_x = [x0 - g.voxel_size[0] / 2, x0 + (g.shape[0] - 0.5) * g.voxel_size[0]]
fov_y = [y0 - g.voxel_size[1] / 2, y0 + (g.shape[1] - 0.5) * g.voxel_size[1]]

fig, ax = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
nv = lor_desc.num_views
step = max(1, lor_desc.num_rad // 24)
for i, v in enumerate([0, nv // 3, 2 * nv // 3]):
    for r in range(0, lor_desc.num_rad, step):
        ax[0].plot([ts[v, r, 0], te[v, r, 0]], [ts[v, r, 1], te[v, r, 1]], color=f"C{i}", lw=0.5, label=f"view {v}" if r == 0 else None)
ax[0].plot(*np.concatenate([ts.reshape(-1, 2), te.reshape(-1, 2)])[::7].T, ",", color="k")
ax[0].add_patch(plt.Rectangle((fov_x[0], fov_y[0]), np.diff(fov_x)[0], np.diff(fov_y)[0], fill=False, ls="--"))
ax[0].set_aspect("equal")
ax[0].set_xlabel("x [mm]")
ax[0].set_ylabel("y [mm]")
ax[0].set_title(f"LORs of 3 views (every {step}th radial bin), image grid")
ax[0].legend(loc="lower left", fontsize="small", framealpha=1)
for (lo, hi), sl in zip(data.projdata.segment_ring_differences, data.projdata.segment_planes):
    ax[1].plot(zs[sl], ze[sl], ".", ms=2, label=f"ring diff. {lo}..{hi}")
ax[1].set_aspect("equal")
ax[1].set_xlabel("z start [mm]")
ax[1].set_ylabel("z end [mm]")
ax[1].set_title("axial coordinates of the planes")
ax[1].legend(markerscale=4, fontsize="x-small", ncols=2)
fig.show()

# %%
# 3. Sinograms
# ------------
#
# A direct plane (the central plane of the segment with ring difference 0) of the prompts, the
# multiplicative factors :math:`m` (normalisation and attenuation) and the
# contamination :math:`m \odot a` (randoms and scatter), view against
# radial bin.  For TOF data the prompts are shown summed over the TOF bins,
# and in the central and an off-centre TOF bin: the TOF bins select
# different parts of the object along every LOR.

seg0 = next(i for i, (lo, hi) in enumerate(data.projdata.segment_ring_differences) if lo <= 0 <= hi)
sl0 = data.projdata.segment_planes[seg0]
plane = (sl0.start + sl0.stop) // 2
y_np = to_numpy_array(data.prompts[:, :, plane, ...])
m_np = to_numpy_array(data.mult[:, :, plane, ...])
s_np = to_numpy_array(data.contamination[:, :, plane, ...])

panels = []
if tof is None:
    panels.append(("prompts", y_np))
else:
    c = tof.num_tofbins // 2
    off = min(tof.num_tofbins - 1, c + max(1, round(100 / tof.tofbin_width)))  # about 10 cm off centre
    panels += [
        ("prompts (sum over TOF)", y_np.sum(-1)),
        (f"prompts, central TOF bin {c}", y_np[..., c]),
        (f"prompts, TOF bin {off}", y_np[..., off]),
    ]
    m_np = m_np[..., 0]  # same for all TOF bins
    s_np = s_np.sum(-1)
panels += [("multiplicative factors m", m_np), ("contamination m a" + (" (sum over TOF)" if tof else ""), s_np)]

fig, ax = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 4.2), layout="constrained", sharey=True)
for a, (title, im) in zip(ax, panels):
    pi = a.imshow(im, aspect="auto", cmap="Greys", interpolation="none")
    a.set_title(title, fontsize="medium")
    a.set_xlabel("radial bin")
    fig.colorbar(pi, ax=a, location="bottom", shrink=0.8)
ax[0].set_ylabel("view")
fig.suptitle(f"{data.name}: plane {plane}")
fig.show()

# %%
# 4. Images
# ---------
#
# The OSEM image of the data set (the start image of the challenge) and, if
# present, the reference image (the challenge's MAP solution), both in
# parallelproj units (STIR images divided by the x voxel size).

images = {"OSEM image": data.osem}
if data.reference is not None:
    images["reference image"] = data.reference

mosaic = [[f"{p}{i}" for i in range(len(images)) for p in ("t", row)] for row in ("c", "s")]
fig, ax = plt.subplot_mosaic(mosaic, figsize=(6.5 * len(images), 4.5), layout="constrained")
ext = [n * v for n, v in zip(g.shape, g.voxel_size)]  # image extent in mm
for i, (title, img) in enumerate(images.items()):
    im = to_numpy_array(img)
    vmax = np.percentile(im, 99.9)
    cx, cy, cz = (n // 2 for n in im.shape)
    kw = {"cmap": "Greys", "vmin": 0, "vmax": vmax, "origin": "lower"}
    ax[f"t{i}"].imshow(im[:, ::-1, cz].T, extent=(0, ext[0], 0, ext[1]), **kw)  # y pointing down
    ax[f"c{i}"].imshow(im[:, cy, :].T, extent=(0, ext[0], 0, ext[2]), **kw)
    ax[f"s{i}"].imshow(im[cx, :, :].T, extent=(0, ext[1], 0, ext[2]), **kw)
    ax[f"t{i}"].set_title(f"{title}: transaxial")
    ax[f"c{i}"].set_title("coronal")
    ax[f"s{i}"].set_title("sagittal")
for a in ax.values():
    a.set_xticks([])
    a.set_yticks([])
fig.show()

# %%
# 5. Forward model
# ----------------
#
# The expected data of the OSEM image, :math:`\bar y = m \odot (A x) + m
# \odot a`, should match the prompts up to noise (the OSEM image is not the
# maximum-likelihood solution, so small differences remain).  We compare
# the plane of section 3, its profile summed over the views, the sums per
# view and per plane, and for TOF data the sum per TOF bin.
#
# This forward projection validates the geometry: wrong LORs, a rotated or
# mirrored sinogram or a wrong image origin show up as large differences.
# (Small systematic differences between the sums per view, as for the mMR,
# come from the data; STIR's forward projection gives the same model.)

ybar = data.mult * proj(data.osem) + data.contamination
print(f"total counts: prompts {float(xp.sum(data.prompts)):.5g}, model {float(xp.sum(ybar)):.5g}")

yb_np = to_numpy_array(ybar[:, :, plane, ...])
sum_axes = (1, 2, 3) if tof is not None else (1, 2)
per_view = (to_numpy_array(xp.sum(data.prompts, axis=sum_axes)), to_numpy_array(xp.sum(ybar, axis=sum_axes)))
sum_axes = (0, 1, 3) if tof is not None else (0, 1)
per_plane = (to_numpy_array(xp.sum(data.prompts, axis=sum_axes)), to_numpy_array(xp.sum(ybar, axis=sum_axes)))

ncol = 4 if tof is not None else 3
fig, ax = plt.subplots(1, ncol, figsize=(4 * ncol, 3.8), layout="constrained")
yp = y_np.sum(-1) if tof is not None else y_np
ybp = yb_np.sum(-1) if tof is not None else yb_np
ax[0].plot(yp.sum(0), label="prompts")
ax[0].plot(ybp.sum(0), label="model")
ax[0].set_xlabel("radial bin")
ax[0].set_title(f"plane {plane}, sum over views")
ax[1].plot(per_view[0], label="prompts")
ax[1].plot(per_view[1], label="model")
ax[1].set_xlabel("view")
ax[1].set_title("sum per view")
ax[2].plot(per_plane[0], label="prompts", lw=0.8)
ax[2].plot(per_plane[1], label="model", lw=0.8)
ax[2].set_xlabel("plane")
ax[2].set_title("sum per plane")
if tof is not None:
    sum_axes = (0, 1, 2)
    ax[3].plot(to_numpy_array(xp.sum(data.prompts, axis=sum_axes)), "o-", label="prompts")
    ax[3].plot(to_numpy_array(xp.sum(ybar, axis=sum_axes)), "s-", label="model", ms=4)
    ax[3].set_xlabel("TOF bin")
    ax[3].set_title("sum per TOF bin")
for a in ax:
    a.legend()
    a.grid(alpha=0.3)
fig.show()

# %%
# For TOF data: left, the plane of section 3 summed over the views in the
# central and the off-centre TOF bin -- the model follows the data in every
# TOF bin; right, one view summed over all planes, radial bin against TOF
# bin: every TOF bin sees a different part of the object along the LORs.

if tof is not None:
    v = lor_desc.num_views // 2
    view_tof = to_numpy_array(xp.sum(data.prompts[v, ...], axis=1))  # (radial, TOF)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
    for a, t in zip(ax[:2], (c, off)):
        a.plot(y_np[..., t].sum(0), label="prompts")
        a.plot(yb_np[..., t].sum(0), label="model")
        a.set_title(f"plane {plane}, TOF bin {t}, sum over views")
        a.set_xlabel("radial bin")
        a.legend()
        a.grid(alpha=0.3)
    ax[2].imshow(view_tof.T, aspect="auto", cmap="Greys", origin="lower", interpolation="none")
    ax[2].set_xlabel("radial bin")
    ax[2].set_ylabel("TOF bin")
    ax[2].set_title(f"view {v}, sum over planes")
    fig.show()
