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
:math:`\\bar y = m \\odot (A x + a)` by projecting the reference image of the
challenge (or the OSEM image of the data set), including the residuals
between the data and the model.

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

        python scripts/download_petric_data.py Siemens_mMR_NEMA_IQ --version 1 --outdir data

    and set ``dataset_dir`` below to its directory (or the environment
    variable ``PARALLELPROJ_PETRIC_DATASETDIR``).  All data sets of
    PETRIC 1 and 2 are supported, non-TOF and TOF.  The default, the NEMA
    image quality phantom of the Siemens mMR of PETRIC 1, is non-TOF (fast
    to reconstruct), has enough counts (:math:`3.2 \\cdot 10^7` prompts)
    for the MAP problem of the challenge, and its correction factors have
    no visible errors of the detector normalisation (section 6).  The
    PETRIC 2 versions of the phantom data sets have 10 to 100 times fewer
    counts.  The helpers in `petric_utils.py
    <https://github.com/KUL-recon-lab/parallelproj/blob/main/docs/examples/07_real_data/petric_utils.py>`_
    (download it next to this file) read the data and convert the units.
"""

# %%
# 0. Setup
# --------

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from parallelproj import to_numpy_array
from parallelproj._examples_utils import suggest_array_backend_and_device

from petric_utils import load_petric_data, show_images

xp, dev = suggest_array_backend_and_device()

# the directory of the data set: the environment variable
# PARALLELPROJ_PETRIC_DATASETDIR if it is set, otherwise the default below
# (adapt it to your download)
dataset_dir = Path(os.environ.get("PARALLELPROJ_PETRIC_DATASETDIR", "data/Siemens_mMR_NEMA_IQ"))

# %%
# 1. Read the data
# ----------------
#
# ``load_petric_data`` (``petric_utils.py``) reads the prompts, the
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

data = load_petric_data(dataset_dir, xp, dev)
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
# parallelproj units (STIR images divided by the x voxel size), through the
# hottest voxel.  The colour scale goes up to the maximum (nothing
# clipped); the square root (bottom rows) compresses the high dynamic
# range of e.g. the NEMA phantoms, so that hot spheres and background are
# both visible.

images = {"OSEM image": to_numpy_array(data.osem)}
if data.reference is not None:
    images["reference image"] = to_numpy_array(data.reference)
fig, _ = show_images(images, g)
fig.show()

# %%
# 5. Forward model
# ----------------
#
# The expected data :math:`\bar y = m \odot (A x) + m \odot a` of the
# reference image (the converged MAP solution of the challenge; the OSEM
# image of the data set if there is no reference) should match the prompts
# up to noise -- up to the small bias of the prior, which smooths the
# image.  We compare the plane of section 3, its profile summed over the
# views, the sums per view and per plane, and for TOF data the sum per TOF
# bin.
#
# This forward projection validates the geometry: wrong LORs, a rotated or
# mirrored sinogram or a wrong image origin show up as large differences.
# (Systematic differences of a few percent between the sums per view, as
# for the Mediso AnyScan and the mMR data, come from the data -- the
# normalisation and attenuation factors: STIR's forward projection agrees
# with parallelproj's to :math:`10^{-4}` and gives the same model.)

x_model = data.reference if data.reference is not None else data.osem
ybar = data.mult * proj(x_model) + data.contamination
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

# %%
# 6. Residuals
# ------------
#
# The relative residual :math:`(\sum y - \sum \bar y) / \sum \bar y` of
# the full sinogram, summed over the planes (left: view against radial
# bin) and over the views (middle: plane against radial bin; for TOF data
# also over the TOF bins), and the residual summed over the planes in
# units of its noise, :math:`(\sum y - \sum \bar y) / \sqrt{\sum \bar y}`
# (right: values well above 3 are not noise).  The sums average out the
# Poisson noise, so that systematic errors of the model -- of the
# correction factors :math:`m` and :math:`a` of the data set -- become
# visible as structure.  (Bins whose model is below :math:`10^{-3}` of the
# largest are not shown, e.g. the gaps between detectors.)
#
# **Reading the residuals.**  Typical patterns and their causes:
#
# - **Diagonal lines** in the sum over the planes (a lattice like that of
#   the detector gaps in :math:`m`): the LORs of one detector or module lie
#   on a diagonal of the view-radial plane, so the **detector
#   normalisation** is wrong.  This is a high-frequency error: reconstructions
#   turn it into streaks, which sharpen with the iterations.
# - **Horizontal stripes** in the sum over the views: the efficiencies of
#   single **planes** (axial normalisation) are wrong.
# - **A bow-tie**: a region bounded by two sine curves that cross at one
#   view.  It contains the LORs through a **straight structure** of the
#   attenuation map that is wrong (too strong, too weak or shifted): the
#   crossing is the view parallel to the structure, at its distance from
#   the centre.  If its tip touches the outline of the object, the
#   structure lies directly under the object: typically the **bed**.  On
#   PET/MR scanners the bed and the coils are invisible to the MR and are
#   added to the attenuation map from templates, a common source of such
#   errors.  The error is low-frequency: a smooth bias near the structure.
# - **Lines along the outline** of the object (a sine curve per edge): a
#   blurred edge of the image -- e.g. by the prior of a MAP reference --
#   or an attenuation map that is shifted with respect to the emission.
# - **Offsets in the tails** outside the object, where the data are only
#   randoms and scatter: a wrongly scaled scatter or randoms estimate.
#
# The PETRIC reference images solve the MAP problem with the same model,
# so such errors do not affect a comparison with them, but they limit how
# well any reconstruction can quantify the activity.
#
# Summing over all planes averages out the most noise.  To see whether a
# pattern is in the direct planes or only in the oblique segments, sum
# over the direct planes of segment 0 only: ``residual_planes = sl0``.

residual_planes = slice(None)  # all planes; sl0: the planes of segment 0
sum_tof = (3,) if tof is not None else ()
res_pl = [
    to_numpy_array(xp.sum(a[:, :, residual_planes, ...], axis=(2,) + sum_tof)).astype(np.float64)
    for a in (data.prompts, ybar)
]
res_vw = [to_numpy_array(xp.sum(a, axis=(0,) + sum_tof)).astype(np.float64) for a in (data.prompts, ybar)]


def relative_residual(y_sum, yb_sum):
    """(y - ybar) / ybar of sums, nan where ybar is (almost) 0"""
    ok = yb_sum > 1e-3 * yb_sum.max()
    return np.where(ok, (y_sum - yb_sum) / np.where(ok, yb_sum, 1.0), np.nan), ok


r_pl, ok_pl = relative_residual(*res_pl)  # (view, radial)
r_vw, ok_vw = relative_residual(*res_vw)  # (radial, plane)
z_pl = np.where(ok_pl, (res_pl[0] - res_pl[1]) / np.sqrt(np.where(ok_pl, res_pl[1], 1.0)), np.nan)

vr = max(0.01, float(np.nanpercentile(np.abs(np.concatenate([r_pl.ravel(), r_vw.ravel()])), 99)))
vz = max(3.0, float(np.nanpercentile(np.abs(z_pl), 99)))
cmap = plt.get_cmap("seismic").copy()
cmap.set_bad("0.8")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
pi = ax[0].imshow(r_pl, aspect="auto", cmap=cmap, vmin=-vr, vmax=vr, interpolation="none")
planes_label = "all planes" if residual_planes == slice(None) else "segment 0"
ax[0].set_title(f"relative residual, sum over {planes_label}")
ax[0].set_xlabel("radial bin")
ax[0].set_ylabel("view")
fig.colorbar(pi, ax=ax[0], location="bottom", shrink=0.8)
pi = ax[1].imshow(r_vw.T, aspect="auto", cmap=cmap, vmin=-vr, vmax=vr, interpolation="none")
ax[1].set_title("relative residual, sum over views")
ax[1].set_xlabel("radial bin")
ax[1].set_ylabel("plane")
fig.colorbar(pi, ax=ax[1], location="bottom", shrink=0.8)
pi = ax[2].imshow(z_pl, aspect="auto", cmap=cmap, vmin=-vz, vmax=vz, interpolation="none")
ax[2].set_title(f"residual / noise std, sum over {planes_label}")
ax[2].set_xlabel("radial bin")
ax[2].set_ylabel("view")
fig.colorbar(pi, ax=ax[2], location="bottom", shrink=0.8)
fig.suptitle(f"{data.name}: (prompts - model) of the {'reference' if data.reference is not None else 'OSEM'} image")
fig.show()
