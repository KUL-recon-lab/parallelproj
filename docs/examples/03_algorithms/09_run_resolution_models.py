"""
Resolution models: image space and sinogram space
=================================================

:bdg-primary:`reconstruction` :bdg-secondary:`intermediate` :bdg-light:`CPU or GPU`

.. warning::

    **Fewer iterations in the documentation.**  The documentation is built on
    CPU-only machines with a limited build time (Read the Docs), so on a CPU
    this example runs only 5 instead of 40 epochs, and the results shown here
    are **not converged**.  When you run it yourself, use the full number: on a
    GPU this happens automatically; on a CPU set the environment variable
    ``PARALLELPROJ_EXAMPLES_FULL_ITERATIONS=1`` (or increase the number in the
    code).

The spatial resolution of a PET scanner is limited by several effects.  Some
are (nearly) the same everywhere in the field of view (FOV): the crystal
size, the positron range, the photon acollinearity and the positioning in
block detectors.  Others depend on the position: without depth of
interaction (DOI) information, photons that enter the crystals obliquely
are detected in a crystal next to the one they entered (**parallax**), so
the resolution degrades in the radial direction towards the edge of the
FOV, and the response is asymmetric (shifted).

This example simulates TOF data of a scanner with 80 cm diameter with such
a resolution model and reconstructs them with three forward models:

1. a **small image-based Gaussian** (only the shift-invariant image part of
   the simulation model): :math:`A = M P G_{\\mathrm{small}}`,
2. a wider shift-invariant **image-based Gaussian**, matched to the total
   resolution in the centre of the FOV: :math:`A = M P G`,
3. the **image + sinogram** model used to simulate the data:
   :math:`A = M R_{\\mathrm{sino}} P R_{\\mathrm{img}}` with the
   shift-variant :class:`.SinogramResolutionOperator`
   :math:`R_{\\mathrm{sino}}`.

(:math:`M`: attenuation, :math:`P`: projector.)  Point sources at
different distances from the centre in a warm background show how the
resolution of every model changes across the FOV; a hot (2:1) and a cold
disk show the recovery and the edge artefacts of resolution modelling.

**You will learn**

- how to combine an image-based and a sinogram-based resolution model in
  the forward model, also for subsets of views,
- how parallax (DOI) degrades and shifts point sources off-centre, and
  what an image-based Gaussian can and cannot correct,
- the side effects of resolution modelling (edge overshoot, slower
  convergence).

**Prerequisites:**
:ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem.py` (forward
model, subsets and OSEM).

.. note::

    To keep the documentation build short, the example is 2D (one ring).
    The models are simplified, but contain the major effects.  The sinogram kernel acts
    within a view (DOI also moves a few counts to neighbouring views, see
    :class:`.SinogramResolutionOperator`).
"""

# %%
# 0. Setup
# --------

from __future__ import annotations

from copy import copy

import matplotlib.pyplot as plt
import numpy as np

import parallelproj.operators
import parallelproj.pet_lors
import parallelproj.pet_scanners
import parallelproj.projectors
import parallelproj.tof
from parallelproj import to_numpy_array
from parallelproj._examples_utils import (
    EXAMPLE_COLORS,
    iterations_for_device,
    suggest_array_backend_and_device,
)
from parallelproj.functions import C2AffineObjective, NegPoissonLogL
from parallelproj.resolution import (
    doi_radial_kernel,
    mean_interaction_depth,
    sinogram_radial_positions,
)

xp, dev = suggest_array_backend_and_device()

# colormap of all images and kernel plots, e.g. "Greys", "magma", "inferno"
# or "viridis"
CMAP = "magma"

# %%
# 1. Scanner and LOR endpoints
# ----------------------------
#
# A regular polygon with 36 sides of 17 crystals (4 mm pitch, 20 mm deep
# LYSO, attenuation coefficient :math:`\mu` = 0.087/mm at 511 keV) and an
# inner diameter of 80 cm.  Without DOI information, where should the LOR
# endpoints lie?  The photons interact on average at a depth
#
# .. math::
#     \bar{d} = \frac{1}{\mu} - \frac{L}{e^{\mu L} - 1}
#
# behind the crystal face (:math:`L`: crystal depth, perpendicular
# incidence), here 7.2 mm.  We put the endpoints at that depth (a polygon
# with radius :math:`R + \bar{d}`): with endpoints on the crystal face the
# parallax response would be shifted towards the centre of the FOV by a few
# mm.  This is a cheap first-order correction; the remaining (asymmetric)
# blurring is modelled below.

face_radius = 400.0  # inner radius of the detector ring (mm)
crystal_depth = 20.0
mu_lyso = 0.087  # 1/mm
pitch = 4.0
d_mean = mean_interaction_depth(crystal_depth, mu_lyso)
print(f"mean interaction depth: {d_mean:.2f} mm")

scanner = parallelproj.pet_scanners.RegularPolygonPETScannerGeometry(
    xp,
    dev,
    radius=face_radius + d_mean,
    num_sides=36,
    num_lor_endpoints_per_side=17,
    lor_spacing=pitch,
    ring_positions=xp.asarray([0.0], device=dev),
    symmetry_axis=2,
)
lor_desc = parallelproj.pet_lors.RegularPolygonPETLORDescriptor(
    scanner,
    parallelproj.pet_lors.Michelogram(1, 0),
    radial_trim=120,  # 371 radial bins, FOV diameter 663 mm
    sinogram_order=parallelproj.pet_lors.SinogramSpatialAxisOrder.RVP,
)

# signed radial position of the bins: perpendicular distance of the LOR from
# the centre, averaged over the views (in a polygon, the radial positions of
# a radial bin differ slightly between the views)
s_rad = sinogram_radial_positions(lor_desc).mean(axis=0)
print(f"{lor_desc.num_views} views, {lor_desc.num_rad} radial bins, FOV radius {np.abs(s_rad).max():.0f} mm")

# %%
# 2. Resolution models
# --------------------
#
# **Sinogram model (radial kernel).**  For the LOR at radial position
# :math:`s`, both photons enter the crystals at an angle :math:`\theta`
# with :math:`\sin\theta \approx s / R` and interact at a depth along their
# path that is exponentially distributed (truncated at the back of the
# crystal).  Every interaction is assigned to the crystal "behind" it,
# i.e. to the LOR endpoint at the same polar angle.  We sample the radial
# position :math:`s'` of the resulting LOR (circular-ring approximation)
# and bin it: column :math:`j` of the kernel matrix is the distribution of
# :math:`s'` for :math:`s = s_j`.  The kernel is narrow in the centre, and
# wide and asymmetric towards the edge of the FOV.  A Gaussian with
# :math:`\sigma` = 1.2 mm in :math:`s` adds the shift-invariant effects on
# the LOR position (acollinearity, about 1.8 mm FWHM for 80 cm, and the
# positioning in block detectors).
#
# **Image model.**  A Gaussian with :math:`\sigma` = 1 mm for the crystal
# size and the positron range (F-18).
#
# In reality all these effects depend more or less on the position and the
# block geometry (see :class:`.SinogramResolutionOperator` and `issue #220 <https://github.com/KUL-recon-lab/parallelproj/issues/220>`_);
# this model is a simplified, but typical example.  The kernel is computed
# by :func:`.doi_radial_kernel` (and the endpoint depth by
# :func:`.mean_interaction_depth`).

k_sino = doi_radial_kernel(s_rad, face_radius, face_radius + d_mean, crystal_depth, mu_lyso, sigma=1.2)
sigma_img = 1.0  # mm
k_mean = k_sino.T @ s_rad / k_sino.sum(0)  # mean and std of every column
k_std = np.sqrt(k_sino.T @ s_rad**2 / k_sino.sum(0) - k_mean**2)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
for c, r in enumerate([0, 100, 200, 300]):
    j = int(np.argmin(np.abs(s_rad - r)))
    sl = slice(max(j - 15, 0), j + 16)
    ax[0].plot(s_rad[sl] - s_rad[j], k_sino[sl, j], ".-", color=EXAMPLE_COLORS[c], label=f"s = {s_rad[j]:.0f} mm")
ax[0].set_xlabel("s' - s (mm)")
ax[0].set_title("columns of the radial sinogram kernel", fontsize="medium")
ax[0].legend()
inner = (s_rad >= 0) & (s_rad < 0.97 * s_rad.max())  # without edge losses
ax[1].plot(s_rad[inner], k_std[inner], color=EXAMPLE_COLORS[0], label="std")
ax[1].plot(s_rad[inner], k_mean[inner] - s_rad[inner], color=EXAMPLE_COLORS[1], label="shift (mean - s)")
ax[1].set_xlabel("s (mm)")
ax[1].set_ylabel("mm")
ax[1].set_title("width and shift of the kernel columns", fontsize="medium")
ax[1].grid(True, alpha=0.3)
ax[1].legend()
fig.show()

# %%
# The kernel matrix ``k[out, in]`` itself: the full matrix (371 x 371
# radial bins) is a narrow band around the diagonal.  The zooms on
# 41 x 41 bins show the narrow kernel in the centre and the wider,
# asymmetric kernel near the edge of the FOV.  Applying it to a sinogram
# blurs every view along the radial axis (right: a narrow radial profile at
# s = 300 mm, e.g. of a point source, before and after the kernel).

fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), layout="constrained")
ax[0].imshow(k_sino, cmap=CMAP, vmax=0.3 * k_sino.max())
ax[0].set_title("full kernel matrix", fontsize="medium")
for a, r in zip(ax[1:3], [0, 300]):
    j = int(np.argmin(np.abs(s_rad - r)))
    sl = slice(j - 20, j + 21)
    a.imshow(
        k_sino[sl, sl],
        cmap=CMAP,
        extent=[j - 20.5, j + 20.5, j + 20.5, j - 20.5],
    )
    a.set_title(f"zoom at s = {s_rad[j]:.0f} mm", fontsize="medium")
for a in ax[:3]:
    a.set_xlabel("input radial bin")
    a.set_ylabel("output radial bin")
j = int(np.argmin(np.abs(s_rad - 300)))
sl = slice(j - 12, j + 13)
profile = np.exp(-0.5 * ((s_rad - s_rad[j]) / 1.0) ** 2)
profile /= profile.sum()
ax[3].plot(s_rad[sl], profile[sl], ".-", color=EXAMPLE_COLORS[0], label="profile")
ax[3].plot(s_rad[sl], (k_sino @ profile)[sl], ".-", color=EXAMPLE_COLORS[1], label="kernel @ profile")
ax[3].set_xlabel("s (mm)")
ax[3].set_title("a radial profile at s = 300 mm", fontsize="medium")
ax[3].legend()
fig.show()

# %%
# 3. Image grids, TOF and phantom
# -------------------------------
#
# Data and reconstructions use the same grid of 1 mm voxels, and the data
# are noise-free (below).  The image + sinogram model is then *exactly* the
# model of the simulation (an "inverse crime"): it shows the best a correct
# resolution model can do, without the effects of noise and discretisation,
# while the other two models are mismatched.  TOF: 200 ps FWHM
# (30 mm FWHM along the LOR).  The phantom is a warm ellipse (630 mm x 300 mm)
# (attenuation of water) with point sources (one voxel, 31 times the
# background) at 50 to 300 mm from the centre along x (the radial direction
# of the views with LORs along y), a hot (2:1) and a cold disk.

tof_params = parallelproj.tof.TOFParameters(
    num_tofbins=55, tofbin_width=12.0, sigma_tof=30.0 / 2.3548
)
n_vox = 680  # 1 mm voxels
proj = parallelproj.projectors.RegularPolygonPETProjector(
    lor_desc, img_shape=(n_vox, n_vox, 1), voxel_size=(1.0, 1.0, 1.0)
)

x_mm = np.arange(n_vox) - (n_vox - 1) / 2  # voxel centres (mm)
xf, yf = x_mm[:, None], x_mm[None, :]
body = (xf / 315) ** 2 + (yf / 150) ** 2 <= 1
phantom = np.where(body, 1.0, 0.0)
phantom[(xf + 110) ** 2 + (yf - 60) ** 2 <= 12**2] = 2.0  # hot disk (2:1)
phantom[(xf + 110) ** 2 + (yf + 60) ** 2 <= 15**2] = 0.25  # cold disk
point_x = np.array([50.5, 100.5, 150.5, 200.5, 250.5, 300.5])  # voxel centres
point_y = 0.5
point_activity = 30.0  # one voxel at 31 x the background


def voxel_index(pos_mm):
    return int(round(pos_mm + (n_vox - 1) / 2))


for px in point_x:
    phantom[voxel_index(px), voxel_index(point_y)] += point_activity
x_true = phantom

# attenuation (water); the attenuation sinogram has no TOF axis
att_sino = xp.exp(-proj(xp.asarray(0.0096 * body[:, :, None], dtype=xp.float32, device=dev)))
proj.tof_parameters = tof_params
num_tof = tof_params.num_tofbins

# %%
# 4. Forward models (also for subsets of views)
# ---------------------------------------------
#
# ``forward_model`` builds :math:`A` for the views of a subset.  The
# sinogram model gets the same ``views`` as the subset projector.
#
# Model 1 uses only the image Gaussian of the simulation model
# (:math:`\sigma` = 1 mm).  We do not reconstruct without any resolution
# model: with the Joseph projector, voxels (1 mm) much smaller than the
# spacing of the LORs in a view (about 2 mm) are missed by some LORs, so
# the sensitivity of a subset of views varies strongly from voxel to voxel
# (and can be zero), and the reconstruction shows sampling artefacts.  A
# Gaussian with :math:`\sigma` of about one voxel or more couples
# neighbouring voxels and removes these artefacts; a Gaussian with
# 1 mm FWHM is not enough.
#
# The shift-invariant Gaussian of model 2 has the width of the total response
# in the centre of the FOV: :math:`\sigma^2 = \sigma_{\mathrm{img}}^2 +
# \sigma_{\mathrm{sino}}^2(s = 0)` (about 1.6 mm).

j0 = int(np.argmin(np.abs(s_rad)))
var_sino_centre = np.sum(k_sino[:, j0] * (s_rad - np.sum(k_sino[:, j0] * s_rad)) ** 2)
sigma_gauss = float(np.sqrt(sigma_img**2 + var_sino_centre))
print(f"sigma of the shift-invariant Gaussian (model 2): {sigma_gauss:.2f} mm")

MODELS = {
    "small Gaussian": dict(img_sigma=sigma_img, sino=False),
    "image Gaussian": dict(img_sigma=sigma_gauss, sino=False),
    "image + sinogram": dict(img_sigma=sigma_img, sino=True),
}


def forward_model(p, img_sigma, sino, views=None, sl_non_tof=None):
    """A = M [R_sino] P [R_img] for the views of a subset (None: all views)"""
    p = copy(p)
    if views is not None:
        p.views = views
    att = att_sino if sl_non_tof is None else att_sino[sl_non_tof]
    ops = [
        parallelproj.operators.ElementwiseMultiplicationOperator(
            xp.broadcast_to(xp.expand_dims(att, axis=-1), p.out_shape)
        )
    ]
    if sino:
        ops.append(
            parallelproj.pet_lors.SinogramResolutionOperator(
                lor_desc,
                radial_kernel=xp.asarray(k_sino, dtype=xp.float32, device=dev),
                views=views,
                num_tof_bins=num_tof,
            )
        )
    ops.append(p)
    if img_sigma is not None:
        vs = [float(v) for v in p.voxel_size]
        ops.append(
            parallelproj.operators.GaussianFilterOperator(
                p.in_shape, sigma=[img_sigma / vs[0], img_sigma / vs[1], 0.0]
            )
        )
    return parallelproj.operators.CompositeLinearOperator(ops)


# %%
# 5. Simulated data
# -----------------
#
# The data are simulated with the image + sinogram model, plus a constant
# contamination (scatter and randoms) of 30 % of the mean of the trues.
# We reconstruct the **noise-free** data (the expectation): the differences
# between the models are then caused by the resolution models alone, not by
# noise.  With real (noisy) data, resolution modelling also changes the
# noise (smoother at the same number of iterations, but correlated over
# larger distances).

a_true = forward_model(proj, sigma_img, True)
trues = a_true(xp.asarray(x_true[:, :, None], dtype=xp.float32, device=dev))
contamination = xp.full(trues.shape, 0.3 * float(xp.mean(trues)), dtype=xp.float32, device=dev)
y = trues + contamination
print(f"TOF sinogram {tuple(y.shape)}")
del trues

# %%
# 6. OSEM
# -------
#
# OSEM (see :ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem.py`)
# with the same subsets, iterations and start image for all models.  Every
# subset update is the EM step written as a preconditioned gradient step
# of the subset negative Poisson log-likelihood :math:`f_k(x)`
# (:class:`.NegPoissonLogL` of :math:`A^k x + s^k`, a
# :class:`.C2AffineObjective`):
#
# .. math::
#     x^+ = x - \frac{x}{(A^k)^T 1} \nabla f_k(x).
#
# Wider resolution models slow down the convergence (high spatial
# frequencies are recovered slowly), so they need more iterations.

num_subsets = 34
num_epochs = iterations_for_device(dev, cpu=5, gpu=40, what="epochs")
views, slices = lor_desc.get_distributed_views_and_slices(num_subsets, 4)
_, slices_non_tof = lor_desc.get_distributed_views_and_slices(num_subsets, 3)
fov_mask = proj.fov_mask()


def osem(model):
    linops = [
        forward_model(proj, **MODELS[model], views=views[k], sl_non_tof=slices_non_tof[k])
        for k in range(num_subsets)
    ]
    proj.clear_cached_lor_endpoints()
    ones = xp.ones(proj.in_shape, dtype=xp.float32, device=dev)
    # subset data fidelities f_k (the contamination is positive: exact mode)
    fidelities = [
        C2AffineObjective(NegPoissonLogL(y[sl], exact=True), linops[k], contamination[sl])
        for k, sl in enumerate(slices)
    ]
    sens = [op.adjoint(xp.ones(op.out_shape, dtype=xp.float32, device=dev)) for op in linops]
    # voxels outside the FOV (no LOR) are not updated
    sens = [xp.where(sk > 0, sk, ones) for sk in sens]
    x = xp.where(fov_mask, ones, xp.zeros_like(ones))
    for it in range(num_epochs):
        print(f"{model}: epoch {it + 1:3d} / {num_epochs}", end="\r")
        for k in range(num_subsets):
            x = x - (x / sens[k]) * fidelities[k].gradient(x)
    print()
    return to_numpy_array(x)[:, :, 0]


recons = {model: osem(model) for model in MODELS}

# %%
# 7. Images
# ---------
#
# Top: the reconstructions.  Bottom: the reconstructions (and the ground
# truth) with the same Gaussian post-filter (:math:`\sigma` = 1.3 mm, 0.8 times
# the width of the image Gaussian of model 2), so that all images have the
# same additional blurring and can be compared directly.  The post-filter
# suppresses the highest frequencies, which the data barely determine,
# and reduces the ringing at edges and points, but not the concentric
# rings (their period of a few mm is wider than the filter).  All images
# use the same colour scale, from 0 to 3 (saturated in the points).
#
# With noise-free data and many iterations, the reconstructions with the
# two (mismatched) Gaussian models show **ringing**: concentric rings
# around the centre of the FOV and around the points and edges.  These
# models cannot explain the radial (parallax) blurring in the data, and the
# reconstruction tries to fit it with high-frequency structure.  The
# mismatch is the same function of the radial position in every view, so
# its back projection is (nearly) rotationally symmetric.  The image +
# sinogram model explains the data exactly and does not ring.


def smooth(img, sigma):
    g = parallelproj.operators.GaussianFilterOperator(
        proj.in_shape, sigma=[sigma / float(v) for v in proj.voxel_size[:2]] + [0.0]
    )
    return to_numpy_array(g(xp.asarray(img[:, :, None], dtype=xp.float32, device=dev)))[:, :, 0]


sigma_post = 0.8 * sigma_gauss  # the same post-filter for all images
smoothed = {"ground truth": smooth(x_true, sigma_post)}
smoothed.update({model: smooth(img, sigma_post) for model, img in recons.items()})

vmax = 3.0  # colour scale (0, 3) for the full images
ext = [-n_vox / 2, n_vox / 2, -n_vox / 2, n_vox / 2]  # mm
fig, ax = plt.subplots(2, 4, figsize=(15, 4.8), layout="constrained")
for c, (title, img) in enumerate([("ground truth", x_true), *recons.items()]):
    for r, (im, label) in enumerate([(img, ""), (smoothed[title], "post-filtered: ")]):
        a = ax[r, c]
        im_obj = a.imshow(im.T, cmap=CMAP, vmin=0, vmax=vmax, origin="lower", extent=ext)
        a.set_title(label + title, fontsize="medium")
        a.set_xlim(-340, 340)
        a.set_ylim(-160, 160)
        a.set_axis_off()
fig.colorbar(im_obj, ax=ax, location="right", shrink=0.8)
fig.show()

# %%
# Zoom on the point sources, without (first figure) and with the
# post-filter (second figure), 15 mm x 15 mm around every point, with
# the same colour scale for all panels of a figure (0 to 6 without and
# 0 to 3 with the post-filter).  With the small Gaussian, the points are
# wide and, off-centre, elongated in the radial
# direction (x).  The wider image Gaussian sharpens all points by the same
# amount: matched to the centre, it cannot remove the radial elongation
# off-centre.  The image + sinogram model recovers small, round points
# with the highest peak values everywhere.


def point_patch(img, px):
    i_x, i_y = voxel_index(px), voxel_index(point_y)
    return img[i_x - 7 : i_x + 8, i_y - 7 : i_y + 8]


def show_points(images, title, vmax_zoom):
    fig, ax = plt.subplots(len(images), len(point_x), figsize=(15, 8.5), layout="constrained")
    for c, px in enumerate(point_x):
        for r, (model, img) in enumerate(images.items()):
            im = ax[r, c].imshow(
                point_patch(img, px).T, cmap=CMAP, origin="lower", vmin=0, vmax=vmax_zoom
            )
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(f"point at x = {px:.0f} mm", fontsize="medium")
            if c == 0:
                ax[r, c].set_ylabel(model)
    fig.colorbar(im, ax=ax, location="right", shrink=0.8)
    fig.suptitle(title)
    fig.show()


show_points(recons, "reconstructions", vmax_zoom=6.0)
show_points({m: smoothed[m] for m in MODELS}, f"post-filtered (sigma = {sigma_post:.1f} mm)", vmax_zoom=3.0)

# %%
# Profiles along y through the centres of the cold and the hot disk
# (x = -110 mm), without (left) and with (right) the post-filter.  They show
# what the images above only hint at: the recovery in the disks (0.25 and 2
# in the truth) and the overshoot at their edges and at the edge of the
# body.  After the few epochs of the documentation build the three models
# differ mainly in the overshoot at the edge of the body, which is largest
# for the image + sinogram model; the differences grow with more epochs.

i_disk = voxel_index(-110.0)
in_profile = np.abs(x_mm) <= 160
fig, ax = plt.subplots(1, 2, figsize=(13, 4), layout="constrained", sharey=True)
for a, images, title in [
    (ax[0], {"ground truth": x_true, **recons}, "reconstructions"),
    (ax[1], smoothed, f"post-filtered (sigma = {sigma_post:.1f} mm)"),
]:
    for c, (name, img) in enumerate(images.items()):
        a.plot(
            x_mm[in_profile],
            img[i_disk, in_profile],
            color="k" if name == "ground truth" else EXAMPLE_COLORS[c - 1],
            lw=1.0 if name == "ground truth" else 1.3,
            label=name,
        )
    a.set_xlabel("y (mm)")
    a.set_title(title, fontsize="medium")
    a.grid(ls=":")
ax[0].set_ylabel("image value")
ax[0].set_ylim(0, 3)
ax[0].legend(fontsize="small")
fig.show()

# %%
# Summary
# -------
#
# - With only the small image Gaussian, the point sources are wide;
#   off-centre they are elongated radially (parallax).  With LOR endpoints on the crystal
#   face they would also be shifted towards the centre; putting the LOR
#   endpoints at the mean interaction depth removes most of the shift.
# - The image + sinogram model is the exact model of these (noise-free)
#   data; with real data it is only an approximation of the scanner, and
#   noise limits the resolution that can be recovered.
# - A shift-invariant image Gaussian sharpens the reconstruction
#   everywhere by the same amount.  Matched to the centre, it cannot
#   correct the radial parallax blurring off-centre.
# - The shift-variant sinogram model (plus a narrow image Gaussian)
#   recovers the resolution in the whole FOV -- if it matches the scanner.
#   Like all resolution models, it slows down the convergence and produces
#   edge overshoot, which grows with the number of iterations.
# - With noise-free data and many iterations, mismatched models ring
#   (concentric rings, edges, points): they cannot explain the parallax
#   blurring in the data.  A Gaussian post-filter reduces the finest
#   ringing.
# - With the Joseph projector, voxels much smaller than the LOR spacing
#   need an image-based Gaussian (about one voxel or wider) for a stable
#   reconstruction.
#
# .. seealso::
#
#    :class:`.SinogramResolutionOperator` and :class:`.GaussianFilterOperator`.
#
#    **Next:** :ref:`sphx_glr_auto_examples_04_listmode_algorithms_00_run_listmode_svrg_saga_em.py`
#    -- listmode SVRG and SAGA-EM with the relative difference prior.

# sphinx_gallery_thumbnail_number = 4
