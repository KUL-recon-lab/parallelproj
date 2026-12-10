"""
Resolution models: image space and sinogram space
=================================================

:bdg-primary:`reconstruction` :bdg-secondary:`intermediate` :bdg-light:`CPU or GPU`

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
different distances from the centre in a warm background show the
resolution (radial and tangential) and the position bias of every model;
hot and cold disks show the recovery and the edge artefacts of resolution
modelling.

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

    To keep the documentation build short, the example is 2D (one ring)
    and runs **fewer iterations on the CPU** than on a GPU.  The models are
    simplified, but contain the major effects.  The sinogram kernel acts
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

xp, dev = suggest_array_backend_and_device()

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
d_mean = 1 / mu_lyso - crystal_depth / np.expm1(mu_lyso * crystal_depth)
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
    radial_trim=150,
    sinogram_order=parallelproj.pet_lors.SinogramSpatialAxisOrder.RVP,
)

# signed radial position of the bins: perpendicular distance of the LOR from
# the centre, averaged over the views (in a polygon, the radial positions of
# a radial bin differ slightly between the views)
ep = to_numpy_array(scanner.all_lor_endpoints)[:, :2].astype(np.float64)
p1 = ep[to_numpy_array(lor_desc.start_in_ring_index)]
p2 = ep[to_numpy_array(lor_desc.end_in_ring_index)]
d12 = p2 - p1
s_views = (d12[..., 0] * p1[..., 1] - d12[..., 1] * p1[..., 0]) / np.linalg.norm(d12, axis=-1)
s_rad = s_views.mean(axis=0)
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
# :math:`\sigma` = 0.9 mm in :math:`s` adds the shift-invariant effects on
# the LOR position (acollinearity, about 1.8 mm FWHM for 80 cm, and the
# positioning in block detectors).
#
# **Image model.**  A Gaussian with :math:`\sigma` = 1 mm for the crystal
# size and the positron range (F-18).
#
# In reality all these effects depend more or less on the position and the
# block geometry (see :class:`.SinogramResolutionOperator` and issue #220);
# this model is a simplified, but typical example.


def doi_radial_kernel(s, r_face, r_ep, depth, mu, sigma_s, num_samples=4000, seed=0):
    """radial kernel matrix k[out, in] for the radial positions s (sampled)"""
    rng = np.random.default_rng(seed)
    k = np.zeros((s.size, s.size))
    order = np.argsort(s)
    s_sorted = s[order]
    for j, sj in enumerate(s):
        h = np.sqrt(r_face**2 - sj**2)  # LOR direction: y, entry points (sj, +-h)
        l_max = depth * r_face / h  # path length through the crystal
        p_det = -np.expm1(-mu * l_max)
        l1, l2 = -np.log1p(-rng.random((2, num_samples)) * p_det) / mu
        phi1 = np.arctan2(h + l1, sj)  # polar angles of the interaction points
        phi2 = np.arctan2(-(h + l2), sj)
        s_new = r_ep * np.cos(0.5 * (phi1 - phi2))  # LOR between the endpoints
        s_new += sigma_s * rng.standard_normal(num_samples)
        # linear interpolation onto the radial bins
        i = np.clip(np.searchsorted(s_sorted, s_new) - 1, 0, s.size - 2)
        f = np.clip((s_new - s_sorted[i]) / (s_sorted[i + 1] - s_sorted[i]), 0, 1)
        col = np.bincount(i, 1 - f, s.size) + np.bincount(i + 1, f, s.size)
        k[order, j] = col / num_samples
    return k


k_sino = doi_radial_kernel(s_rad, face_radius, face_radius + d_mean, crystal_depth, mu_lyso, sigma_s=0.9)
sigma_img = 1.0  # mm
k_mean = k_sino.T @ s_rad / k_sino.sum(0)  # mean and std of every column
k_std = np.sqrt(k_sino.T @ s_rad**2 / k_sino.sum(0) - k_mean**2)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
for c, r in enumerate([0, 100, 200, 250]):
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
# The kernel matrix ``k[out, in]`` itself: the full matrix (311 x 311
# radial bins) is a narrow band around the diagonal.  The zooms on
# 41 x 41 bins show the narrow kernel in the centre and the wider,
# asymmetric kernel near the edge of the FOV.  Applying it to a sinogram
# blurs every view along the radial axis (right: a narrow radial profile at
# s = 250 mm, e.g. of a point source, before and after the kernel).

fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), layout="constrained")
ax[0].imshow(k_sino, cmap="Greys", vmax=0.3 * k_sino.max())
ax[0].set_title("full kernel matrix", fontsize="medium")
for a, r in zip(ax[1:3], [0, 250]):
    j = int(np.argmin(np.abs(s_rad - r)))
    sl = slice(j - 20, j + 21)
    a.imshow(
        k_sino[sl, sl],
        cmap="Greys",
        extent=[j - 20.5, j + 20.5, j + 20.5, j - 20.5],
    )
    a.set_title(f"zoom at s = {s_rad[j]:.0f} mm", fontsize="medium")
for a in ax[:3]:
    a.set_xlabel("input radial bin")
    a.set_ylabel("output radial bin")
j = int(np.argmin(np.abs(s_rad - 250)))
sl = slice(j - 12, j + 13)
profile = np.exp(-0.5 * ((s_rad - s_rad[j]) / 1.0) ** 2)
profile /= profile.sum()
ax[3].plot(s_rad[sl], profile[sl], ".-", color=EXAMPLE_COLORS[0], label="profile")
ax[3].plot(s_rad[sl], (k_sino @ profile)[sl], ".-", color=EXAMPLE_COLORS[1], label="kernel @ profile")
ax[3].set_xlabel("s (mm)")
ax[3].set_title("a radial profile at s = 250 mm", fontsize="medium")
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
# (30 mm FWHM along the LOR).  The phantom is a wide warm ellipse
# (attenuation of water) with point sources at 0 to 250 mm from the centre
# along x (the radial direction of the views with LORs along y), a hot
# and a cold disk.

tof_params = parallelproj.tof.TOFParameters(
    num_tofbins=55, tofbin_width=12.0, sigma_tof=30.0 / 2.3548
)
n_vox = 580  # 1 mm voxels
proj = parallelproj.projectors.RegularPolygonPETProjector(
    lor_desc, img_shape=(n_vox, n_vox, 1), voxel_size=(1.0, 1.0, 1.0)
)

x_mm = np.arange(n_vox) - (n_vox - 1) / 2  # voxel centres (mm)
xf, yf = x_mm[:, None], x_mm[None, :]
body = (xf / 275) ** 2 + (yf / 150) ** 2 <= 1
phantom = np.where(body, 1.0, 0.0)
phantom[(xf + 110) ** 2 + (yf - 60) ** 2 <= 12**2] = 4.0  # hot disk
phantom[(xf + 110) ** 2 + (yf + 60) ** 2 <= 15**2] = 0.25  # cold disk
point_x = np.array([0.5, 60.5, 120.5, 180.5, 250.5])  # voxel centres
point_y = 0.5
point_activity = 100.0  # activity of a point / activity of 1 mm^2 background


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
# \sigma_{\mathrm{sino}}^2(s = 0)` (about 1.4 mm).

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
num_epochs = iterations_for_device(dev, cpu=10, gpu=40, what="epochs")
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
# truth) with the same Gaussian post-filter (:math:`\sigma` = 1.6 mm, the
# width of the image Gaussian of model 2), so that all images have the
# same additional blurring and can be compared directly.  The post-filter
# suppresses the highest frequencies, which the data barely determine,
# and reduces the ringing at edges and points, but not the concentric
# rings (their period of a few mm is wider than the filter).  Same colour
# scale for all images (saturated in the point sources).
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


sigma_post = sigma_gauss  # the same post-filter for all images
smoothed = {"ground truth": smooth(x_true, sigma_post)}
smoothed.update({model: smooth(img, sigma_post) for model, img in recons.items()})

vmax = 2.5 * float(np.median(x_true[x_true > 0]))
ext = [-n_vox / 2, n_vox / 2, -n_vox / 2, n_vox / 2]  # mm
fig, ax = plt.subplots(2, 4, figsize=(15, 4.8), layout="constrained")
for c, (title, img) in enumerate([("ground truth", x_true), *recons.items()]):
    for r, (im, label) in enumerate([(img, ""), (smoothed[title], "post-filtered: ")]):
        a = ax[r, c]
        a.imshow(im.T, cmap="Greys", vmin=0, vmax=vmax, origin="lower", extent=ext)
        a.set_title(label + title, fontsize="medium")
        a.set_xlim(-285, 285)
        a.set_ylim(-150, 150)
        a.set_axis_off()
fig.show()

# %%
# Zoom on the point sources, without (first figure) and with the
# post-filter (second figure), 15 mm x 15 mm around every point.  All
# panels of a figure have the same colour scale, from 0 to the highest
# value in the figure.  With the small
# Gaussian, the points are wide and, off-centre, elongated in the radial
# direction (x).  The wider image Gaussian sharpens all points by the same
# amount: matched to the centre, it cannot remove the radial elongation
# off-centre.  The image + sinogram model recovers small, round points
# with the highest peak values everywhere.


def point_patch(img, px):
    i_x, i_y = voxel_index(px), voxel_index(point_y)
    return img[i_x - 7 : i_x + 8, i_y - 7 : i_y + 8]


def show_points(images, title):
    vmax_points = max(float(point_patch(img, px).max()) for img in images.values() for px in point_x)
    fig, ax = plt.subplots(len(images), len(point_x), figsize=(13, 8.5), layout="constrained")
    for c, px in enumerate(point_x):
        for r, (model, img) in enumerate(images.items()):
            im = ax[r, c].imshow(
                point_patch(img, px).T, cmap="Greys", origin="lower", vmin=0, vmax=vmax_points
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


show_points(recons, "reconstructions")
show_points({m: smoothed[m] for m in MODELS}, f"post-filtered (sigma = {sigma_post:.1f} mm)")

# %%
# 8. Resolution and position of the point sources
# -----------------------------------------------
#
# FWHM of the radial (x) and tangential (y) profiles through every point
# (background subtracted, linear interpolation at half maximum), the
# radial width as the standard deviation (second moment of the profile
# within +-10 mm, which also captures wide tails that the FWHM misses), and
# the shift of the radial centroid from the true position.


def fwhm(profile, dx=1.0):
    p = profile - np.median(np.r_[profile[:3], profile[-3:]])
    m = int(np.argmax(p))
    half = 0.5 * p[m]
    left = m - np.argmax(p[m::-1] < half)
    right = m + np.argmax(p[m:] < half)
    x_l = left + (half - p[left]) / (p[left + 1] - p[left])
    x_r = right - 1 + (p[right - 1] - half) / (p[right - 1] - p[right])
    return dx * (x_r - x_l)


stats = {}
for model, img in recons.items():
    rows = []
    for px in point_x:
        i, jy = voxel_index(px), voxel_index(point_y)
        patch = img[i - 10 : i + 11, jy - 10 : jy + 11]
        ci, cj = np.unravel_index(np.argmax(patch), patch.shape)
        rad, tan = patch[:, cj], patch[ci, :]
        # centroid and std of the radial profile (background subtracted)
        w = np.clip(rad - np.median(np.r_[rad[:3], rad[-3:]]), 0, None)
        xr = x_mm[i - 10 : i + 11]
        centroid = np.sum(w * xr) / np.sum(w)
        std = np.sqrt(np.sum(w * (xr - centroid) ** 2) / np.sum(w))
        rows.append((fwhm(rad), std, fwhm(tan), centroid - px))
    stats[model] = np.array(rows)
    print(f"{model:16s} " + "  ".join(
        f"x={px:3.0f}: rad FWHM {a:3.1f} std {b:3.1f}, tan FWHM {c:3.1f}, shift {d:+4.1f}"
        for px, (a, b, c, d) in zip(point_x, rows)))

titles = ["radial FWHM (mm)", "radial std (mm)", "tangential FWHM (mm)", "radial shift (mm)"]
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8), layout="constrained")
for c, (model, st) in enumerate(stats.items()):
    for a, k, title in zip(ax, range(4), titles):
        a.plot(point_x, st[:, k], "o-", color=EXAMPLE_COLORS[c], label=model)
        a.set_title(title, fontsize="medium")
        a.set_xlabel("distance from the centre (mm)")
        a.grid(True, alpha=0.3)
ax[0].legend()
fig.show()

# %%
# With the small Gaussian, the radial width grows with the distance from
# the centre (parallax).  Off-centre the point is not a blurred Gaussian
# but a peak on wide, streaky tails (the mismatched model puts part of the
# parallax blurring into artefacts), so its FWHM underestimates the
# blurring; the standard deviation shows it.  The wider image Gaussian
# gives smooth points, wider off-centre.  With the image + sinogram model
# the width stays nearly constant.  The tangential FWHM is
# hardly affected by parallax.  The shifts are small (below 1 mm) because
# the LOR endpoints lie at the mean interaction depth.

# %%
# 9. Hot and cold disks: recovery and edge artefacts
# --------------------------------------------------
#
# Profiles through the hot (y = +60 mm) and the cold disk (y = -60 mm),
# of the reconstructions (solid) and the post-filtered reconstructions
# (dashed).
# Resolution modelling gives steeper edges, but it also tends to produce an
# **overshoot at the edges** (Gibbs-like ringing): the forward model blurs,
# so the data carry little information about the highest frequencies of a
# sharp edge, and they are recovered with the wrong amplitude.  This edge
# artefact grows with the width of the modelled resolution and with the
# number of iterations.  The post-filter (dashed) reduces it.

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained", sharey=True)
for a, yd, title in zip(ax, [60.0, -60.0], ["hot disk", "cold disk"]):
    jy = voxel_index(yd)
    sl = slice(voxel_index(-150), voxel_index(-70))
    a.step(x_mm[sl], x_true[sl, jy], where="mid", color="k", lw=2, label="ground truth")
    for c, (model, img) in enumerate(recons.items()):
        a.plot(x_mm[sl], img[sl, jy], "-", color=EXAMPLE_COLORS[c], label=model)
        a.plot(x_mm[sl], smoothed[model][sl, jy], "--", color=EXAMPLE_COLORS[c], lw=1, label=f"{model}, post-filtered")
    a.set_title(f"{title}, profile along x at y = {yd:.0f} mm", fontsize="medium")
    a.set_xlabel("x (mm)")
ax[1].legend(fontsize="small", loc="lower left", bbox_to_anchor=(1.01, 0.0))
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

# sphinx_gallery_thumbnail_number = 4
