"""
Direction-dependent prior weights for isotropic resolution
==========================================================

:bdg-primary:`reconstruction` :bdg-secondary:`advanced` :bdg-light:`GPU recommended`

In :ref:`sphx_glr_auto_examples_08_resolution_00_map_target_resolution.py`,
a spatially variant :math:`\\kappa` makes the *mean* transaxial resolution of
MAP reconstruction nearly uniform.  The resolution, however, stays
**anisotropic**: in the elliptical body it is worse in y than in x, and the
axial (z) resolution is about twice as fine as the transaxial resolution.
Post-smoothed OSEM is nearly isotropic, because its resolution comes mostly
from the isotropic post-filter.

A scalar :math:`\\kappa_j` scales the prior at voxel :math:`j` equally in all
directions.  Here we give every *direction* of the neighbour pairs its own
weight :footcite:p:`Stayman2000,Nuyts2003`, computed from the Fisher
information of groups of views (at the cost of one forward and one back
projection, like the scalar :math:`\\kappa`), and aim with a quadratic prior
at the same target resolution in x, y and z.

**You will learn**

- why the resolution of MAP reconstruction depends on the direction
  (central slice theorem), and how a direction-dependent quadratic prior can
  compensate this,
- how to compute direction-dependent Fisher information from groups of views,
- how to calibrate the axial weight with the local Fourier analysis of
  :mod:`parallelproj.resolution`.

**Runtime.** Six (nearly) converged MAP reconstructions of 200 ps TOF data:
a few minutes on a GPU, hours on a CPU.  Not executed in the online
documentation: run it yourself.  It needs ``utils.py`` from the same
directory.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_08_resolution_00_map_target_resolution.py`
(local impulse response, :math:`\\kappa`, probes).
"""

# %%
# 0. Setup
# --------

import time

import matplotlib.pyplot as plt
import numpy as np
from utils import LSF_BOX, PROBES, ResolutionPhantom, np_

from parallelproj._examples_utils import (
    iterations_for_device,
    suggest_array_backend_and_device,
)
from parallelproj.functions import PairwisePrior, QuadraticPotential
from parallelproj.operators import NeighbourDifference
from parallelproj.resolution import (
    beta_for_target_resolution,
    kappa_for_uniform_resolution,
    lir_spectra,
    measured_resolution,
    predicted_resolution,
)

xp, dev = suggest_array_backend_and_device()
T0 = time.time()

target_fwhm_mm = 6.0  # target resolution, now in x, y *and* z
window_fwhm_mm = 60.0  # window of the local Fourier analysis
kappa_filter_fwhm_mm = 8.0  # smoothing of the pilot image
osem_epochs = 10  # OSEM with 14 subsets
num_view_groups = 12  # groups of contiguous views (15 degrees each)
counts_low = 1e6  # count level of the noisy data (section 5)
num_evals = iterations_for_device(dev, cpu=5, gpu=75, what="L-BFGS-B evaluations")

# %%
# 1. Scanner, phantom, data and probes
# ------------------------------------
#
# The same 3D TOF scanner, elliptical body, noise-free data (3e7 counts) and
# probes as in the previous example.

ph = ResolutionPhantom(xp, dev, tof_ps=200.0, res_fwhm_mm=4.0, counts=3e7)
A, ybar, s, fov = ph.A, ph.ybar, ph.s, ph.fov
img_shape, voxel_size = ph.img_shape, ph.voxel_size
PROBE_VOX = ph.probe_voxels(PROBES, LSF_BOX)
names, centre = list(PROBES), PROBE_VOX["centre"]

# %%
# 2. Why the resolution depends on the direction
# ----------------------------------------------
#
# By the central slice theorem, a projection along the direction :math:`u`
# measures the frequencies perpendicular to :math:`u`.  So in the transaxial
# plane, the Fisher spectrum at voxel :math:`j` around the frequencies that
# set the resolution is
#
# .. math::
#
#     \hat F_j(k) \approx \frac{f_j(\varphi)}{|k|},
#
# where :math:`\varphi` is the direction of :math:`k` and :math:`f_j(\varphi)`
# the information of the LORs *perpendicular* to it (with TOF, below
# :math:`k_\mathrm{TOF}` the spectrum is flatter, but the frequencies that set
# a 6 mm resolution are far above).  In our body, LORs along x cross up to
# 260 mm of water, LORs along y at most 170 mm: :math:`f_j` is lower for
# frequencies along y, and the resolution in y is worse.
#
# A quadratic prior with pair weights :math:`w_{j,l}` for the neighbour
# offsets :math:`d_l` has, for small :math:`k`,
#
# .. math::
#
#     \hat H_j(k) \approx 4 \pi^2 |k|^2 \sum_l w_{j,l} |d_l|^2
#     \cos^2(\varphi - \psi_l) = 4 \pi^2 |k|^2 c_j(\varphi),
#
# with the direction :math:`\psi_l` of :math:`d_l`.  The response drops to one
# half where :math:`\hat F_j = \beta \hat H_j`, at
# :math:`k_{50}^3 = f_j(\varphi) / (4 \pi^2 \beta c_j(\varphi))`.  The
# resolution is isotropic if :math:`c_j(\varphi) \propto f_j(\varphi)`.
#
# **In-plane weights.**  We use the four in-plane neighbour directions
# :math:`\psi_l` = 0, 90, 45 and 135 degrees with inverse squared distance
# weights (so :math:`|d_l|^2` times the distance weight is the same for all
# four).  :math:`c_j(\varphi)` is then a constant plus terms in
# :math:`\cos 2 \varphi` and :math:`\sin 2 \varphi`.  We fit
# :math:`f_j(\varphi) \approx a_0 (1 + a \cos 2 \varphi + b \sin 2 \varphi)`
# and choose the direction factors
#
# .. math::
#
#     g_{j,l} = 1 + 2 (a \cos 2 \psi_l + b \sin 2 \psi_l),
#
# which give :math:`c_j(\varphi) \propto 1 + a \cos 2 \varphi + b \sin 2
# \varphi`.  The pair weights are :math:`\kappa_j \kappa_k g_{j,l}`, with the
# scalar :math:`\kappa_j^2 = F_{jj}` of the previous example (proportional to
# :math:`a_0`).
#
# **Axial weight.**  All LORs of this short scanner are nearly
# perpendicular to z, so they all measure axial frequencies: the Fisher
# spectrum along :math:`k_z` is much larger, and does not follow
# :math:`f_j(\varphi)/|k|`.  We use the axial neighbours only (no oblique
# ones), with one global weight :math:`g_z`, which we calibrate with the local
# Fourier analysis at the centre: the prior of the axial pairs alone sets the
# resolution along :math:`k_z`, the in-plane pairs alone that along
# :math:`k_x` and :math:`k_y`.
#
# The neighbourhood: four in-plane and one axial offset (every pair once).

NB = NeighbourDifference(
    img_shape,
    [(1, 0, 0), (0, 1, 0), (1, 1, 0), (1, -1, 0), (0, 0, 1)],
    voxel_size=voxel_size,
    distance_weighting="inverse_squared",
)
psi = np.array(
    [np.arctan2(o[1] * voxel_size[1], o[0] * voxel_size[0]) for o in NB.offsets]
)
in_plane = np.array([o[2] == 0 for o in NB.offsets])
print("offsets", NB.offsets, " directions (deg)", np.degrees(psi[in_plane]).round(1))

# %%
# 3. Direction-dependent Fisher information
# -----------------------------------------
#
# The pilot image is smoothed OSEM, as before.  ``ph.angular_fisher_diagonals``
# splits the views into ``num_view_groups`` groups of contiguous LOR
# directions :math:`\theta_g` and returns the Fisher diagonal
# :math:`A_g^T (A_g 1 / \bar y_g)` of each group; their sum is the scalar
# :math:`F_{jj}`.  A group measures the frequencies along
# :math:`\varphi_g = \theta_g + 90^\circ`, and the Fourier coefficients over
# the groups give :math:`a` and :math:`b`.


def pilot(y, s_):
    """OSEM image, pilot image x_s, body mask"""
    x_osem = ph.osem(y, s_, osem_epochs)
    x_s = xp.clip(ph.smooth(x_osem, kappa_filter_fwhm_mm), 0, None)
    return x_osem, x_s, x_s > 0.1 * xp.max(x_s)


def direction_factors(x_s, s_, obj):
    """scalar kappa and in-plane anisotropy (a, b) from the view groups"""
    F_g, theta = ph.angular_fisher_diagonals(x_s, s_, num_view_groups)
    F = sum(F_g)
    F_safe = xp.where(F > 0, F, 1.0)
    phi = theta + np.pi / 2  # frequency direction measured by each group
    a = sum(2 * float(np.cos(2 * p)) * Fg for p, Fg in zip(phi, F_g)) / F_safe
    b = sum(2 * float(np.sin(2 * p)) * Fg for p, Fg in zip(phi, F_g)) / F_safe
    a = xp.where(obj, a, 0.0)  # isotropic outside the body
    b = xp.where(obj, b, 0.0)
    return kappa_for_uniform_resolution(F, mask=obj), a, b


def pair_weights(a, b, g_z, in_plane_only=False, axial_only=False):
    """per-pair weights g_{j,l} (shape of D x)"""
    w = []
    for p, ip in zip(psi, in_plane):
        if ip:
            g = 1 + 2 * (a * float(np.cos(2 * p)) + b * float(np.sin(2 * p)))
            w.append(0.0 * g if axial_only else xp.clip(g, 0.05, None))
        else:
            w.append(
                xp.full(
                    img_shape,
                    0.0 if in_plane_only else g_z,
                    dtype=xp.float32,
                    device=dev,
                )
            )
    return xp.stack(w)


def quadratic(kappa, weights, beta):
    return PairwisePrior(
        QuadraticPotential(), neighbourhood=NB, kappa=kappa, weights=weights, beta=beta
    )


x_osem0, x_s0, obj0 = pilot(ybar, s)
kappa0, a0, b0 = direction_factors(x_s0, s, obj0)

# %%
# The anisotropy :math:`a` (x vs y) and :math:`b` (the diagonals) in the
# central plane: :math:`a > 0` means more information about frequencies
# along x than along y, so the prior must smooth more along x.

iz = img_shape[2] // 2
ext = [ph.coords[0][0], ph.coords[0][-1], ph.coords[1][0], ph.coords[1][-1]]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for ax, m, title in zip(axs, (a0, b0), ("a (x vs y)", "b (diagonals)")):
    im = ax.imshow(
        np_(m)[:, :, iz].T,
        origin="lower",
        cmap="RdBu_r",
        vmin=-0.5,
        vmax=0.5,
        extent=ext,
    )
    ax.set_title(title)
    ax.set_ylim(-100, 100)
fig.colorbar(im, ax=axs, shrink=0.8)
plt.show()

# %%
# **Calibration.**  :math:`\beta` from the in-plane prior and the target in
# x and y, then the axial weight :math:`g_z = \beta_z / \beta` from the axial
# prior and the target in z.  For comparison, the same neighbourhood with
# the scalar :math:`\kappa` only (all :math:`g = 1`), calibrated in x and y
# as in the previous example.

ones = xp.ones((len(NB.offsets), *img_shape), dtype=xp.float32, device=dev)
F_c, H_iso = lir_spectra(
    A,
    s,
    x_s0,
    quadratic(kappa0, ones, 1.0),
    centre,
    voxel_size,
    window_fwhm_mm=window_fwhm_mm,
)
_, H_xy = lir_spectra(
    A,
    s,
    x_s0,
    quadratic(kappa0, pair_weights(a0, b0, 0.0, in_plane_only=True), 1.0),
    centre,
    voxel_size,
    window_fwhm_mm=window_fwhm_mm,
)
_, H_z = lir_spectra(
    A,
    s,
    x_s0,
    quadratic(kappa0, pair_weights(a0, b0, 1.0, axial_only=True), 1.0),
    centre,
    voxel_size,
    window_fwhm_mm=window_fwhm_mm,
)
beta_iso = beta_for_target_resolution(F_c, H_iso, voxel_size, target_fwhm_mm)
beta_dir = beta_for_target_resolution(F_c, H_xy, voxel_size, target_fwhm_mm)
g_z = (
    beta_for_target_resolution(F_c, H_z, voxel_size, target_fwhm_mm, axes=(2,))
    / beta_dir
)
print(
    f"scalar kappa: beta {beta_iso:.3g};  directional: beta {beta_dir:.3g}, g_z {g_z:.3g}"
)
print("predicted (x, y, z) at the centre (mm):")
print("  scalar kappa", predicted_resolution(F_c, H_iso, beta_iso, voxel_size).round(2))
print(
    "  directional ",
    predicted_resolution(F_c, H_xy + g_z * H_z, beta_dir, voxel_size).round(2),
)

METHODS = {
    "OSEM + filter": None,
    "quadratic, scalar kappa": lambda kappa, a, b: quadratic(kappa, ones, beta_iso),
    "quadratic, directional": lambda kappa, a, b: quadratic(
        kappa, pair_weights(a, b, g_z), beta_dir
    ),
}

# %%
# **Predicted resolution at all probes**, for both MAP variants (one forward
# and one back projection per probe and method).

pred = {}
for method, make in METHODS.items():
    if make is not None:
        prior = make(kappa0, a0, b0)
        pred[method] = {}
        for k, v in PROBE_VOX.items():
            Fk, Hk = lir_spectra(
                A, s, x_s0, prior, v, voxel_size, window_fwhm_mm=window_fwhm_mm
            )
            pred[method][k] = predicted_resolution(Fk, Hk, 1.0, voxel_size)

# %%
# 4. Noise-free data: resolution per axis
# ---------------------------------------
#
# As in the previous example: reconstruct the data with and without the
# probes and measure the response at every probe.  The OSEM post-filter is
# calibrated on the measured transaxial resolution at the centre.  Filled
# markers: measured; open markers: predicted.

meas, resp = {}, {}
probes = ph.probe_image(PROBE_VOX, x_s0, 1.0)
for method, make in METHODS.items():
    t = time.time()
    if make is None:
        d = np_(
            ph.osem(ybar + A(ph.probe_image(PROBE_VOX, x_osem0, 1.0)), s, osem_epochs)
            - x_osem0
        )
        post_fwhm = ph.post_filter_for_target(d, centre, target_fwhm_mm, LSF_BOX)
        d = np_(ph.smooth(xp.asarray(d.astype(np.float32), device=dev), post_fwhm))
        print(f"{method}: post-filter {post_fwhm:.2f} mm  ({time.time() - t:.0f} s)")
    else:
        prior = make(kappa0, a0, b0)
        x_c = ph.solve(prior, ybar, s, xp.where(fov, x_s0, 0.0), num_evals)
        d = np_(ph.solve(prior, ybar + A(probes), s, x_c, num_evals) - x_c)
        print(f"{method}  ({time.time() - t:.0f} s)")
    resp[method] = d
    meas[method] = {
        k: measured_resolution(d, v, voxel_size, box=LSF_BOX)
        for k, v in PROBE_VOX.items()
    }

ph.show_resolution_per_axis(meas, names, target_fwhm_mm, pred=pred)
plt.show()

print(f"{'resolution x / y / z (mm)':26s}" + "".join(f"{k:>16s}" for k in names))
for method, m in meas.items():
    print(
        f"{method:26s}"
        + "".join(f"{m[k][0]:6.1f}{m[k][1]:5.1f}{m[k][2]:5.1f}" for k in names)
    )

# %%
# **The responses** (transaxial and coronal slices through every probe).

ph.show_responses(resp, PROBE_VOX)
plt.show()

# %%
# **Profiles** through the centre probe along x, y and z (normalised to the
# value at the probe).

ph.show_profiles(resp, centre)
plt.show()

# %%
# **What to look for.**
#
# - With the scalar :math:`\kappa`, y is blurrier than x where the body is
#   wide (left, right, hot) and z is about twice as fine.  The direction
#   factors bring x and y together there, and the axial weight brings z
#   close to the target at most probes.
# - **Equal MTF50 is not an equal shape.**  Along z, the Fisher spectrum is
#   nearly flat (every LOR measures axial frequencies) and the quadratic
#   prior grows like :math:`k_z^2`: the transfer function
#   :math:`1/(1 + c k_z^2)` belongs to a response that decays exponentially,
#   a sharp core on long tails (see the coronal slices and the z profile).
#   In-plane, :math:`\hat F \sim 1/|k|` gives :math:`1/(1 + c|k|^3)` and a
#   more compact response.  Matching the shape as well would need a prior
#   that grows faster along z.
# - The design assumes a locally shift-invariant system and the
#   :math:`\cos 2\varphi`, :math:`\sin 2\varphi` model of the angular
#   information; where the anisotropy is strong, the factors :math:`g` are
#   clipped.  The predicted resolution (open markers) is close to the target
#   at *every* probe: by the local model, the design works everywhere.  Where
#   the measurement (filled markers) departs from the prediction, the local
#   model itself fails: where the system changes within the extent of the
#   response (the small cold region, with other attenuation and activity
#   than its surroundings) and near the end of the image (the axial-end probe
#   is in the second plane; its z profile is cut off, for every method).  The
#   long axial tails of the directional design make it more sensitive to
#   both than the scalar :math:`\kappa`.
# - Running the MAP reconstructions with 200 instead of 75 L-BFGS-B
#   evaluations gives nearly the same responses: the differences are not
#   due to convergence.

# %%
# 5. Noisy data
# -------------
#
# Poisson data with ``counts_low`` counts.  The pilot image, :math:`\kappa`
# and the direction factors are computed from the noisy data; :math:`\beta`,
# :math:`g_z` and the OSEM post-filter are the ones from above.  Making the
# resolution isotropic changes how the noise is spread over the directions:
# compare the noise texture and the coefficient of variation in a uniform
# region.

fac = counts_low / 3e7
y = xp.asarray(
    np.random.default_rng(1).poisson(np_(fac * ybar)).astype(np.float32), device=dev
)
x_osem, x_s, obj = pilot(y, fac * s)
kappa, a, b = direction_factors(x_s, fac * s, obj)
images = {}
for method, make in METHODS.items():
    if make is None:
        images[method] = ph.smooth(x_osem, post_fwhm)
    else:
        images[method] = ph.solve(
            make(kappa, a, b), y, fac * s, xp.where(fov, x_s, 0.0), num_evals
        )
images = {
    k: np_(x) / (fac * ph.scale) for k, x in images.items()
}  # units of the true activity

uni = ph.regions()[0]
for method, x in images.items():
    r = meas[method]["background"]
    print(
        f"{method:26s} resolution x/y/z {r[0]:.1f}/{r[1]:.1f}/{r[2]:.1f} mm  CoV {x[uni].std() / x[uni].mean():.3f}"
    )

ph.show_images(images, PROBE_VOX["centre"][1])
plt.show()

# %%
# **Summary**
#
# - The resolution of MAP reconstruction depends on the direction: each
#   frequency is measured only by the LORs perpendicular to it.
# - Direction-dependent pair weights from groups of views (one forward and
#   one back projection, like the scalar :math:`\kappa`) can make a quadratic
#   prior give nearly the same resolution in x and y, and a calibrated axial
#   weight the same in z.
# - Post-smoothed OSEM gets an isotropic resolution for free (from the
#   isotropic post-filter); MAP needs such a design to match it.

print(f"total time {(time.time() - T0) / 60:.1f} min")

# %%
# References
# ----------
#
# .. footbibliography::
