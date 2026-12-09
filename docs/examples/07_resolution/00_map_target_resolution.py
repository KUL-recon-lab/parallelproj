"""
MAP reconstruction at a uniform, isotropic target resolution
============================================================

:bdg-primary:`reconstruction` :bdg-secondary:`advanced` :bdg-light:`GPU recommended`

A smoothing prior trades noise for resolution, but the resolution it gives
is not set by :math:`\\beta` alone.  It also depends on how much information
the data carry about each voxel (less in the middle of an attenuating body,
in hot regions and near the axial ends of the scanner) and on the
**direction**: every spatial frequency is measured only by the lines of
response (LORs) perpendicular to it.  With a constant :math:`\\beta`, MAP
reconstruction is therefore sharper in some places and directions than in
others.

This example designs a quadratic prior and a Gaussian post-filter such that
MAP reconstruction reaches the same **target resolution** (6 mm FWHM) in x,
y and z at every position, predicts the resolution from the local Fisher
information :footcite:p:`Fessler1996,Qi2000`, and checks it by measuring
the response to small probes in a 3D torso phantom with arms, lungs, spine,
a hot heart and a liver.

**You will learn**

- how to **predict** the resolution of a MAP reconstruction (local impulse
  response, LIR) and **measure** it with probes,
- how to make it **uniform** with spatially variant prior weights
  :math:`\\kappa` :footcite:p:`Fessler1996` and **isotropic** with
  direction-dependent pair weights :footcite:p:`Stayman2000,Nuyts2003`,
- how to calibrate :math:`\\beta`, the axial prior weight and the
  post-filter for a target resolution with :mod:`parallelproj.resolution`,
- the pros and cons compared to post-smoothed MLEM.

**Runtime.** Five (nearly) converged MAP reconstructions of 200 ps TOF data
(L-BFGS-B, 100 evaluations each) and a few minutes of calibration: on a GPU
about 5 minutes for the brain scanner and about 25 minutes for the body
scanner (about 430 million TOF data bins), but hours on a CPU.  It is not
executed in the online
documentation: run it yourself.  It needs the helpers in ``utils.py``
(scanner, phantom, OSEM, the MAP solver, probes and figures) from the same
directory.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem.py` (OSEM, the
forward model) and
:ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py` (priors,
:math:`\\kappa`).
"""

# %%
# 0. Setup
# --------

import builtins
import math
import time

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Path3DCollection
from utils import (
    LSF_BOX,
    ResolutionPhantom,
    map_lbfgsb,
    np_,
    osem,
    show_images,
    show_profiles,
    show_resolution_per_axis,
    show_responses,
)

from parallelproj._examples_utils import (
    iterations_for_device,
    suggest_array_backend_and_device,
)
from parallelproj.functions import PairwisePrior, QuadraticPotential
from parallelproj.operators import NeighbourDifference
from parallelproj.resolution import (
    axial_weight_for_isotropic_resolution,
    beta_for_target_resolution,
    gaussian_filter_transfer,
    kappa_for_uniform_resolution,
    lir_spectra,
    measured_resolution,
    post_filter_for_target_resolution,
    predicted_resolution,
)

xp, dev = suggest_array_backend_and_device()
T0 = time.time()

target_fwhm_mm = 6.0  # target resolution in x, y and z
voxel_mm = target_fwhm_mm / 3  # see section 7

# scanner: change these to simulate other scanners (see section 7 for which
# targets are reachable).
# - "body": a torso with arms in a 600 mm diameter scanner of 11.5 cm axial
#   FOV, LORs up to 10 degrees from the transaxial plane;
# - "brain": a head in a 300 mm diameter scanner of 30 cm axial FOV without a
#   ring-difference limit: LORs up to 45 degrees at the axial centre, but
#   (nearly) transaxial ones only near the axial ends.  The data are about
#   as large as for "body".
scanner = "body"
phantom, radius_mm, axial_fov_mm, acceptance_deg = {
    "body": ("torso", 300.0, 115.0, 10.0),  # radius >= 255 mm, FOV >= 114 mm
    "brain": ("head", 150.0, 300.0, 45.0),  # radius >= 110 mm, FOV >= 290 mm
}[scanner]
res_fwhm_mm = 4.0  # FWHM of the resolution model (data and reconstruction)
crystal_pitch_mm = 16 / 3  # transaxial sampling: LOR endpoint spacing
ring_spacing_mm = 5.0  # axial sampling
tof_ps = 200.0  # TOF FWHM (0: non-TOF)
num_rings = math.ceil(axial_fov_mm / ring_spacing_mm) + 1
# ring differences up to the acceptance angle (21 for the default scanner):
# the data grow only linearly with the axial length
max_ring_difference = min(
    num_rings - 1,
    round(math.tan(math.radians(acceptance_deg)) * 2 * radius_mm / ring_spacing_mm),
)

map_fraction = 0.6  # the MAP stage alone aims at 0.6 x the target
alpha_z = 0.75  # axial pairs at distance 2 (section 3)
window_fwhm_mm = 60.0  # window of the local Fourier analysis
pilot_fwhm_mm = 8.0  # smoothing of the pilot image
osem_epochs = 10  # pilot: OSEM
num_subsets = 14
num_view_groups = 12  # groups of contiguous views (15 degrees each)
counts_low = 1e7  # count level of the noisy data (section 6)
# closer to the scanner resolution, the MAP stage must recover more of the
# high frequencies, which converge last (section 7)
num_evals = iterations_for_device(
    dev,
    cpu=5,
    gpu=100 if target_fwhm_mm >= 1.5 * res_fwhm_mm else 300,
    what="L-BFGS-B evaluations",
)
if target_fwhm_mm < 1.25 * res_fwhm_mm:
    print(
        f"WARNING: a target of {target_fwhm_mm} mm is less than 1.25 x the "
        f"resolution model ({res_fwhm_mm} mm): expect very slow convergence "
        "and strong noise (section 7)"
    )

# %%
# 1. Scanner, phantom, data and probes
# ------------------------------------
#
# A 3D TOF scanner (by default: 600 mm diameter, crystals of 16/3 mm,
# 24 rings of 5 mm: an axial FOV of 11.5 cm, ring differences up to 21, i.e.
# an axial acceptance of 10 degrees, 200 ps TOF, 4 mm FWHM resolution model;
# all set in section 0) and an elliptical torso
# (340 x 190 mm, tapering along z) with arms, spine, a hot heart, lungs that
# end in the lower part of the FOV with a liver below them, and a small hot
# lesion at the edge of a lung.  The voxels are isotropic, a third of the
# target (2 mm, see section 7).  The data are noise free (3e7 expected counts),
# with scatter and randoms.
#
# With ``scanner = "brain"`` (section 0) it is instead a 300 mm diameter
# scanner with an axial FOV of 30 cm and no ring-difference limit, and a head
# (skull, grey and white matter, cold ventricles, basal ganglia, cerebellum,
# a small hot lesion) and neck that fill the FOV.  At the axial centre, LORs
# up to 45 degrees from the transaxial plane are measured, near the axial
# ends almost only transaxial ones: the axial information changes much more
# along z than in the body scanner.  The probes then sit in white and grey
# matter, next to a ventricle, in the cerebellum and the neck, and 2 rings
# from both axial ends.  Even there, a single axial weight :math:`g_z`
# (calibrated at the centre) suffices: on a GPU, all probes measured
# 6.0-6.1 mm in x, y and z.
#
# The **probes** are single voxels with 1 x the local activity of the pilot
# image (section 3), added to the image and projected.  The difference of the
# reconstructions with and without the probes is the response of the
# reconstruction at every probe position :footcite:p:`Fessler1996`.  They
# sit in very different places: next to the heart, in a lung (also near its
# base), in the lesion, next to the spine, in an arm, at the body edge, in
# the liver, and in a plane 2 rings inside the last ring of the scanner.

ph = ResolutionPhantom(
    xp,
    dev,
    voxel_mm=voxel_mm,
    tof_ps=tof_ps,
    res_fwhm_mm=res_fwhm_mm,
    crystal_pitch_mm=crystal_pitch_mm,
    radius_mm=radius_mm,
    num_rings=num_rings,
    ring_spacing_mm=ring_spacing_mm,
    max_ring_difference=max_ring_difference,
    phantom=phantom,
)
A, ybar, s, fov = ph.A, ph.ybar, ph.s, ph.fov
A_sub, sub_slices = ph.subset_models(num_subsets)  # for OSEM
img_shape, voxel_size = ph.img_shape, ph.voxel_size
PROBE_VOX = ph.probe_voxels(ph.probes, LSF_BOX)
names, centre = list(PROBE_VOX), PROBE_VOX["centre"]
print(f"image {img_shape}, voxel {voxel_size} mm, data {ph.data_shape}")

fig = plt.figure(figsize=(6, 6), layout="constrained")
ax = fig.add_subplot(projection="3d")
ph.proj.show_geometry(ax, alpha=0.3)
for c in ax.collections:  # small grey crystals, to see the FOV inside
    if isinstance(c, Path3DCollection):
        c.set_color("0.6")
        c.set_sizes([0.5])
ax.view_init(elev=20, azim=-60)
ax.set_title(
    f"{2 * radius_mm:.0f} mm diameter, {num_rings} rings of "
    f"{ring_spacing_mm:.3g} mm, crystals of {crystal_pitch_mm:.3g} mm",
    fontsize="medium",
)
fig.show()

# %%
# The crystals (LOR endpoints, grey) of the scanner and the image field of
# view (red box); change the diameter, axial length, crystal pitch and ring
# spacing in section 0 to see other scanners.  The phantom:

fig = show_images(
    {"activity": ph.x_true_np, "attenuation (1/mm)": ph.mu_np},
    ph.coords,
    **ph.slices_mm,
    probes=ph.probes,
)
fig.show()

# %%
# 2. Why the resolution of MAP varies, and how to fix it
# ------------------------------------------------------
#
# The local impulse response of the (quadratic approximation of the) MAP
# problem at voxel :math:`j` has, locally, the transfer function
#
# .. math::
#
#     T_j(k) = \frac{\hat F_j(k)}{\hat F_j(k) + \beta \hat H_j(k)},
#
# with the Fourier transforms of the columns of the Fisher information
# :math:`F = A^T \operatorname{diag}(1/\bar y) A` and of the Hessian
# :math:`H` of the prior at voxel :math:`j`; its inverse Fourier transform is
# the predicted response.  We quote the resolution as the full width at half
# maximum (FWHM) of the profiles of the response through its peak along x, y
# and z, the width one sees in the images (``measure="halfmax"`` in
# :mod:`parallelproj.resolution`; the default there, the FWHM of the Gaussian
# with the same MTF50, can be much smaller than the visible width of a MAP
# response).  Three things make the resolution vary, and three parts of the
# design compensate them:
#
# - **Amount of information.**  :math:`\hat F_j` scales with the Fisher
#   diagonal :math:`F_{jj}`, which varies by orders of magnitude over the
#   image.  Pair weights :math:`\kappa_j \kappa_k` with
#   :math:`\kappa_j^2 = F_{jj}` scale :math:`\hat H_j` the same way
#   :footcite:p:`Fessler1996`.  This makes the *mean* resolution uniform, but
#   not the resolution in every direction.
# - **Direction in the transaxial plane.**  By the central slice theorem, a
#   projection along the direction :math:`u` measures the frequencies
#   perpendicular to :math:`u`.  Around the frequencies that set the
#   resolution, :math:`\hat F_j(k) \approx f_j(\varphi) / |k|`, where
#   :math:`f_j(\varphi)` is the information of the LORs perpendicular to the
#   frequency direction :math:`\varphi`.  In our torso, LORs along x cross up
#   to 340 mm of tissue, LORs along y at most 190 mm: there is less
#   information about the frequencies along y, so the resolution in y is
#   worse.  A quadratic prior with weights :math:`w_{j,l}` for the neighbour
#   offsets :math:`d_l` (directions :math:`\psi_l`) has
#   :math:`\hat H_j(k) \approx 4 \pi^2 |k|^2 c_j(\varphi)` with
#   :math:`c_j(\varphi) = \sum_l w_{j,l} |d_l|^2 \cos^2(\varphi - \psi_l)`.
#   The response is isotropic if :math:`c_j(\varphi) \propto f_j(\varphi)`.
#   We use the four in-plane neighbour directions 0, 90, 45 and 135 degrees,
#   fit :math:`f_j(\varphi) \approx a_0 (1 + a \cos 2 \varphi + b \sin 2
#   \varphi)` and give the pairs the **direction factors**
#   :math:`g_{j,l} = 1 + 2 (a \cos 2 \psi_l + b \sin 2 \psi_l)`, which give
#   :math:`c_j(\varphi) \propto 1 + a \cos 2 \varphi + b \sin 2 \varphi`
#   :footcite:p:`Stayman2000,Nuyts2003`.
# - **Axial direction.**  All LORs of the scanner are nearly perpendicular to
#   z, so they all measure the axial frequencies: the Fisher spectrum along
#   :math:`k_z` is much larger and flatter than in-plane.  The axial pairs get
#   one global weight :math:`g_z`, calibrated at the centre.
#
# **Why a post-filter.**  Even with the same FWHM in all directions, the
# *shape* of the MAP response is not Gaussian: :math:`T_j` decays like
# :math:`1/(1 + c|k|^3)` in-plane and :math:`1/(1 + c k_z^2)` axially, a
# sharp core on long tails, different along z than in-plane.  We therefore
# design the MAP stage for ``map_fraction`` x the target (3.6 mm) and add a
# Gaussian post-filter to the target.  The post-filter dominates the shape,
# so the final response is close to a Gaussian, in all directions; the MAP
# stage makes it uniform.
#
# 3. The prior
# ------------
#
# The neighbourhood: four in-plane offsets and the axial offsets 1 and 2,
# with inverse squared distance weights.  The axial pairs at distance 2 get
# the *negative* weight :math:`-\alpha g_z`: together with the pairs at
# distance 1, the axial prior grows faster than :math:`k_z^2` above the
# lowest frequencies, which makes the axial MAP response more compact (the
# prior stays convex for :math:`\alpha < 2`).

NB = NeighbourDifference(
    img_shape,
    [(1, 0, 0), (0, 1, 0), (1, 1, 0), (1, -1, 0), (0, 0, 1), (0, 0, 2)],
    voxel_size=voxel_size,
    distance_weighting="inverse_squared",
)
psi = [np.arctan2(o[1] * voxel_size[1], o[0] * voxel_size[0]) for o in NB.offsets]


def pair_weights(a, b, g_xy, g_z):
    """per-pair weights (shape of D x): direction factors in-plane (times
    g_xy), g_z and -alpha g_z axially"""
    w = []
    for o, p in zip(NB.offsets, psi):
        if o[2] == 0:
            g = 1 + 2 * (a * float(np.cos(2 * p)) + b * float(np.sin(2 * p)))
            w.append(g_xy * xp.clip(g, 0.05, None))
        else:
            g_ax = g_z if o[2] == 1 else -alpha_z * g_z
            w.append(xp.full(img_shape, g_ax, dtype=xp.float32, device=dev))
    return xp.stack(w)


def quadratic_prior(kappa, a, b, beta, g_z, g_xy=1.0):
    return PairwisePrior(
        QuadraticPotential(),
        neighbourhood=NB,
        kappa=kappa,
        weights=pair_weights(a, b, g_xy, g_z),
        beta=beta,
    )


# %%
# :math:`\kappa` and the direction factors are computed from a **pilot
# image**: OSEM smoothed with 8 mm.  ``ph.angular_fisher_diagonals`` splits
# the views into 12 groups of contiguous LOR directions :math:`\theta_g` and
# returns the Fisher diagonal :math:`A_g^T (A_g 1 / \bar y_g)` of each group
# (all together one forward and one back projection).  Their sum is
# :math:`F_{jj}`.  Group :math:`g` measures the frequencies along
# :math:`\varphi_g = \theta_g + 90^\circ`; the Fourier coefficients over the
# groups give :math:`a` and :math:`b`.


def pilot(y, s_):
    """pilot image and body mask"""
    x_s = xp.clip(
        ph.smooth(osem(A_sub, sub_slices, y, s_, fov, osem_epochs), pilot_fwhm_mm),
        0,
        None,
    )
    return x_s, x_s > 0.1 * xp.max(x_s)


def kappa_and_direction_factors(x_s, s_, obj):
    F_g, theta = ph.angular_fisher_diagonals(x_s, s_, num_view_groups)
    F = sum(F_g)
    F_safe = xp.where(F > 0, F, 1.0)
    phi = theta + np.pi / 2  # frequency direction measured by each group
    a = sum(2 * float(np.cos(2 * p)) * Fg for p, Fg in zip(phi, F_g)) / F_safe
    b = sum(2 * float(np.sin(2 * p)) * Fg for p, Fg in zip(phi, F_g)) / F_safe
    a, b = xp.where(obj, a, 0.0), xp.where(obj, b, 0.0)  # isotropic outside
    return kappa_for_uniform_resolution(F, mask=obj), a, b


x_s0, obj0 = pilot(ybar, s)
kappa0, a0, b0 = kappa_and_direction_factors(x_s0, s, obj0)

# %%
# The anisotropy :math:`a` (x vs y) and :math:`b` (the diagonals):
# :math:`a > 0` means more information about the frequencies along x than
# along y, so the prior must smooth more along x.  It is largest where the
# body is wide and thin, and it changes little along z.

fig = show_images(
    {"a (x vs y)": np_(a0), "b (diagonals)": np_(b0)},
    ph.coords,
    **ph.slices_mm,
    vmin=-0.6,
    vmax=0.6,
    cmap="RdBu_r",
)
fig.show()

# %%
# 4. Calibration at the centre probe
# ----------------------------------
#
# :func:`.lir_spectra` gives :math:`\hat F_j` and, separately, the
# :math:`\hat H_j` of the in-plane and of the axial pairs at the centre probe
# (one forward and one back projection each, in a 60 mm window).  Then, all
# with the FWHM of the predicted response:
#
# 1. :math:`\beta`: the in-plane prior alone, MAP resolution
#    ``map_fraction`` x target in x and y
#    (:func:`.beta_for_target_resolution`),
# 2. :math:`g_z`: the same MAP resolution in z as in x and y
#    (:func:`.axial_weight_for_isotropic_resolution`; it warns if that is not
#    possible, e.g. with too coarse voxels, see section 7),
# 3. the FWHM of the Gaussian post-filter: target resolution in x and y
#    after post-filtering (:func:`.post_filter_for_target_resolution`).  :func:`.gaussian_filter_transfer` is the transfer
#    function of the filter that :class:`.GaussianFilterOperator` applies
#    (sampled on the voxel grid), not the continuous Gaussian.


def spectra(prior, voxel):
    return lir_spectra(
        A, s, x_s0, prior, voxel, voxel_size, window_fwhm_mm=window_fwhm_mm
    )


F_c, H_xy = spectra(quadratic_prior(kappa0, a0, b0, 1.0, g_z=0.0), centre)
_, H_z = spectra(quadratic_prior(kappa0, a0, b0, 1.0, g_z=1.0, g_xy=0.0), centre)
map_fwhm = map_fraction * target_fwhm_mm
hm = {"measure": "halfmax"}
beta = beta_for_target_resolution(F_c, H_xy, voxel_size, map_fwhm, **hm)
g_z = axial_weight_for_isotropic_resolution(F_c, H_xy, H_z, beta, voxel_size, **hm)
H_c = H_xy + g_z * H_z
post_fwhm = post_filter_for_target_resolution(
    F_c, H_c, beta, voxel_size, target_fwhm_mm, **hm
)
G = gaussian_filter_transfer(img_shape, voxel_size, post_fwhm)

res_map = predicted_resolution(F_c, H_c, beta, voxel_size, **hm)
res_final = predicted_resolution(F_c, H_c, beta, voxel_size, post_filter=G, **hm)
print(f"beta {beta:.3g}, g_z {g_z:.3g}, post-filter FWHM {post_fwhm:.2f} mm")
print(
    f"predicted resolution x/y/z at the centre: MAP {res_map.round(2)} mm, + post-filter {res_final.round(2)} mm"
)

# %%
# **Predicted resolution at every probe** (the LIR at the probe voxel: one
# forward and one back projection each).  The calibration only used the
# centre: if :math:`\kappa` and the direction factors work, the prediction is
# close to the target everywhere.

prior0 = quadratic_prior(kappa0, a0, b0, beta, g_z)
pred = {}
for k, v in PROBE_VOX.items():
    Fk, Hk = spectra(prior0, v)
    pred[k] = predicted_resolution(Fk, Hk, 1.0, voxel_size, post_filter=G, **hm)

# %%
# 5. Measured resolution: noise-free data with and without probes
# ----------------------------------------------------------------
#
# MAP reconstruction (L-BFGS-B, preconditioned, 100 evaluations from the
# pilot image) of the noise-free data with and without the probes, the
# post-filter applied to the difference, and the resolution at every probe
# (the FWHM of the profiles through the probe, :func:`.measured_resolution`).

t = time.time()
probes = ph.probe_image(PROBE_VOX, x_s0, 1.0)
x0 = map_lbfgsb(A, prior0, ybar, s, xp.where(fov, x_s0, 0.0), fov, num_evals)
x1 = map_lbfgsb(
    A, prior0, ybar + A(probes), s, xp.where(fov, x_s0, 0.0), fov, num_evals
)
response = np_(ph.smooth(x1 - x0, post_fwhm))
meas = {
    k: measured_resolution(response, v, voxel_size, **hm) for k, v in PROBE_VOX.items()
}
print(f"2 MAP reconstructions: {time.time() - t:.0f} s")

print(f"{'resolution (mm)':16s}{'measured x/y/z':>18s}{'predicted x/y/z':>20s}")
for k in names:
    print(
        f"{k:16s}{'/'.join(f'{q:.1f}' for q in meas[k]):>18s}{'/'.join(f'{q:.1f}' for q in pred[k]):>20s}"
    )

fig = show_resolution_per_axis({"measured": meas}, pred, target_fwhm_mm)
fig.show()

# %%
# **The responses** around every probe, transaxial (x-y) and coronal (x-z)
# slice: round in both, i.e. isotropic in 3D.

fig = show_responses(response, PROBE_VOX, voxel_size)
fig.show()

# %%
# **Profiles** through some of the probes, normalised to the value at the
# probe, and the Gaussian of the target FWHM: close to a Gaussian in x, y and
# z, also in the lung, in the arm and near the axial end.

fig = show_profiles(
    response,
    PROBE_VOX,
    ph.profile_probes,
    voxel_size,
    target_fwhm_mm,
)
fig.show()

# %%
# 6. Noisy data
# -------------
#
# In practice the pilot image, :math:`\kappa` and the direction factors come
# from the noisy data themselves.  :math:`\beta`, :math:`g_z` and the
# post-filter from above can be used at any count level: :math:`F_{jj}`,
# and so :math:`\kappa_j^2`, scale with the counts like the Fisher
# information, so :math:`T_j` does not change.

fac = counts_low / float(xp.sum(ybar))
y = xp.asarray(
    np.random.default_rng(1).poisson(np_(fac * ybar)).astype(np.float32), device=dev
)
x_s, obj = pilot(y, fac * s)
kappa, a, b = kappa_and_direction_factors(x_s, fac * s, obj)
x_map = map_lbfgsb(
    A,
    quadratic_prior(kappa, a, b, beta, g_z),
    y,
    fac * s,
    xp.where(fov, x_s, 0.0),
    fov,
    num_evals,
)
x_final = np_(ph.smooth(x_map, post_fwhm)) / (
    fac * ph.scale
)  # units of the true activity

fig = show_images(
    {
        "true activity": ph.x_true_np,
        f"MAP + post-filter, {counts_low:.0e} counts": x_final,
    },
    ph.coords,
    **ph.slices_mm,
    vmax=float(ph.x_true_np.max()),  # same grey scale as the true activity
)
fig.show()

# %%
# **Resolution with** :math:`\kappa` **from the noisy data.**  Sections 4
# and 5 used :math:`\kappa` and the direction factors of the noise-free
# pilot image.  How much does the noise of the pilot image change the
# resolution?  We repeat the probe measurement of section 5 (noise-free data
# with and without the probes, same :math:`\beta`, :math:`g_z` and
# post-filter) with :math:`\kappa`, :math:`a` and :math:`b` from the noisy
# pilot image.  :math:`\kappa_j^2 = F_{jj}` scales with the counts, so
# :math:`\kappa` is scaled by :math:`\sqrt{\text{fac}}` to the count level
# of the noise-free data.

kappa_n = kappa * math.sqrt(fac)
body = np_(obj0) > 0
ratio = np_(kappa_n)[body] / np_(kappa0)[body]
print(
    f"kappa (noisy pilot) / kappa (noise-free pilot) in the body: median "
    f"{np.median(ratio):.3f}, 5-95 % {np.percentile(ratio, 5):.2f}-"
    f"{np.percentile(ratio, 95):.2f}"
)
prior_n = quadratic_prior(kappa_n, a, b, beta, g_z)
t = time.time()
x0n = map_lbfgsb(A, prior_n, ybar, s, xp.where(fov, x_s0, 0.0), fov, num_evals)
x1n = map_lbfgsb(
    A, prior_n, ybar + A(probes), s, xp.where(fov, x_s0, 0.0), fov, num_evals
)
response_n = np_(ph.smooth(x1n - x0n, post_fwhm))
meas_n = {
    k: measured_resolution(response_n, v, voxel_size, **hm)
    for k, v in PROBE_VOX.items()
}
print(f"2 MAP reconstructions: {time.time() - t:.0f} s")

print(f"{'resolution (mm)':16s}{'kappa noise-free':>18s}{'kappa noisy':>16s}")
for k in names:
    print(
        f"{k:16s}{'/'.join(f'{q:.1f}' for q in meas[k]):>18s}"
        f"{'/'.join(f'{q:.1f}' for q in meas_n[k]):>16s}"
    )

fig = show_resolution_per_axis(
    {
        "measured, kappa from noise-free data": meas,
        f"measured, kappa from {counts_low:.0e} counts": meas_n,
    },
    pred,
    target_fwhm_mm,
)
fig.show()

# %%
# :math:`\kappa` **from the noisy data is good enough.**  The resolution is
# the same as with :math:`\kappa` from the noise-free data, within the
# measurement precision (0.1-0.2 mm; on a GPU we found the same for 1e6,
# 1e7 and 1e8 counts).
# :math:`F_{jj} = \sum_i A_{ij}^2 / \bar y_i` depends on the pilot image
# only through its (smoothed) projections :math:`\bar y_i`, which average
# the noise over many voxels, and the direction factors are just as smooth.
# So the calibration with the noise-free pilot image above carries over to
# the noisy data.

# %%
# 7. Discussion: compared to post-smoothed MLEM
# ---------------------------------------------
#
# The classic way to an isotropic, Gaussian-like resolution is MLEM (or
# OSEM) followed by a Gaussian post-filter.  How does the design above
# compare, as far as the resolution is concerned?
#
# **Pros**
#
# - **Uniform and predictable.**  The resolution is set in advance and is
#   (nearly) the same at every position and in every direction, also in a
#   lung, in an arm and near the axial end of the scanner, and the
#   prediction holds within a few tenths of a mm.  Post-smoothed MLEM is
#   uniform only *at convergence*: stopped early (as OSEM usually is), its
#   resolution depends on the position, the local activity and contrast,
#   and the number of iterations and subsets.
# - **Independent of the iterations.**  The MAP objective has a unique
#   minimum; once (nearly) converged, the resolution no longer depends on
#   the algorithm, its iterations or subsets.  Here 100 L-BFGS-B
#   evaluations suffice, while MLEM needs many more iterations to converge
#   the high frequencies that the post-filter then removes.
# - **Independent of the count level** (for the same :math:`\beta`, see
#   section 6), which makes it attractive for comparing scans or scanners at
#   a fixed resolution.  :math:`\kappa` and the direction factors can come
#   from the noisy data themselves: from 1e6 to 1e8 counts the resolution is
#   the same as with :math:`\kappa` from noise-free data.
#
# **Cons**
#
# - **A calibration is needed**: a pilot image, the Fisher information of
#   12 groups of views, and the local Fourier analysis at the centre (and,
#   to check, at other positions).  It also adds design choices (the window,
#   the MAP fraction, the axial pairs).
# - **Only a local, linearised model.**  The prediction assumes that the
#   system is locally shift invariant and that the angular information
#   follows :math:`a \cos 2 \varphi + b \sin 2 \varphi`; four in-plane
#   directions cannot follow very strong anisotropy (the factors are
#   clipped).  It also assumes that the resolution model of the
#   reconstruction is correct: a mismatch between the true and the modelled
#   scanner resolution directly changes the result, as for MLEM.
# - **Quadratic prior.**  The design needs a quadratic prior and a Gaussian
#   post-filter, i.e. a (locally) linear reconstruction: it gives a
#   controlled resolution, not the edge preservation of priors like the
#   relative difference prior.
# - **Voxel size.**  The axial target is only reachable if the voxels are
#   fine enough: here 1/3 of the target.  With voxels coarser than about
#   1/2.4 of the target, the axial MAP resolution cannot be made equal to the
#   in-plane one (the warning in section 4); the voxel size and the axial
#   sampling of the scanner (ring spacing) both matter.
# - **Which targets are reachable.**  The target is set relative to the
#   resolution of the scanner, i.e. its resolution model (here
#   :math:`R` = 4 mm FWHM) and its sampling (crystal pitch, ring spacing).
#   With a Gaussian target :math:`G` and resolution model, the
#   reconstruction has to restore every frequency by
#   :math:`G(k) / R(k)`, which grows quickly as the target approaches
#   :math:`R`; so do the noise and the number of iterations needed (for
#   both MAP and MLEM).  A rough rule of thumb:
#
#   - target :math:`\geq 1.5 \, R` (6 mm here): stable, 100 L-BFGS-B
#     evaluations suffice;
#   - :math:`1.25 \, R` to :math:`1.5 \, R` (5 mm here): works, but needs
#     more evaluations (300 for 5 mm) and gives visibly more noise; with too
#     few evaluations the measured resolution stays wider than predicted;
#   - :math:`1.1 \, R` to :math:`1.25 \, R`: only with many more
#     iterations, and much noisier;
#   - :math:`\leq R`: this is deconvolution, the noise and the iterations
#     grow without bound: not reachable in practice.
#
#   The target should also not be (much) finer than the sampling of the data
#   (crystal pitch and ring spacing; 5 mm targets work with 5.3 mm crystals
#   and 5 mm rings), and the closer the target is to :math:`R`, the more a
#   mismatch between the modelled and the true scanner resolution matters.
#   Change ``res_fwhm_mm``, ``crystal_pitch_mm``, ``ring_spacing_mm`` and
#   ``tof_ps`` in section 0 to try other scanners; a smaller crystal pitch
#   or ring spacing gives more data and longer run times.
#   If the measured resolution is wider than predicted, the reconstruction
#   has not converged: increase ``num_evals``.
# - **Slow convergence where the sensitivity is very low**, e.g. in the
#   last planes of a long scanner; here the axial-end probe is 2 rings
#   inside the last ring.

print(f"total time {(time.time() - T0) / 60:.1f} min")

# fig.show() displays each figure right away in IPython; when run as a
# script (``python ...``), this keeps all figures open at the end (Jupyter
# and the documentation build display them themselves)
if not hasattr(builtins, "__IPYTHON__"):
    plt.show()

# %%
# References
# ----------
#
# .. footbibliography::
