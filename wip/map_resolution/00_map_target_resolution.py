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
a hot heart and a liver.  The scanner has a realistic, **shift-variant**
resolution: an image-based Gaussian and a sinogram-based model of the depth
of interaction (parallax) blurring, which degrades the radial resolution
towards the edge of the field of view.

**You will learn**

- how to **predict** the resolution of a MAP reconstruction (local impulse
  response, LIR) and **measure** it with probes,
- how to make it **uniform** with spatially variant prior weights
  :math:`\\kappa` :footcite:p:`Fessler1996` and **isotropic** with
  direction-dependent pair weights :footcite:p:`Stayman2000,Nuyts2003`,
- how to calibrate :math:`\\beta`, the axial prior weight and the
  post-filter for a target resolution with ``map_resolution.py`` (WIP module next to this script),
- which targets are reachable with a shift-variant scanner resolution,
- how it compares to the clinical approach, OSEM with a Gaussian
  post-filter, in resolution and noise.

**Runtime.** Five (nearly) converged MAP reconstructions of 200 ps TOF data
(preconditioned SVRG, 20 subsets, 20 epochs each), three OSEM
reconstructions (20 subsets, 10 epochs) and a few minutes of calibration:
less than ten minutes on a GPU, but hours on a CPU.  It is not executed in
the online documentation: run it yourself.  It needs the helpers in ``resolution_utils.py``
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
from resolution_utils import (
    LSF_BOX,
    ResolutionPhantom,
    map_svrg,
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
from map_resolution import (  # WIP module next to this script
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
voxel_mm = target_fwhm_mm / 3  # see section 8

# scanner: change these to simulate other scanners (see section 8 for which
# targets are reachable).
# - "body": a torso with arms in a scanner of 800 mm detector diameter and
#   11.5 cm axial FOV, 12 mm deep crystals, LORs up to 10 degrees from the
#   transaxial plane;
# - "brain": a head in a scanner of 300 mm detector diameter and 30 cm axial
#   FOV without a ring-difference limit: LORs up to 45 degrees at the axial
#   centre, but (nearly) transaxial ones only near the axial ends; 10 mm
#   deep crystals.
scanner = "body"
phantom, radius_mm, axial_fov_mm, acceptance_deg, crystal_depth_mm = {
    "body": ("torso", 400.0, 115.0, 10.0, 12.0),  # radius >= 255 mm, FOV >= 114 mm
    "brain": ("head", 150.0, 300.0, 45.0, 10.0),  # radius >= 110 mm, FOV >= 290 mm
}[scanner]
# resolution model of the scanner (data and reconstruction), see section 1:
# about 2 mm FWHM in x, y and z at the centre, radially up to about 4 mm
# at the edge of the object
res_fwhm_mm = (2.0, 2.0, 2.0)  # image-based Gaussian, FWHM in x, y and z
sino_fwhm_mm = 1.2  # Gaussian part of the radial sinogram kernel (FWHM)
crystal_mu = 0.087  # LYSO (1/mm); crystal_depth_mm = 0: no parallax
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
counts_low = 1e7  # count level of the noisy data (section 7)
# closer to the scanner resolution, the MAP stage must recover more of the
# high frequencies, which converge last (section 8)
res_centre_mm = 2.0  # approximate system resolution at the centre
map_subsets = 20  # MAP: preconditioned SVRG with this number of subsets
num_epochs = iterations_for_device(
    dev,
    cpu=2,
    gpu=20 if target_fwhm_mm >= 1.5 * res_centre_mm else 60,
    what="SVRG epochs",
)
# the clinical approach for comparison (section 6): OSEM + Gaussian filter
clinical_subsets = 20
clinical_epochs = iterations_for_device(
    dev, cpu=3, gpu=10, what="OSEM epochs (clinical approach)"
)

# %%
# 1. Scanner, phantom, data and probes
# ------------------------------------
#
# A 3D TOF scanner (by default: 800 mm detector diameter, crystals of
# 16/3 mm and 12 mm depth, 24 rings of 5 mm: an axial FOV of 11.5 cm, ring
# differences up to 21, i.e. an axial acceptance of 10 degrees, 200 ps TOF;
# all set in section 0) and an elliptical torso
# (340 x 190 mm, tapering along z) with arms, spine, a hot heart, lungs that
# end in the lower part of the FOV with a liver below them, and a small hot
# lesion at the edge of a lung.  The voxels are isotropic, a third of the
# target (2 mm, see section 8).  The data are noise free (3e7 expected
# counts), with scatter and randoms.
#
# **Resolution model** (for the data and the reconstruction):
# :math:`A = M R_\mathrm{sino} P R_\mathrm{img}`, with the attenuation
# :math:`M`, the projector :math:`P`, an image-based Gaussian
# :math:`R_\mathrm{img}` (2 mm FWHM) and a
# :class:`.SinogramResolutionOperator` :math:`R_\mathrm{sino}` that blurs every
# view along the radial axis.  Its kernel (:func:`.doi_radial_kernel`) models
# the depth of interaction (parallax) blurring of crystals without DOI
# measurement, plus a Gaussian of 1.2 mm FWHM.  The LOR endpoints lie at the
# mean interaction depth (:func:`.mean_interaction_depth`, 5.0 mm).  This
# gives about 2 mm FWHM in x, y and z at the centre, and a radial resolution
# that degrades towards the edge of the FOV, to about 4 mm at the edge of
# the torso.  This is an optimistic scanner (current clinical scanners
# have about 4 mm at the centre and 20 mm deep crystals), chosen such that
# the 6 mm target is reachable everywhere (section 8).  The data are simulated with the same model (no model
# mismatch): the example is about the design for a target resolution with a
# known system model.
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
# (calibrated at the centre) suffices.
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
    sino_fwhm_mm=sino_fwhm_mm,
    crystal_depth_mm=crystal_depth_mm,
    crystal_mu=crystal_mu,
    crystal_pitch_mm=crystal_pitch_mm,
    radius_mm=radius_mm,
    num_rings=num_rings,
    ring_spacing_mm=ring_spacing_mm,
    max_ring_difference=max_ring_difference,
    phantom=phantom,
)
A, ybar, s, fov = ph.A, ph.ybar, ph.s, ph.fov
A_sub, sub_slices = ph.subset_models(num_subsets)  # for OSEM (pilot)
A_map, slices_map = ph.subset_models(map_subsets)  # for MAP (SVRG)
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
# **The system resolution** (approximate FWHM from the variances of the
# image Gaussian and of the radial sinogram kernel) as a function of the
# distance from the scanner axis, and the distances of the probes.  The
# tangential and the axial resolution are the same everywhere, the radial
# one degrades with the distance (parallax).  The MAP reconstruction cannot
# be sharper than the data: the target has to be clearly wider than the
# *worst* system resolution in the object (here about 1.5 x; section 8), not
# only than the resolution at the centre.

X, Y = np.meshgrid(ph.coords[0], ph.coords[1], indexing="ij")
r_body = float(np.max(np.hypot(X, Y)[np.any(ph.mu_np > 0, axis=2)]))
r = np.linspace(0, r_body, 100)
res_sys = ph.system_resolution(r)
res_worst = max(float(res_sys[0][-1]), float(res_sys[2][-1]))
print(f"system resolution: {res_sys[1][0]:.1f} mm at the centre, worst {res_worst:.1f} mm (radial, r = {r_body:.0f} mm)")
if target_fwhm_mm < 1.25 * res_worst:
    print(
        f"WARNING: a target of {target_fwhm_mm} mm is less than 1.25 x the "
        f"worst system resolution in the object ({res_worst:.1f} mm): expect "
        "slow convergence, strong noise and a resolution that is not uniform "
        "(section 8)"
    )

fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
for v, label in zip(res_sys, ["radial", "tangential", "axial"]):
    ax.plot(r, v, label=label)
ax.axhline(target_fwhm_mm, color="k", label="target")
ax.axhline(target_fwhm_mm / 1.25, color="k", ls="--", label="target / 1.25")
for name, pos in ph.probes.items():
    ax.axvline(math.hypot(pos[0], pos[1]), color="0.7", lw=0.8, zorder=0)
ax.set_xlabel("distance from the scanner axis (mm)")
ax.set_ylabel("FWHM (mm)")
ax.set_ylim(0, 1.1 * target_fwhm_mm)
ax.set_title("system resolution (grey: probes)", fontsize="medium")
ax.legend(fontsize="small", loc="lower left")
ax.grid(True, alpha=0.3)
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
# ``map_resolution.py``; the default there, the FWHM of the Gaussian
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
#   We use the four in-plane neighbour directions 0, 90, 45 and 135
#   degrees, fit :math:`f_j(\varphi) \approx a_0 (1 + a \cos 2
#   \varphi + b \sin 2 \varphi)` and give the pairs non-negative **direction
#   factors** :math:`g_{j,l}` with
#   :math:`\sum_l g_{j,l} (1, \cos 2 \psi_l, \sin 2 \psi_l) \propto (1, a, b)`,
#   which give :math:`c_j(\varphi) \propto 1 + a \cos 2 \varphi + b \sin 2
#   \varphi` :footcite:p:`Stayman2000,Nuyts2003`.  We take the factors
#   closest to 1 (for four directions
#   :math:`g_{j,l} = 1 + 2 a \cos 2 \psi_l + 2 b \sin 2 \psi_l`) where these
#   are non-negative.  For stronger anisotropy, the factors move towards
#   the two pair directions next to the required one, which works as long
#   as :math:`(a, b)` lies in the polygon spanned by the points
#   :math:`(\cos 2 \psi_l, \sin 2 \psi_l)` (for four directions:
#   :math:`|a| + |b| \leq 1`; here limited to 0.95 of it).
# - **Axial direction.**  All LORs of the scanner are nearly perpendicular to
#   z, so they all measure the axial frequencies: the Fisher spectrum along
#   :math:`k_z` is much larger and flatter than in-plane.  The axial pairs get
#   one global weight :math:`g_z`, calibrated at the centre.
#
# **Shift-variant system resolution.**  Off-centre, the radial frequencies
# are measured by LORs far from the scanner axis, which the parallax blurs
# (section 1): :math:`\hat F_j` falls off faster along the radial direction.
# The blurring spreads every voxel over more data bins, which also lowers its
# Fisher diagonal for these views, so :math:`\kappa` and the direction
# factors see it as less information and smooth less radially.  This
# compensates the *amount*, not the *shape* of the spectrum: frequencies that
# the parallax removed cannot be restored.  This works only if the target is
# clearly wider than the worst system resolution in the object; the probes in
# the arm and at the body edge test it.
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

IN_PLANE = [(1, 0, 0), (0, 1, 0), (1, 1, 0), (1, -1, 0)]
NB = NeighbourDifference(
    img_shape,
    IN_PLANE + [(0, 0, 1), (0, 0, 2)],
    voxel_size=voxel_size,
    distance_weighting="inverse_squared",
)

# in-plane pair directions psi_l; with the inverse squared distance weights,
# c(phi) = sum_l g_l cos^2(phi - psi_l) = sum_l g_l (1 + cos 2(phi - psi_l)) / 2
psi = np.array(
    [np.arctan2(o[1] * voxel_size[1], o[0] * voxel_size[0]) for o in IN_PLANE]
)
L = len(IN_PLANE)
E = np.stack([np.ones(L), np.cos(2 * psi), np.sin(2 * psi)])  # (3, L)
# minimum norm factors g = G0 + a GA + b GB around 1 with E g = L (1, a, b)
_P = E.T @ np.linalg.inv(E @ E.T)
G0 = 1 + _P @ (L * np.array([1.0, 0, 0]) - E.sum(1))
GA, GB = L * _P[:, 1], L * _P[:, 2]
# the points e_l = (cos 2 psi_l, sin 2 psi_l) sorted by angle: the polygon
# conv{e_l} contains all (a, b) that non-negative factors can give
ANG = np.mod(np.arctan2(E[2], E[1]), 2 * np.pi)
ORDER = np.argsort(ANG)


def direction_factors(a, b, rho_max=0.95):
    """non-negative in-plane factors g_l (list, one image per pair direction)
    with sum_l g_l (1, cos 2 psi_l, sin 2 psi_l) = L (1, a, b)

    The minimum norm solution G0 + a GA + b GB (for 4 directions:
    1 + 2 a cos 2 psi_l + 2 b sin 2 psi_l) where it is non-negative;
    otherwise it is mixed with the "sector" solution (1 - rho) G0 +
    L (alpha_i e_i + alpha_j e_j) of the two neighbouring points e_i, e_j of
    (a, b) on the polygon conv{e_l}, which is non-negative for rho =
    alpha_i + alpha_j <= 1.  (a, b) is scaled such that rho <= rho_max.
    """
    th = xp.remainder(xp.atan2(b, a), 2 * np.pi)
    alpha_i, alpha_j = xp.zeros_like(a), xp.zeros_like(a)
    sectors = []
    for k in range(L):
        i, j = int(ORDER[k]), int(ORDER[(k + 1) % L])
        lo, hi = ANG[i], ANG[j] if k + 1 < L else ANG[j] + 2 * np.pi
        inside = (th >= lo) & (th < hi)
        if k + 1 == L:  # the sector that wraps around 0
            inside = inside | (th < ANG[ORDER[0]])
        # (a, b) = alpha_i e_i + alpha_j e_j
        M = np.linalg.inv(E[1:, [i, j]])
        ai = float(M[0, 0]) * a + float(M[0, 1]) * b
        aj = float(M[1, 0]) * a + float(M[1, 1]) * b
        sectors.append((i, j, inside))
        alpha_i = xp.where(inside, ai, alpha_i)
        alpha_j = xp.where(inside, aj, alpha_j)
    rho = alpha_i + alpha_j
    one = xp.ones_like(rho)
    scale = xp.where(rho > rho_max, rho_max / xp.where(rho > 0, rho, one), one)
    a, b, alpha_i, alpha_j, rho = (q * scale for q in (a, b, alpha_i, alpha_j, rho))

    g_mn = [float(G0[l]) + float(GA[l]) * a + float(GB[l]) * b for l in range(L)]
    g_sec = [float(G0[l]) * (1 - rho) for l in range(L)]
    for i, j, inside in sectors:
        g_sec[i] = g_sec[i] + xp.where(inside, L * alpha_i, 0 * a)
        g_sec[j] = g_sec[j] + xp.where(inside, L * alpha_j, 0 * a)
    # largest t in [0, 1] with (1 - t) g_sec + t g_mn >= 0
    t = xp.ones_like(a)
    for gm, gs in zip(g_mn, g_sec):
        neg = gm < 0
        t = xp.where(neg, xp.minimum(t, gs / xp.where(neg, gs - gm, one)), t)
    return [gs + t * (gm - gs) for gm, gs in zip(g_mn, g_sec)]


def pair_weights(a, b, g_xy, g_z):
    """per-pair weights (shape of D x): direction factors in-plane (times
    g_xy), g_z and -alpha g_z axially"""
    g = direction_factors(a, b)
    # NB sorts its offsets (by distance): look up each pair's direction
    index = {o: l for l, o in enumerate(IN_PLANE)}
    index.update({tuple(-v for v in o): l for l, o in enumerate(IN_PLANE)})
    w = []
    for o in NB.offsets:
        o = tuple(int(v) for v in o)
        if o in index:
            w.append(g_xy * xp.clip(g[index[o]], 0.02, None))
        else:
            g_ax = g_z if abs(o[2]) == 1 else -alpha_z * g_z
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
#    possible, e.g. with too coarse voxels, see section 8),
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
# MAP reconstruction of the noise-free data with and without the probes,
# the post-filter applied to the difference, and the resolution at every
# probe (the FWHM of the profiles through the probe,
# :func:`.measured_resolution`).
#
# The MAP problems are solved with **preconditioned SVRG** (``map_svrg`` in
# ``resolution_utils.py``; see
# :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`): 20
# subsets, 20 epochs from the pilot image, step size 1.  At the start of
# every second epoch (the anchor), SVRG stores all subset gradients and
# takes a full gradient step; the other updates use the variance-reduced
# gradient.  The diagonal preconditioner
# :math:`p = \tilde x / (A^T 1 + c(\tilde x) \tilde x)`
# (:func:`.diagonal_em_preconditioner`) contains the separable majorizer
# curvature :math:`c` of the prior: without it, the steps are far too large
# where the prior dominates.  The objective (printed at the anchors and at
# the end) must decrease.
# The probe responses need a well converged solution: the responses with
# and without probes are differences of two reconstructions, and the high
# frequencies converge last.


def map_reconstruction(prior, y_, s_, x_start):
    x, obj = map_svrg(
        A_map, slices_map, prior, y_, s_, x_start, fov, num_epochs
    )
    rel = [(o - obj[-1]) / abs(obj[-1]) for o in obj]
    print(
        "  objective at the anchors and at the end, relative to the end: "
        + " ".join(f"{r:.1e}" for r in rel)
    )
    return x


t = time.time()
probes = ph.probe_image(PROBE_VOX, x_s0, 1.0)
x0 = map_reconstruction(prior0, ybar, s, xp.where(fov, x_s0, 0.0))
x1 = map_reconstruction(prior0, ybar + A(probes), s, xp.where(fov, x_s0, 0.0))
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
# slice: nearly round in both, i.e. nearly isotropic in 3D (slightly
# elongated along y in the lung, see section 8).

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
# 6. The clinical approach: OSEM and a Gaussian post-filter
# ---------------------------------------------------------
#
# In clinical practice, the images are usually reconstructed with OSEM
# (here 20 subsets and 10 epochs, from a uniform image, with the same
# system model) and smoothed with a single Gaussian filter.  We measure its
# resolution with the same probes: OSEM of the noise-free data with and
# without the probes, the filter applied to the difference.  For a fair
# comparison, the FWHM of the filter is chosen such that the resolution at
# the **centre probe** (mean over x, y and z) equals the target, as for MAP;
# the other probes then show how uniform each approach is.  How uniform
# OSEM + filter is depends on how far OSEM has converged: the high
# frequencies converge last, and slower where the information is low, so
# an OSEM stopped early has a resolution that depends on the position, the
# local activity and the number of iterations and subsets.  The filter
# itself is the same everywhere.
#
# The probe measurement and the search for the filter FWHM below are only
# possible in a simulation.  In practice, the filter of an OSEM protocol is
# a vendor default or is chosen with phantom scans, e.g. such that the
# recovery coefficients of the hot spheres of the NEMA/IEC body phantom fall
# within the limits of a harmonisation programme (EARL)
# :footcite:p:`Boellaard2015`, for each scanner and protocol: valid for the
# count level, activity distribution and number of iterations of the
# phantom scan.

A_clin, slices_clin = (
    (A_map, slices_map)
    if clinical_subsets == map_subsets
    else ph.subset_models(clinical_subsets)
)
t = time.time()
x0_osem = osem(A_clin, slices_clin, ybar, s, fov, clinical_epochs)
x1_osem = osem(A_clin, slices_clin, ybar + A(probes), s, fov, clinical_epochs)
diff_osem = x1_osem - x0_osem
print(f"2 OSEM reconstructions: {time.time() - t:.0f} s")


def osem_response(fwhm_mm):
    return np_(ph.smooth(diff_osem, fwhm_mm)) if fwhm_mm > 0 else np_(diff_osem)


# filter FWHM by bisection: mean resolution at the centre probe = target
lo, hi = 0.0, target_fwhm_mm
for _ in range(12):
    mid = 0.5 * (lo + hi)
    res_c = measured_resolution(osem_response(mid), centre, voxel_size, **hm)
    lo, hi = (mid, hi) if np.mean(res_c) < target_fwhm_mm else (lo, mid)
osem_fwhm = 0.5 * (lo + hi)
response_osem = osem_response(osem_fwhm)
meas_osem = {
    k: measured_resolution(response_osem, v, voxel_size, **hm)
    for k, v in PROBE_VOX.items()
}
print(f"OSEM post-filter FWHM {osem_fwhm:.2f} mm (MAP: {post_fwhm:.2f} mm)")

print(f"{'resolution (mm)':16s}{'MAP x/y/z':>18s}{'OSEM x/y/z':>18s}")
for k in names:
    print(
        f"{k:16s}{'/'.join(f'{q:.1f}' for q in meas[k]):>18s}"
        f"{'/'.join(f'{q:.1f}' for q in meas_osem[k]):>18s}"
    )
for lab, m in (("MAP", meas), ("OSEM", meas_osem)):
    r_ = np.array([m[k] for k in names])
    print(
        f"{lab}: in-plane {r_[:, :2].min():.1f}-{r_[:, :2].max():.1f} mm, "
        f"axial {r_[:, 2].min():.1f}-{r_[:, 2].max():.1f} mm"
    )

fig = show_resolution_per_axis(
    {"MAP + post-filter": meas, "OSEM + Gaussian filter": meas_osem},
    pred,
    target_fwhm_mm,
)
fig.show()

# %%
# **Result.**  On a GPU (10 epochs, 200 ps TOF), the filter needs a FWHM of
# 5.9 mm (MAP: 4.8 mm): the OSEM response itself is only about 1 mm wide,
# i.e. OSEM is nearly converged after 200 subset updates of these TOF data.
# The filter, the same everywhere, then sets the resolution: OSEM + filter
# gives 5.9-6.5 mm in-plane (6.9 mm along y at the lung base) and
# 6.0-6.1 mm axially, i.e. it is at least as uniform as the MAP design
# (5.5-6.7 mm and 5.7-6.0 mm).  With fewer updates (``clinical_epochs``) or
# without TOF (``tof_ps = 0``) OSEM is further from convergence: try it.
#
# **The responses of OSEM + filter** and their profiles (compare with
# section 5).

fig = show_responses(response_osem, PROBE_VOX, voxel_size)
fig.show()

fig = show_profiles(
    response_osem,
    PROBE_VOX,
    ph.profile_probes,
    voxel_size,
    target_fwhm_mm,
)
fig.show()

# %%
# 7. Noisy data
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
x_map = map_reconstruction(
    quadratic_prior(kappa, a, b, beta, g_z), y, fac * s, xp.where(fov, x_s, 0.0)
)
x_final = np_(ph.smooth(x_map, post_fwhm)) / (
    fac * ph.scale
)  # units of the true activity

x_osem_final = np_(
    ph.smooth(osem(A_clin, slices_clin, y, fac * s, fov, clinical_epochs), osem_fwhm)
) / (fac * ph.scale)

fig = show_images(
    {
        "true activity": ph.x_true_np,
        f"MAP + post-filter, {counts_low:.0e} counts": x_final,
        f"OSEM + Gaussian filter, {counts_low:.0e} counts": x_osem_final,
    },
    ph.coords,
    **ph.slices_mm,
    vmax=float(ph.x_true_np.max()),  # same grey scale as the true activity
)
fig.show()

# %%
# **Noise at the same resolution at the centre.**  In uniform regions
# around the probes (true activity equal to that at the probe, within 12 mm
# of it and at least about one target FWHM from any edge), the mean
# relative to the true activity and the coefficient of variation (COV,
# standard deviation / mean) of the voxels of the image above, for both
# approaches.  Probes without such a region (e.g. the small lesion) are
# skipped.  One noise realisation: the COV includes some low-frequency noise
# and is only a rough noise measure.

x_true_s = np_(
    ph.smooth(xp.asarray(ph.x_true_np, dtype=xp.float32, device=dev), 2 * target_fwhm_mm)
)
grid = np.indices(ph.x_true_np.shape)


def uniform_region(v, radius_mm=12.0):
    t = ph.x_true_np[v]
    d2 = sum(((grid[i] - v[i]) * voxel_size[i]) ** 2 for i in range(3))
    return (
        (d2 <= radius_mm**2)
        & (ph.x_true_np == t)
        & (np.abs(x_true_s - t) <= 0.02 * t)
    )


print(f"{'region':16s}{'voxels':>8s}{'MAP mean/COV':>16s}{'OSEM mean/COV':>16s}")
for k in names:
    roi = uniform_region(PROBE_VOX[k])
    if roi.sum() < 20 or ph.x_true_np[PROBE_VOX[k]] <= 0:
        continue
    t = ph.x_true_np[PROBE_VOX[k]]
    row = f"{k:16s}{int(roi.sum()):8d}"
    for img in (x_final, x_osem_final):
        m_, sd_ = img[roi].mean(), img[roi].std()
        row += f"{m_ / t:9.2f}/{100 * sd_ / m_:4.1f}%"
    print(row)

# %%
# On a GPU, the COV is 8-35 % for MAP and 7-30 % for OSEM + filter, and the
# means are within a few percent of the true activity for both (except in
# the small region at the lung base and, for OSEM, in the lung, up to
# 1.1-1.2): at the same resolution at the centre, the noise of the two is
# about the same.  For a quadratic prior, this is expected: MAP and
# post-smoothed, converged ML with matched resolution have similar noise
# :footcite:p:`Nuyts2003`.  In both, the noise grows towards the axial ends
# of the scanner, where the sensitivity is low: a uniform resolution does
# not give a uniform noise.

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
x0n = map_reconstruction(prior_n, ybar, s, xp.where(fov, x_s0, 0.0))
x1n = map_reconstruction(prior_n, ybar + A(probes), s, xp.where(fov, x_s0, 0.0))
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
# 8. Discussion: compared to post-smoothed OSEM
# ---------------------------------------------
#
# The clinical way to a smooth image is OSEM (or MLEM) followed by a
# Gaussian post-filter (section 6).  With the TOF data here and 10 epochs,
# OSEM is nearly converged, and OSEM + filter is at least as uniform as the
# MAP design, with about the same noise (sections 6 and 7).  The design
# does not give a better image here; what it gives is control over the
# resolution.
#
# **Pros**
#
# - **Predictable.**  The resolution is set in advance and predicted at
#   every position from the system model and the data, before
#   reconstructing; the prediction holds within 0.1-0.2 mm.  On a GPU (20
#   SVRG epochs), the measured in-plane FWHM at the probes is 5.5-6.7 mm and
#   the axial one 5.7-6.0 mm in the torso, and 5.9-6.6 mm and 5.5-5.8 mm in
#   the head.  The filter of an OSEM protocol, in contrast, is chosen with
#   phantom scans (section 6), and the resolution it gives is only known
#   for the conditions of the phantom scan.
# - **Independent of the iterations.**  The MAP objective has a unique
#   minimum; once (nearly) converged, the resolution no longer depends on
#   the algorithm, its iterations or subsets.  The resolution of OSEM +
#   filter depends on them until OSEM has converged: nearly reached here
#   (TOF, 200 subset updates), but not with fewer updates or less
#   informative data.
# - **Independent of the count level** (for the same :math:`\beta`, see
#   section 7), which makes it attractive for comparing scans or scanners at
#   a fixed resolution.  :math:`\kappa` and the direction factors can come
#   from the noisy data themselves: from 1e6 to 1e8 counts the resolution is
#   the same as with :math:`\kappa` from noise-free data.
#
# **Cons**
#
# - **Not better than converged OSEM + filter.**  For a quadratic prior,
#   MAP and post-smoothed, converged ML with matched resolution have about
#   the same noise :footcite:p:`Nuyts2003`, and OSEM + filter is uniform
#   once converged.  Here OSEM + filter is even slightly more uniform: the
#   MAP design is limited by the anisotropy of the information (below), and
#   its axial resolution is about 0.3 mm finer than the target (the axial
#   response of the MAP stage has a different shape than the in-plane one).
# - **A calibration is needed**: a pilot image, the Fisher information of
#   12 groups of views, and the local Fourier analysis at the centre (and,
#   to check, at other positions).  It also adds design choices (the window,
#   the MAP fraction, the axial pairs).
# - **Only a local, linearised model.**  The prediction assumes that the
#   system is locally shift invariant, and it assumes that the resolution
#   model of the reconstruction is correct: a mismatch between the true and
#   the modelled scanner resolution directly changes the result, as for
#   MLEM.
# - **Strong anisotropy of the information.**  A quadratic prior with
#   non-negative pair weights can only follow angular information of the
#   form :math:`1 + a \cos 2 \varphi + b \sin 2 \varphi` with
#   :math:`|a| + |b| \leq 1` (section 2).  In the torso, :math:`|a| + |b|`
#   (fitted to the 12 view groups) exceeds 0.95 in about 20 % of the
#   voxels, in the head in about 4 %: there the prior smooths too much in
#   the direction with the least information, and the resolution is up to
#   about 1.1 mm wider in y than in x in the lungs (0.7 mm in the frontal
#   cortex of the head).  More pair directions (adding the offsets (2, 1)
#   and (1, 2)), amplifying :math:`a` and :math:`b`, or smoothing
#   :math:`\kappa` did not reduce this in our tests.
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
#   resolution of the scanner :math:`R`, i.e. its resolution model and its
#   sampling (crystal pitch, ring spacing).  With a Gaussian target
#   :math:`G` and resolution model, the reconstruction has to restore every
#   frequency by :math:`G(k) / R(k)`, which grows quickly as the target
#   approaches :math:`R`; so do the noise and the number of iterations
#   needed (for both MAP and MLEM).  With a shift-variant resolution,
#   :math:`R` is the **worst** resolution in the object (here the radial
#   resolution at the edge of the body, about 4 mm; 2 mm at the centre, see
#   the figure in section 1), not the resolution at the centre.  A rough rule
#   of thumb (from a shift-invariant 4 mm model):
#
#   - target :math:`\geq 1.5 \, R`: stable, 20 SVRG epochs suffice;
#   - :math:`1.25 \, R` to :math:`1.5 \, R`: works, but needs about three
#     times as many iterations and gives visibly more noise; with too few
#     iterations the measured resolution stays wider than predicted;
#   - :math:`1.1 \, R` to :math:`1.25 \, R`: only with many more
#     iterations, and much noisier;
#   - :math:`\leq R`: this is deconvolution, the noise and the iterations
#     grow without bound: not reachable in practice.
#
#   With the default scanner, 6 mm is about 1.5 x the worst resolution.
#   With a typical clinical scanner (3.5 mm at the centre, 20 mm deep
#   crystals: about 6 mm radially at the edge of the torso), a 6 mm target
#   is about 1.0 x the worst resolution: in our tests the MAP stage then
#   needs an almost vanishing :math:`\beta` (about 100 x smaller), i.e.
#   it is close to unregularised (with the noise of nearly converged MLEM),
#   and the resolution follows the system resolution (up to 6.4 mm in the
#   arm); 8 mm would be about 1.3 x the worst resolution.
#   The target should also not be (much) finer than the sampling of the data
#   (crystal pitch and ring spacing), and the closer the target is to
#   :math:`R`, the more a mismatch between the modelled and the true scanner
#   resolution matters.  Change ``res_fwhm_mm``, ``sino_fwhm_mm``,
#   ``crystal_depth_mm``, ``crystal_pitch_mm``, ``ring_spacing_mm`` and
#   ``tof_ps`` in section 0 to try other scanners (``crystal_depth_mm = 0``
#   and ``sino_fwhm_mm = 0``: a shift-invariant image-based model only); a
#   smaller crystal pitch or ring spacing gives more data and longer run
#   times.
#   If the measured resolution is wider than predicted, the reconstruction
#   has not converged: increase ``num_epochs``.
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
