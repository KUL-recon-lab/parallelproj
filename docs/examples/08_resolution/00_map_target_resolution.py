"""
MAP reconstruction at a uniform target resolution
=================================================

:bdg-primary:`reconstruction` :bdg-secondary:`advanced` :bdg-light:`GPU recommended`

A smoothing prior trades noise for resolution.  How much resolution it costs
is not set by :math:`\\beta` alone: it also depends on how much information
the data carry about each voxel.  That information varies a lot across a 3D
TOF scanner: it is lower at the axial ends of the scanner, in the middle of
an attenuating body and in hot regions, and higher in cold regions.  With a
constant :math:`\\beta` the reconstruction is therefore sharper in some places
than in others.

This example designs spatially variant prior weights :math:`\\kappa`
:footcite:p:`Fessler1996` such that MAP reconstruction reaches the same
**target resolution** everywhere, and checks this by measuring the resolution
with small probes.  The prior is a quadratic prior or, with one setting,
the relative difference prior (RDP) :footcite:p:`Nuyts2002`.
Post-smoothed OSEM is the reference.

**You will learn**

- how to **predict** the resolution of a MAP reconstruction from the local
  Fisher information and the curvature of the prior (local impulse response,
  LIR :footcite:p:`Fessler1996,Qi2000`), and how to **measure** it with probes,
- why we quote the resolution as the FWHM of the Gaussian with the **same
  MTF50** instead of the FWHM of the LIR,
- how to design :math:`\\kappa` for uniform resolution with
  :mod:`parallelproj.resolution`, and choose :math:`\\beta` for a target
  resolution,
- that resolution is **anisotropic** (different in x, y and z), which a
  scalar :math:`\\kappa` cannot fix :footcite:p:`Stayman2000,Nuyts2003`.

**Runtime.** The example (nearly) converges seven MAP reconstructions of
200 ps TOF data (preconditioned L-BFGS-B, at most 75 evaluations each) and
takes a few minutes on a GPU, but hours on a CPU.  It is not executed in the
online documentation: run it yourself.  It needs the helpers in ``utils.py`` (scanner, phantom, OSEM, the MAP
solver and the figures) from the same directory.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem.py` (OSEM, the
forward model) and
:ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py` (priors,
:math:`\\kappa`, the EM preconditioner).
"""

# %%
# 0. Setup
# --------

import time

import matplotlib.pyplot as plt
import numpy as np
from utils import ResolutionPhantom, np_

from parallelproj._examples_utils import (
    EXAMPLE_COLORS,
    iterations_for_device,
    suggest_array_backend_and_device,
)
from parallelproj.functions import (
    PairwisePrior,
    QuadraticPotential,
    RelativeDifferencePrior,
)
from parallelproj.operators import NeighbourDifference
from parallelproj.resolution import (
    approximate_fisher_diagonal,
    beta_for_target_resolution,
    kappa_for_uniform_resolution,
    lir_spectra,
    measured_resolution,
    predicted_resolution,
)

xp, dev = suggest_array_backend_and_device()
T0 = time.time()

# %%
# Settings.  The target resolution (6 mm) is typical of clinical whole-body
# PET images.  :math:`\beta` and the OSEM post-filter are chosen such that all
# methods reach it at the centre of the body.

prior_kind = "quadratic"  # "quadratic" or "rdp"
target_fwhm_mm = 6.0  # target transaxial resolution
window_fwhm_mm = 60.0  # window of the local Fourier analysis (section 2)
kappa_filter_fwhm_mm = 8.0  # smoothing of the pilot image for kappa
rdp_gamma, rdp_floor = 2.0, 0.1  # RDP only: edge preservation, floor of its kappa
osem_epochs = 10  # OSEM with 14 subsets (long enough: it is post-smoothed)
counts_low = 1e6  # count level of the noisy data (section 6)
num_evals = iterations_for_device(dev, cpu=5, gpu=75, what="L-BFGS-B evaluations")

# %%
# 1. Scanner, phantom and data
# ----------------------------
#
# A ring of 600 mm diameter with 12 rings of 4 mm (44 mm axial FOV, all ring
# differences, 3D) and 200 ps TOF; an image of 128 x 128 x 23 voxels of
# 2.5 x 2.5 x 2 mm.  The phantom is an **elliptical** body (260 x 170 mm,
# water) with a hot cylinder (activity 4) and a cold "lung" region (activity
# 0.25, lung attenuation), all extending over the whole axial FOV: every axial
# variation of the resolution comes from the scanner, not from the object.
# The forward model includes attenuation and a 4 mm image-based resolution
# model, used for the data *and* the reconstruction.  The noise-free data
# have 3e7 counts, 35 % scatter and 10 % randoms (see ``utils.py``).

ph = ResolutionPhantom(xp, dev, tof_ps=200.0, res_fwhm_mm=4.0, counts=3e7)
A, S, ybar, s, fov = ph.A, ph.S, ph.ybar, ph.s, ph.fov
img_shape, voxel_size = ph.img_shape, ph.voxel_size

# %%
# **Probes.**  We measure the resolution at eight positions: the centre, near
# the left, right and top edges of the body, in the hot and in the cold region,
# at the axial end of the scanner (z = -20 mm, the second plane), and in
# the uniform background region where we measure the noise in section 6.
# Each probe is a single voxel.  The response to a probe is measured in a box
# of :math:`\pm` 15 voxels around it, so the probes are far enough apart to
# be measured in one reconstruction.

PROBES = {
    "centre": (15.0, 0.0, 0.0),
    "left": (-90.0, -30.0, 0.0),
    "right": (120.0, 25.0, 0.0),
    "top": (15.0, 70.0, 0.0),
    "hot": (-50.0, 20.0, 0.0),
    "cold": (60.0, -15.0, 0.0),
    "axial end": (60.0, 40.0, -20.0),
    "background": (-40.0, -45.0, 0.0),
}
LSF_BOX = 15
PROBE_VOX = ph.probe_voxels(PROBES, LSF_BOX)
names, centre = list(PROBES), PROBE_VOX["centre"]

ph.show_phantom(PROBES, PROBE_VOX)
plt.show()

# %%
# 2. Resolution: prediction and measurement
# -----------------------------------------
#
# **Local impulse response.**  The MAP estimate is
# :math:`\hat x(y) = \operatorname{argmin}_x D(x; y) + \beta R(x)`.  Its
# response to a small change :math:`\delta e_j` of the true activity in voxel
# :math:`j` (noise-free data) is the local impulse response
# :footcite:p:`Fessler1996`
#
# .. math::
#
#     l^j = \frac{\partial \hat x(\bar y(x))}{\partial x_j}
#     \approx [F + \beta H]^{-1} F e_j,
#     \qquad F = A^T \operatorname{diag}(1/\bar y) A,
#
# with the Fisher information :math:`F` and the Hessian :math:`H` of the
# prior.  Near voxel :math:`j` both act approximately as convolutions
# :footcite:p:`Qi2000`, so in the Fourier domain
#
# .. math::
#
#     \hat l^j(k) \approx \frac{\hat F_j(k)}{\hat F_j(k) + \beta \hat H_j(k)},
#
# where :math:`\hat F_j` and :math:`\hat H_j` are the Fourier transforms of
# the columns :math:`F e_j` (one forward and one back projection) and
# :math:`H e_j`.  The data determine frequencies where
# :math:`\hat F_j \gg \beta \hat H_j`; the prior suppresses the others.
#
# Without TOF, the Fisher kernel :math:`F e_j` falls off slowly (like
# :math:`1/r` in the transaxial plane); its tails reach the edges of the body
# and of the image, and the FFT wraps them around.  With TOF it follows
# :math:`1/r` only up to about the TOF resolution and then decays like a
# Gaussian (along each LOR with :math:`\sqrt 2` times the TOF FWHM: 42 mm at
# 200 ps).  In both cases :math:`\bar y` and the attenuation vary across the
# body, so :func:`.lir_spectra` tapers :math:`F e_j` with a Gaussian window
# (``window_fwhm_mm``) around voxel :math:`j`: a *local* Fourier analysis.
#
# **Resolution measure.**  Without TOF, :math:`\hat F_j \sim 1/|k|`.  TOF
# flattens it only below :math:`k_\mathrm{TOF} \approx 2.5/\mathrm{CTR}`
# (cycles / mm, CTR in ps: 0.0125 cycles / mm at 200 ps), far below the
# frequencies that matter here (:math:`k_{50} \approx 0.07` cycles / mm for
# 6 mm).  So around :math:`k_{50}`, :math:`\hat F_j \sim 1/|k|` (times the
# squared MTF of the resolution model, which makes it fall even faster) and
# :math:`\hat H_j \sim |k|^2` (smoothing prior) give
# :math:`\hat l \approx 1/(1 + c|k|^3)`: a sharp peak on wide tails.  Its
# FWHM grows only slowly with :math:`\beta` and underestimates the blur that
# one sees.  We instead quote the FWHM of the Gaussian with the same
# **MTF50**, i.e. the same frequency :math:`k_{50}` at which the response
# drops to one half (where data and prior have equal weight):
# :math:`\mathrm{FWHM} = 2 \ln 2 / (\pi k_{50})`
# (:func:`.predicted_resolution`).  It is the resolution of the
# reconstruction relative to the true activity: the reconstruction uses the
# same resolution model as the data, so without a prior
# (:math:`\beta \to 0`) it would undo that blur (:math:`l^j \to e_j`); the
# remaining blur is set by the prior.
#
# **Measurement.**  We reconstruct the noise-free data twice: of the phantom,
# and of the phantom plus all probes (each a single voxel of ``amp`` times
# the local activity).  The difference is the measured response
# :footcite:p:`Fessler1996,Ahn2008`, and :func:`.measured_resolution` its
# resolution per axis (from the line spread functions).  For MAP, both
# reconstructions must be (nearly) converged.  ``ph.solve`` uses L-BFGS-B
# :footcite:p:`Byrd1995` on the variables scaled with the square root of the
# diagonal EM preconditioner, as in
# :ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py`; the second
# run is warm-started from the first.

# %%
# 3. Designing :math:`\kappa`
# ---------------------------
#
# The prior is :math:`R(x) = \sum_j \sum_{k \in N_j} w_{jk}\,\kappa_j \kappa_k\,
# \psi(x_j, x_k)`.  If :math:`\hat F_j` varies across the image only by a
# factor (its shape stays the same), the response is the same everywhere if
# :math:`\kappa_j^2 \hat H` follows that factor
# :footcite:p:`Fessler1996,Qi2000` (:func:`.kappa_for_uniform_resolution`):
#
# - **quadratic prior** (curvature independent of the image):
#   :math:`\kappa_j^2 = F_{jj} = [A^T \operatorname{diag}(1/\bar y) A]_{jj}`,
#   which we approximate by :math:`[A^T (A 1 / \bar y)]_j` (one forward and
#   one back projection, :func:`.approximate_fisher_diagonal`) at a smooth
#   pilot image :math:`x_s`;
# - **RDP**: its curvature in a flat region falls like :math:`1/x`, so
#   :math:`\kappa_j^2 = \max(x_{s,j}, 0.1\,\bar x) \cdot F_{jj}`, with the
#   mean activity :math:`\bar x` of the body (the floor keeps
#   :math:`\kappa` finite where :math:`x_s \to 0`).
#
# With these :math:`\kappa`, :math:`\beta` is unit-free: it does not depend
# on the count level or the activity scale.  We also clip :math:`\kappa^2` from
# below at 10 % of its median in the body, to keep some smoothing outside.
# "No :math:`\kappa`" uses the mean of the designed :math:`\kappa^2` in the
# body everywhere.  The pilot image is OSEM (14 subsets, 10 epochs) smoothed
# with 8 mm.

NB = NeighbourDifference(
    img_shape, "full", voxel_size=voxel_size, distance_weighting="inverse"
)


def pilot(y, s_):
    """OSEM image, pilot image x_s, Fisher diagonal, body mask"""
    x_osem = ph.osem(y, s_, osem_epochs)
    x_s = xp.clip(ph.smooth(x_osem, kappa_filter_fwhm_mm), 0, None)
    return x_osem, x_s, approximate_fisher_diagonal(A, s_, x_s), x_s > 0.1 * xp.max(x_s)


def make_prior(designed, x_s, F, obj):
    """prior factory beta -> prior, with designed or constant kappa"""
    kappa = kappa_for_uniform_resolution(
        F, x_s if prior_kind == "rdp" else None, mask=obj, x_floor=rdp_floor
    )
    if not designed:
        kappa = xp.full(img_shape, float(xp.mean(kappa[obj] ** 2)) ** 0.5, device=dev)
    if prior_kind == "rdp":
        eps = 1e-3 * float(xp.max(x_s))
        return lambda b: RelativeDifferencePrior(
            img_shape, eps=eps, gamma=rdp_gamma, beta=b, diff_op=NB, kappa=kappa
        )
    return lambda b: PairwisePrior(
        QuadraticPotential(), neighbourhood=NB, kappa=kappa, beta=b
    )


# %%
# 4. Noise-free data: resolution across the field of view
# -------------------------------------------------------
#
# For every method: choose :math:`\beta` (MAP, :func:`.beta_for_target_resolution`
# from the prediction at the centre) or the post-filter (OSEM, calibrated on
# the measured response at the centre: OSEM has no closed-form prediction),
# then measure the resolution at all probes.  For the designed
# :math:`\kappa` we also reconstruct a 20 times stronger probe (section 5).

x_osem0, x_s0, F0, obj0 = pilot(ybar, s)
label = "RDP" if prior_kind == "rdp" else "quadratic"
METHODS = ["OSEM + filter", f"{label}, no kappa", f"{label}, designed kappa"]
amps = {METHODS[0]: (1.0, 20.0), METHODS[1]: (1.0,), METHODS[2]: (1.0, 20.0)}
meas, pred, resp, beta = {}, {}, {}, {}

for method in METHODS:
    t = time.time()
    meas[method] = {}
    if method == "OSEM + filter":
        d = {
            a: np_(
                ph.osem(ybar + A(ph.probe_image(PROBE_VOX, x_osem0, a)), s, osem_epochs)
                - x_osem0
            )
            for a in amps[method]
        }
        post_fwhm = ph.post_filter_for_target(d[1.0], centre, target_fwhm_mm, LSF_BOX)
        d = {
            a: np_(ph.smooth(xp.asarray(da.astype(np.float32), device=dev), post_fwhm))
            for a, da in d.items()
        }
        print(f"{method}: post-filter {post_fwhm:.2f} mm  ({time.time() - t:.0f} s)")
    else:
        pf = make_prior(method.endswith("designed kappa"), x_s0, F0, obj0)
        spectra = {
            k: lir_spectra(
                A, s, x_s0, pf(1.0), v, voxel_size, window_fwhm_mm=window_fwhm_mm
            )
            for k, v in PROBE_VOX.items()
        }
        beta[method] = b = beta_for_target_resolution(
            *spectra["centre"], voxel_size, target_fwhm_mm
        )
        pred[method] = {
            k: predicted_resolution(*sp, b, voxel_size) for k, sp in spectra.items()
        }
        x_c = ph.solve(pf(b), ybar, s, xp.where(fov, x_s0, 0.0), num_evals)
        d = {
            a: np_(
                ph.solve(
                    pf(b),
                    ybar + A(ph.probe_image(PROBE_VOX, x_s0, a)),
                    s,
                    x_c,
                    num_evals,
                )
                - x_c
            )
            for a in amps[method]
        }
        print(f"{method}: beta {b:.3g} ({time.time() - t:.0f} s)")
    resp[method] = d[1.0]
    meas[method] = {
        a: {
            k: measured_resolution(da, v, voxel_size, box=LSF_BOX)
            for k, v in PROBE_VOX.items()
        }
        for a, da in d.items()
    }

# %%
# **Measured (and predicted) transaxial resolution.**  Filled markers:
# measured; open markers: predicted from the local Fourier analysis.

fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
for i, method in enumerate(METHODS):
    xs_ = np.arange(len(names)) + 0.15 * (i - 1)
    ax.plot(
        xs_,
        [meas[method][1.0][k][:2].mean() for k in names],
        "o",
        color=EXAMPLE_COLORS[i],
        ms=8,
        label=method,
    )
    if method in pred:
        ax.plot(
            xs_,
            [pred[method][k][:2].mean() for k in names],
            "o",
            mfc="none",
            mec=EXAMPLE_COLORS[i],
            ms=12,
            mew=1.5,
        )
ax.axhline(target_fwhm_mm, color="0.5", lw=1, ls="--")
ax.set_xticks(range(len(names)), names)
ax.set_ylabel("transaxial resolution (mm)")
ax.set_title("noise-free data: resolution at the probes (open: predicted)")
ax.legend()
plt.show()

print(f"{'transaxial resolution (mm)':28s}" + "".join(f"{k:>11s}" for k in names))
for method in METHODS:
    print(
        f"{method:28s}"
        + "".join(f"{meas[method][1.0][k][:2].mean():11.1f}" for k in names)
    )
    if method in pred:
        print(
            f"{'  predicted':28s}"
            + "".join(f"{pred[method][k][:2].mean():11.1f}" for k in names)
        )

# %%
# **What to look for.**
#
# - Without :math:`\kappa` the resolution varies across the field of view.
#   The Fisher information is lower at the axial end of the scanner (fewer
#   LORs) and in the hot region (it falls like 1 / activity), and higher in
#   the cold region; for the RDP, whose curvature also falls like
#   1 / activity, the activity dependence partly cancels.
# - The designed :math:`\kappa` makes the *mean* transaxial resolution nearly
#   uniform, and the prediction (open markers) can be compared with the
#   measurement.
# - Post-smoothed OSEM needs no design: its resolution is set mainly by the
#   (shift-invariant, isotropic) post-filter, as long as OSEM has recovered
#   the frequencies the filter passes.  Where OSEM converges slowly (the cold
#   region, where the update is proportional to :math:`x`), it is blurrier.
#
# **The responses.**  Each column a probe, each pair of rows a method: the
# transaxial (x-y) and the coronal (x-z) slice through the probe, 62.5 mm
# wide, normalised to the value at the probe.  The coronal slices show the
# whole axial FOV (44 mm): the responses are much narrower in z.

ph.show_responses(resp, PROBE_VOX)
plt.show()

# %%
# 5. Resolution is complicated
# ----------------------------
#
# **Anisotropy.**  The responses are wider in y than in x.  Frequencies along
# y are measured by LORs along x, which cross up to 260 mm of water in our
# elliptical body (170 mm along y): they are attenuated more and carry less
# information.  A scalar :math:`\kappa_j` scales the prior at voxel
# :math:`j` equally in all directions: it can set the *mean* resolution, not
# the ratio of x and y.  Correcting it needs directional weights
# :footcite:p:`Stayman2000,Nuyts2003`.
#
# The **axial** resolution is about twice as fine.  In this short scanner
# (44 mm axial FOV) all LORs are nearly perpendicular to z, and a projection
# measures the frequencies perpendicular to its direction: every LOR measures
# axial frequencies, but a transaxial frequency only the LORs perpendicular to
# it.  (And our voxels are 2.0 mm axially, 2.5 mm transaxially.)  We set the
# target only for the transaxial resolution.  The figure shows the
# resolution per axis for MAP with the designed :math:`\kappa` (filled
# circles) and for post-smoothed OSEM (open squares).  OSEM is nearly
# isotropic: its resolution comes mostly from the isotropic post-filter.
# For MAP, the resolution in each direction is the balance of data and prior
# *in that direction*; making it isotropic needs direction-dependent prior
# weights (see the next example).

fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
for a, lab in enumerate(("x", "y", "z")):
    xs_ = np.arange(len(names)) + 0.2 * (a - 1)
    ax.plot(
        xs_ - 0.04,
        [meas[METHODS[2]][1.0][k][a] for k in names],
        "o",
        ms=8,
        color=EXAMPLE_COLORS[a],
        label=f"{lab}, {METHODS[2]}",
    )
    ax.plot(
        xs_ + 0.04,
        [meas[METHODS[0]][1.0][k][a] for k in names],
        "s",
        ms=8,
        mfc="none",
        mec=EXAMPLE_COLORS[a],
        mew=1.5,
        label=f"{lab}, {METHODS[0]}",
    )
ax.set_xticks(range(len(names)), names)
ax.set_ylabel("resolution (mm)")
ax.set_title("noise-free data: resolution per axis")
ax.legend(ncols=3, fontsize="small")
plt.show()

# %%
# **Contrast dependence.**  The prediction is for small signals.  With the
# quadratic prior, MAP is nearly linear around the solution (only the data
# term is not quadratic): a 20 times stronger probe gives nearly the same
# resolution.  The RDP penalises *relative* differences: for a strong probe
# its curvature is lower and the response sharper :footcite:p:`Ahn2008`;
# "the" resolution of an edge-preserving prior depends on the object.
# Early-stopped OSEM is not linear either.

for method in (METHODS[0], METHODS[2]):
    for a in (1.0, 20.0):
        print(
            f"{method + f', probe x{a:g}':34s}"
            + "".join(f"{meas[method][a][k][:2].mean():11.1f}" for k in names)
        )

# %%
# 6. Noisy data
# -------------
#
# Poisson data with ``counts_low`` counts, with the same :math:`\beta` and
# OSEM post-filter as above (with the designed :math:`\kappa`, :math:`\beta`
# is unit-free).  Only the pilot image (and so :math:`\kappa`) is computed
# from the noisy data.  We report the noise (coefficient of variation in a
# uniform region), the mean of the hot and cold regions, and the number of
# **isolated hot voxels**: voxels with no neighbour above half their value
# that are above three times the median in the body (inside the body), or
# above that median (outside, at least 3 voxels from the body).

fac = counts_low / 3e7
y = xp.asarray(
    np.random.default_rng(1).poisson(np_(fac * ybar)).astype(np.float32), device=dev
)
x_osem, x_s, F, obj = pilot(y, fac * s)
images = {METHODS[0]: ph.smooth(x_osem, post_fwhm)}
for method in METHODS[1:]:
    pf = make_prior(method.endswith("designed kappa"), x_s, F, obj)
    images[method] = ph.solve(
        pf(beta[method]), y, fac * s, xp.where(fov, x_s, 0.0), num_evals
    )
images = {
    k: np_(x) / (fac * ph.scale) for k, x in images.items()
}  # units of the true activity

uni, hot, cold, _ = ph.regions()
for method, x in images.items():
    iso_in, iso_out = ph.isolated_hot_voxels(x)
    print(
        f"{method:27s} resolution {meas[method][1.0]['background'][:2].mean():.1f} mm  "
        f"CoV {x[uni].std() / x[uni].mean():.3f}  hot {x[hot].mean():.2f} (4)  cold {x[cold].mean():.2f} (0.25)  "
        f"isolated hot voxels in/out {iso_in}/{iso_out}"
    )

ph.show_images(images, PROBE_VOX["centre"][1])
plt.show()

# %%
# **What to look for.**
#
# - With the quadratic prior, MAP at the same resolution is not less noisy
#   than post-smoothed OSEM: MAP with a quadratic prior is not better than
#   post-smoothed ML (or EM) at matched resolution :footcite:p:`Nuyts2003`.
#   Its advantages are convergence (the result does not depend on the number
#   of iterations) and that the resolution can be designed.
# - With the RDP (``prior_kind = "rdp"``), look for **isolated hot voxels**,
#   inside and outside the body.  A single voxel far above its neighbours
#   costs the RDP little (it penalises relative differences), so at low
#   counts the image can break up into spikes, which grow as the
#   reconstruction converges.  The prediction assumes small perturbations and
#   cannot see this.
#
# **Summary**
#
# - The resolution of MAP reconstruction varies across a 3D TOF scanner;
#   the designed :math:`\kappa` (from one forward and one back projection)
#   makes it nearly uniform, and the local Fourier analysis predicts it well.
# - Quote resolution as the FWHM of the Gaussian with the same MTF50: the
#   FWHM of the sharply peaked LIR underestimates the blur.
# - Resolution is anisotropic (a scalar :math:`\kappa` cannot fix that),
#   and for edge-preserving priors it depends on the contrast: a single
#   number is only a summary.
# - Model the resolution in the reconstruction (here: the same model as in
#   the simulated data).

print(f"total time {(time.time() - T0) / 60:.1f} min")

# %%
# References
# ----------
#
# .. footbibliography::
