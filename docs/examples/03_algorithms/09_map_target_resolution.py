"""
MAP reconstruction at a uniform target resolution
=================================================

:bdg-primary:`reconstruction` :bdg-secondary:`advanced` :bdg-light:`GPU recommended`

A smoothing prior trades noise for resolution.  How much resolution it costs
is not set by :math:`\\beta` alone: it also depends on how much information
the data carry about each voxel.  That information varies a lot across a
modern, long, 3D TOF scanner: it is lower at the axial ends of the scanner,
in the middle of an attenuating body and in hot regions (more counts, more
Poisson noise), and higher in cold regions.  With a constant :math:`\\beta`
the reconstruction is therefore sharper in some places than in others.

This example designs spatially variant prior weights :math:`\\kappa`
:footcite:p:`Fessler1996` such that MAP reconstruction with a quadratic prior
and with the relative difference prior (RDP) :footcite:p:`Nuyts2002` reaches
the same **target resolution** everywhere, and checks this by measuring the
resolution with small probes.  Post-smoothed OSEM, the clinical standard, is
the reference.

**You will learn**

- how to **predict** the resolution of a MAP reconstruction from the local
  Fisher information and the curvature of the prior (local impulse response,
  LIR :footcite:p:`Fessler1996,Qi2000`), and how to **measure** it with probes,
- why we quote the resolution as the FWHM of the Gaussian with the **same
  MTF50** instead of the FWHM of the LIR,
- how to design :math:`\\kappa` for uniform resolution (for the quadratic
  prior and for the RDP), and choose :math:`\\beta` for a target resolution,
- that **resolution is complicated**: it is anisotropic (different in x and
  y), a scalar :math:`\\kappa` cannot fix that
  :footcite:p:`Stayman2000,Nuyts2003`, and with an edge-preserving prior it
  depends on the contrast :footcite:p:`Ahn2008`,
- that at **low counts** the RDP creates isolated hot voxels, while the
  quadratic prior and post-smoothed OSEM are only noisy.

**Runtime.** The example converges MAP reconstructions of 200 ps TOF data
(SVRG with ordered subsets, 50 epochs each) and takes a few minutes on a
GPU, but hours on a CPU.  It is not executed in the online documentation; the
numbers quoted in the text are from a run on a GPU.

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
from copy import copy

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter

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
from parallelproj.functions import (
    PairwisePrior,
    QuadraticPotential,
    RelativeDifferencePrior,
    diagonal_em_preconditioner,
)
from parallelproj.operators import NeighbourDifference

xp, dev = suggest_array_backend_and_device()
T0 = time.time()


def np_(x) -> np.ndarray:
    """array of any backend -> NumPy float64"""
    return np.asarray(to_numpy_array(x), dtype=np.float64)


# %%
# Settings.  The target resolution (6 mm) is about what clinical whole-body
# scanners reach with modern TOF; :math:`\beta` and the OSEM post-filter are
# chosen such that all methods reach it at the centre of the body.

tof_ps = 200.0  # TOF resolution (FWHM, ps); 0: non-TOF
target_fwhm_mm = 6.0  # target transaxial resolution
res_fwhm_mm = 4.0  # image-based resolution model (data AND reconstruction)
num_subsets, osem_epochs = 14, 4  # subsets (OSEM and SVRG), OSEM epochs
kappa_filter_fwhm_mm = 8.0  # smoothing of the pilot image for kappa
rdp_gamma, rdp_floor = 2.0, 0.1  # RDP edge preservation, floor of its kappa
precond_update = "subset"  # SVRG preconditioner update: "anchor", "epoch", "subset"
window_fwhm_mm = 60.0  # window of the local Fourier analysis (section 3)
probe_amps = (1.0, 20.0)  # probe amplitudes relative to the local activity
counts_high = 3e7  # count level of the noise-free part (sets the Fisher information)
counts_low = (3e6, 3e5)  # count levels of the noisy part
num_epochs = iterations_for_device(dev, cpu=3, gpu=50, what="SVRG epochs")
num_epochs_warm = iterations_for_device(
    dev, cpu=2, gpu=50, what="warm-start SVRG epochs"
)

# %%
# 1. Scanner, phantom and forward model
# -------------------------------------
#
# A ring of 600 mm diameter with 12 rings of 4 mm (44 mm axial FOV, all ring
# differences, 3D) and 200 ps TOF.  The image has 128 x 128 x 23 voxels of
# 2.5 x 2.5 x 2 mm.
#
# The phantom is an **elliptical** body (260 x 170 mm, water) with a hot
# cylinder (activity 4) and a cold "lung" region (activity 0.25, lung
# attenuation), all extending over the whole axial FOV: every axial variation
# of the resolution comes from the scanner, not from the object.

scanner = parallelproj.pet_scanners.RegularPolygonPETScannerGeometry(
    xp,
    dev,
    radius=300.0,
    num_sides=28,
    num_lor_endpoints_per_side=16,
    lor_spacing=4.0,
    ring_positions=xp.linspace(-22, 22, 12, device=dev),
    symmetry_axis=2,
)
img_shape = (128, 128, 23)
voxel_size = (2.5, 2.5, 2.0)
lor_desc = parallelproj.pet_lors.RegularPolygonPETLORDescriptor(
    scanner,
    parallelproj.pet_lors.Michelogram(
        scanner.num_rings, max_ring_difference=11, span=1
    ),
    radial_trim=100,
    sinogram_order=parallelproj.pet_lors.SinogramSpatialAxisOrder.RVP,
)
proj = parallelproj.projectors.RegularPolygonPETProjector(
    lor_desc, img_shape=img_shape, voxel_size=voxel_size
)

coords = [(np.arange(n) - (n - 1) / 2) * vs for n, vs in zip(img_shape, voxel_size)]
X, Y, Z = np.meshgrid(*coords, indexing="ij")
body = ((X - 15) / 130) ** 2 + (Y / 85) ** 2 <= 1
hot = (X + 50) ** 2 + (Y - 20) ** 2 <= 25**2
cold = ((X - 60) / 30) ** 2 + ((Y + 15) / 25) ** 2 <= 1
x_true_np = np.zeros(img_shape, np.float32)
x_true_np[body] = 1.0
x_true_np[hot] = 4.0
x_true_np[cold] = 0.25
mu_np = np.zeros(img_shape, np.float32)
mu_np[body] = 0.0096  # 1/mm, water
mu_np[cold] = 0.003  # lung
x_true = xp.asarray(x_true_np, device=dev)
att_sino = xp.exp(-proj(xp.asarray(mu_np, device=dev)))  # non-TOF

if tof_ps > 0:
    # sigma along the LOR: FWHM (ps) * c/2 (0.15 mm/ps) / 2.3548; TOF bins of
    # about 1.5 sigma covering +-180 mm
    sigma_tof = tof_ps * 0.15 / 2.3548
    num_tofbins = 2 * int(np.ceil(180.0 / (1.5 * sigma_tof))) + 1
    proj.tof_parameters = parallelproj.tof.TOFParameters(
        num_tofbins=num_tofbins, tofbin_width=360.0 / num_tofbins, sigma_tof=sigma_tof
    )

res_model = parallelproj.operators.GaussianFilterOperator(
    img_shape, sigma=[res_fwhm_mm / (2.3548 * vs) for vs in voxel_size]
)


def system_model(p, att):
    """attenuation x projector p x resolution model"""
    att_values = (
        xp.broadcast_to(xp.expand_dims(att, axis=-1), p.out_shape) if p.tof else att
    )
    return parallelproj.operators.CompositeLinearOperator(
        (
            parallelproj.operators.ElementwiseMultiplicationOperator(att_values),
            p,
            res_model,
        )
    )


A = system_model(proj, att_sino)


def gaussian_smooth(x, fwhm_mm):
    return parallelproj.operators.GaussianFilterOperator(
        img_shape, sigma=[fwhm_mm / (2.3548 * vs) for vs in voxel_size]
    )(x)


# %%
# Data: trues, scatter (35 % of the trues, the attenuated projection of the
# activity smoothed with 80 mm) and randoms (10 % of the mean trues).  The
# activity is scaled to ``counts_high`` total counts.

trues = A(x_true)
scatter = A(gaussian_smooth(x_true, 80.0))
scatter = 0.35 * float(xp.sum(trues)) / float(xp.sum(scatter)) * scatter
s = scatter + 0.1 * float(xp.mean(trues))
scale = counts_high / float(xp.sum(trues + s))
x_true, s = scale * x_true, scale * s
ybar = scale * trues + s
del trues, scatter

S = A.adjoint(xp.ones(A.out_shape, dtype=xp.float32, device=dev))
fov = S > 1e-3 * xp.max(S)
fov_np = np_(fov) > 0

# %%
# **Probes.**  We measure the resolution at eight positions: the centre, near
# the left, right and top edges of the body, in the hot and in the cold region,
# at the axial end of the scanner (z = -20 mm, the second-last plane), and in
# the uniform background region where we measure the noise in section 7.
# Each probe is a single voxel; they are far enough apart to be measured in
# one reconstruction (checked below).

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
PROBE_VOX = {
    k: tuple(int(np.argmin(np.abs(c - v))) for c, v in zip(coords, p))
    for k, p in PROBES.items()
}
LSF_BOX = 15  # half width (voxels) of the box around a probe used to measure it
for a, va in PROBE_VOX.items():
    for b, vb in PROBE_VOX.items():
        if a < b and all(abs(p - q) <= LSF_BOX for p, q in zip(va, vb)):
            raise ValueError(
                f"probes {a} and {b} are too close to be measured together"
            )

ext = [coords[0][0], coords[0][-1], coords[1][0], coords[1][-1]]  # x-y
ext_xz = [coords[0][0], coords[0][-1], coords[2][0], coords[2][-1]]  # x-z
iy0 = PROBE_VOX["centre"][1]
fig, ax = plt.subplot_mosaic(
    [["act", "mu"], ["cor", "cor"]],
    figsize=(10, 6.2),
    layout="constrained",
    height_ratios=[1, 0.45],
)
ax["act"].imshow(
    x_true_np[:, :, img_shape[2] // 2].T, origin="lower", cmap="Greys", extent=ext
)
ax["mu"].imshow(
    mu_np[:, :, img_shape[2] // 2].T, origin="lower", cmap="Greys", extent=ext
)
ax["cor"].imshow(x_true_np[:, iy0, :].T, origin="lower", cmap="Greys", extent=ext_xz)
for name, (px, py, pz) in PROBES.items():
    ax["act"].plot(px, py, "o", mfc="none", mec=EXAMPLE_COLORS[0], ms=9, mew=2)
    ax["act"].annotate(
        name + (f" (z = {pz:g} mm)" if pz else ""),
        (px, py),
        xytext=(6, 6),
        textcoords="offset points",
        color=EXAMPLE_COLORS[0],
        fontsize="small",
    )
    ax["cor"].plot(px, pz, "o", mfc="none", mec=EXAMPLE_COLORS[0], ms=7, mew=1.5)
ax["act"].set_title("activity (transaxial, z = 0) and probe positions")
ax["mu"].set_title("attenuation")
ax["cor"].set_title("activity (coronal, y = 0), probes projected onto this plane")
for a in ("act", "mu"):
    ax[a].set_xlabel("x (mm)")
    ax[a].set_ylabel("y (mm)")
ax["cor"].set_xlabel("x (mm)")
ax["cor"].set_ylabel("z (mm)")
plt.show()

# %%
# 2. Post-smoothed OSEM
# ---------------------
#
# OSEM with 14 subsets and 4 epochs.  Its images are also the **pilot
# images** :math:`x_s` (smoothed with 8 mm) from which the MAP methods derive
# their :math:`\kappa`.

views, slices = proj.lor_descriptor.get_distributed_views_and_slices(
    num_subsets, len(proj.out_shape)
)
_, slices3 = proj.lor_descriptor.get_distributed_views_and_slices(num_subsets, 3)
proj.clear_cached_lor_endpoints()
A_sub = []
for k in range(num_subsets):
    p = copy(proj)
    p.views = views[k]
    A_sub.append(system_model(p, att_sino[slices3[k]]))
S_sub = [
    Ak.adjoint(xp.ones(Ak.out_shape, dtype=xp.float32, device=dev)) for Ak in A_sub
]


def osem(y, s_, epochs=osem_epochs):
    x0 = float(xp.sum(y) - xp.sum(s_)) / float(xp.sum(S))
    x = xp.where(fov, xp.full(img_shape, x0, dtype=xp.float32, device=dev), 0.0)
    for _ in range(epochs):
        for k in range(num_subsets):
            yk, sk = y[slices[k]], s_[slices[k]]
            x = xp.where(
                fov,
                x
                / xp.where(fov, S_sub[k], 1.0)
                * A_sub[k].adjoint(yk / (A_sub[k](x) + sk)),
                0.0,
            )
    return x


# %%
# 3. Resolution: prediction and measurement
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
# the columns :math:`F e_j` and :math:`H e_j` (one forward and one back
# projection).  The data determine frequencies where
# :math:`\hat F_j \gg \beta \hat H_j`; the prior suppresses the others.
#
# The Fisher kernel :math:`F e_j` falls off slowly (like :math:`1/r`); its
# tails reach the edges of the body and of the image, and the FFT wraps them
# around.  We therefore taper both kernels with a Gaussian window
# (``window_fwhm_mm``) around voxel :math:`j`: a *local* Fourier analysis.
#
# **Resolution measure.**  :math:`\hat F_j \sim 1/|k|` (tomography) and
# :math:`\hat H_j \sim |k|^2` (smoothing prior) give
# :math:`\hat l \approx 1/(1 + c|k|^3)`: a sharp peak on wide tails.  Its
# FWHM grows only slowly with :math:`\beta` and underestimates the blur that
# one sees.  We instead quote the FWHM of the Gaussian with the same
# **MTF50**, i.e. the same frequency :math:`k_{50}` at which the response
# drops to one half (where data and prior have equal weight):
# :math:`\mathrm{FWHM} = 2 \ln 2 / (\pi k_{50})`.  This is the blur the
# prior adds on top of the resolution model.


def lir_spectra(x_s, prior, voxel):
    """local Fourier transforms of the Fisher kernel F e_j and of the prior
    Hessian H e_j (prior at the uniform image of value x_s[j]), tapered with
    a Gaussian window around voxel j"""
    e = np.zeros(img_shape, dtype=np.float32)
    e[voxel] = 1.0
    e = xp.asarray(e, device=dev)
    fisher = A.adjoint(A(e) / (A(x_s) + s))
    u = float(x_s[voxel])
    flat = xp.full(img_shape, u, dtype=xp.float32, device=dev)
    hess = (prior.gradient(flat + 1e-3 * u * e) - prior.gradient(flat)) / (1e-3 * u)
    win = np.ones(img_shape)
    for ax_, (n, vs) in enumerate(zip(img_shape, voxel_size)):
        r = np.minimum(np.arange(n), n - np.arange(n)) * vs  # periodic distance
        g = np.exp(-4 * np.log(2) * (r / window_fwhm_mm) ** 2)
        win = win * g.reshape([-1 if a == ax_ else 1 for a in range(3)])
    shift = [-v for v in voxel]
    return tuple(
        np.clip(np.fft.fftn(win * np.roll(np_(k), shift, (0, 1, 2))).real, 0, None)
        for k in (fisher, hess)
    )


def mtf50_fwhm(T, axis_len_mm):
    """FWHM of the Gaussian with the same MTF50 as the transfer function T
    (samples at k = 0, 1/L, 2/L, ...).  If T stays above 1/2 up to the
    highest frequency, the resolution is finer than the grid can show: we
    return the value for k50 = the highest frequency (a lower bound), which
    keeps the bisection for beta monotone."""
    k = np.arange(T.size) / axis_len_mm
    below = np.nonzero(T < 0.5)[0]
    if below.size == 0:
        return 2 * np.log(2) / (np.pi * k[-1])
    i = max(int(below[0]), 1)
    k50 = k[i - 1] + (T[i - 1] - 0.5) / max(T[i - 1] - T[i], 1e-30) * (k[i] - k[i - 1])
    return 2 * np.log(2) / (np.pi * k50)


def predicted_resolution(F, H, beta):
    """predicted resolution (mm, x y z) from the spectra of lir_spectra"""
    T = F / np.maximum(F + beta * H, 1e-30 * F.max())
    out = []
    for ax_, (n, vs) in enumerate(zip(img_shape, voxel_size)):
        line = T[tuple(slice(None) if a == ax_ else 0 for a in range(3))][: n // 2 + 1]
        out.append(mtf50_fwhm(line, n * vs))
    return np.array(out)


def beta_for_target(F, H, target):
    """beta whose predicted transaxial resolution (mean of x, y) is target:
    bisection in log(beta)"""
    lo, hi = -8.0, 4.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (
            (mid, hi)
            if predicted_resolution(F, H, 10**mid)[:2].mean() < target
            else (lo, mid)
        )
    return 10 ** (0.5 * (lo + hi))


def measured_resolution(d, v):
    """resolution (mm, x y z) of the response d at voxel v: per axis the line
    spread function (sum over the other axes in a box around v), its Fourier
    transform, k50 -> FWHM of the Gaussian with the same MTF50"""
    box = tuple(
        slice(max(c - LSF_BOX, 0), min(c + LSF_BOX + 1, n))
        for c, n in zip(v, img_shape)
    )
    dl = d[box]
    out = []
    for ax_, vs in enumerate(voxel_size):
        lsf = dl.sum(axis=tuple(a for a in range(3) if a != ax_))
        T = np.abs(np.fft.rfft(lsf, 256))
        out.append(mtf50_fwhm(T / T[0], 256 * vs))
    return np.array(out)


# %%
# **Measurement.**  We reconstruct the noise-free data twice: of the phantom,
# and of the phantom plus all probes (each a single voxel of
# ``amp`` times the local activity).  The difference is the measured response
# :footcite:p:`Fessler1996,Ahn2008`.  For MAP, both reconstructions must be
# (nearly) converged: we use SVRG :footcite:p:`Johnson2013` with the same 14
# subsets as OSEM and the EM preconditioner with the majorizer curvature of
# the prior (see
# :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`), with
# a safeguard against divergence at low counts (below).  The second run is
# warm-started from the first and uses the same subset order, so that the
# difference of the two runs comes from the probes, not from the algorithm.


def objective(prior, x, y_k, s_k, backproject=True):
    """Objective (Kullback-Leibler divergence + prior, in float64, zero data
    term for a perfect fit, to keep the rounding error small) and the subset
    back projections A_k^T (y_k / ybar_k) at x."""
    r, obj = [], float(prior(x))
    for k in range(num_subsets):
        yb = A_sub[k](x) + s_k[k]
        yb64 = xp.astype(yb, xp.float64)
        y64 = xp.astype(y_k[k], xp.float64)
        pos = y64 > 0
        kl = (
            yb64
            - y64
            + xp.where(pos, y64 * xp.log(xp.where(pos, y64, 1.0) / yb64), 0.0)
        )
        obj += float(xp.sum(kl))
        if backproject:
            r.append(A_sub[k].adjoint(y_k[k] / yb))
    return obj, r


def solve(prior, y, s_, x_start, epochs, seed=0, mode=None, history=None):
    """SVRG for min_x D(A x + s; y) + prior(x), x >= 0: an anchor every second
    epoch (all subset back projections stored, full preconditioned step,
    preconditioner update), variance-reduced subset steps.  The diagonal
    preconditioner needs no projections; mode (default: precond_update) sets
    whether it is recomputed only at the anchors ("anchor"), every epoch
    ("epoch"), or before every subset step ("subset").

    Safeguard: the objective is evaluated at every anchor (from the forward
    projections of the anchor pass, almost free).  If it increased since the
    last anchor by more than a relative 1e-6 (rounding: close to convergence
    the changes are tiny), we return to that anchor and halve the step size.
    At low counts, with few counts per subset, plain SVRG with step size 1
    can diverge.

    The objective is also checked after the last epoch (one extra forward
    pass): if it increased, the last anchor is returned.  If history is a
    list, (epoch, objective) is appended at every anchor and at the end."""
    mode = precond_update if mode is None else mode
    y_k = [y[sl] for sl in slices]
    s_k = [s_[sl] for sl in slices]
    rng_ = np.random.default_rng(seed)
    x, step, last = x_start, 1.0, None
    for epoch in range(epochs):
        if epoch % 2 == 0:
            obj, r_anchor = objective(prior, x, y_k, s_k)
            if history is not None:
                history.append((epoch, obj))
            if last is not None and obj > last["obj"] + 1e-6 * abs(last["obj"]):
                step /= 2  # diverging: back to the last anchor, smaller steps
                x, r_anchor, obj = last["x"], last["r"], last["obj"]
            grad_anchor = S - sum(r_anchor)
            p = diagonal_em_preconditioner(x, S, prior, mask=fov)
            last = {"x": x, "r": r_anchor, "obj": obj}
            x = xp.clip(x - step * p * (grad_anchor + prior.gradient(x)), 0, None)
        elif mode == "epoch":
            p = diagonal_em_preconditioner(x, S, prior, mask=fov)
        for k in rng_.permutation(num_subsets):
            if mode == "subset":
                p = diagonal_em_preconditioner(x, S, prior, mask=fov)
            yb = A_sub[k](x) + s_k[k]
            g = grad_anchor - num_subsets * (
                A_sub[k].adjoint(y_k[k] / yb) - r_anchor[k]
            )
            x = xp.clip(x - step * p * (g + prior.gradient(x)), 0, None)
    obj = objective(prior, x, y_k, s_k, backproject=False)[0]
    if obj > last["obj"] + 1e-6 * abs(last["obj"]):
        x, obj = last["x"], last["obj"]
    if history is not None:
        history.append((epochs, obj))
    if step < 1:
        print(f"  SVRG ({mode}): step size reduced to {step:g}")
    return x


def probe_image(x_ref, amp):
    e = np.zeros(img_shape, np.float32)
    for v in PROBE_VOX.values():
        e[v] = amp * float(x_ref[v])
    return xp.asarray(e, device=dev)


# %%
# 4. Designing :math:`\kappa`
# ---------------------------
#
# The prior is :math:`R(x) = \sum_j \sum_{k \in N_j} w_{jk}\,\kappa_j \kappa_k\,
# \psi(x_j, x_k)`.  If :math:`\hat F_j` varies across the image only by a
# factor (its shape stays the same), the response is the same everywhere if
# :math:`\kappa_j^2 \hat H` follows that factor
# :footcite:p:`Fessler1996,Qi2000`:
#
# - **quadratic prior** (curvature independent of the image):
#   :math:`\kappa_j^2 = F_{jj} = [A^T \operatorname{diag}(1/\bar y) A]_{jj}`,
#   which we approximate by :math:`[A^T (A 1 / \bar y)]_j` (one forward and
#   one back projection), at the pilot image :math:`x_s`;
# - **RDP**: its curvature falls like :math:`1/x`, so
#   :math:`\kappa_j^2 = \max(x_{s,j}, 0.1\,\bar x) \cdot F_{jj}`, with the
#   mean activity :math:`\bar x` of the body (the floor keeps
#   :math:`\kappa` finite where :math:`x_s \to 0`).
#
# With these :math:`\kappa`, :math:`\beta` is unit-free: it does not depend
# on the count level or the activity scale.  We also clip :math:`\kappa^2` at
# 10 % of its median in the body, to keep some smoothing outside.  "No
# :math:`\kappa`" uses the mean of the designed :math:`\kappa^2` in the body
# everywhere.

NB = NeighbourDifference(
    img_shape, "full", voxel_size=voxel_size, distance_weighting="inverse"
)


def pilot(y, s_):
    """pilot image x_s (OSEM smoothed 8 mm), Fisher diagonal, body mask, mean activity"""
    x_osem = osem(y, s_)
    x_s = xp.clip(gaussian_smooth(x_osem, kappa_filter_fwhm_mm), 0, None)
    F = A.adjoint(A(xp.ones_like(x_s)) / (A(x_s) + s_))
    obj = x_s > 0.1 * xp.max(x_s)
    return x_osem, x_s, F, obj, float(xp.mean(x_s[obj]))


def make_prior(kind, kappa_mode, x_s, F, obj, x_bar):
    """prior factory beta -> prior, for kind 'quad' or 'rdp' and kappa
    'designed' or 'none'"""
    k2 = xp.clip(x_s, rdp_floor * x_bar, None) * F if kind == "rdp" else F
    k2 = xp.clip(k2, 0.1 * float(np.median(np_(k2[obj]))), None)
    if kappa_mode == "none":
        k2 = xp.full(img_shape, float(xp.mean(k2[obj])), dtype=xp.float32, device=dev)
    kappa = xp.sqrt(k2)
    if kind == "rdp":
        eps = 1e-3 * float(xp.max(x_s))
        return lambda b: RelativeDifferencePrior(
            img_shape, eps=eps, gamma=rdp_gamma, beta=b, diff_op=NB, kappa=kappa
        )
    return lambda b: PairwisePrior(
        QuadraticPotential(), neighbourhood=NB, kappa=kappa, beta=b
    )


# %%
# 5. Noise-free data: resolution across the field of view
# -------------------------------------------------------
#
# For every method: choose :math:`\beta` (MAP) or the post-filter (OSEM) for
# the target resolution at the **centre**, then measure the resolution at all
# probes.  The OSEM filter is calibrated on the measured response (OSEM has
# no closed-form prediction).

x_osem0, x_s0, F0, obj0, xbar0 = pilot(ybar, s)
centre = PROBE_VOX["centre"]

METHODS = {
    "OSEM + filter": None,
    "quadratic, no kappa": ("quad", "none"),
    "quadratic, designed kappa": ("quad", "designed"),
    "RDP, designed kappa": ("rdp", "designed"),
}
res = (
    {}
)  # method -> dict(probe -> measured (x, y, z) per amplitude), predicted, beta, responses

for method, spec in METHODS.items():
    t = time.time()
    r = {"meas": {}, "pred": {}, "resp": {}}
    if spec is None:
        # OSEM of the data with probes minus OSEM without; then find the
        # Gaussian filter giving the target transaxial resolution at the centre
        diffs = {
            amp: np_(osem(ybar + A(probe_image(x_osem0, amp)), s) - x_osem0)
            for amp in probe_amps
        }
        lo, hi = 0.0, 20.0
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            dm = np_(
                gaussian_smooth(
                    xp.asarray(diffs[1.0].astype(np.float32), device=dev), mid
                )
            )
            lo, hi = (
                (mid, hi)
                if measured_resolution(dm, centre)[:2].mean() < target_fwhm_mm
                else (lo, mid)
            )
        r["filter_fwhm"] = post_fwhm = 0.5 * (lo + hi)
        if post_fwhm < 0.1:
            print("note: OSEM alone is already blurrier than the target at the centre")
        for amp, dd in diffs.items():
            dm = np_(
                gaussian_smooth(
                    xp.asarray(dd.astype(np.float32), device=dev), post_fwhm
                )
            )
            r["meas"][amp] = {
                k: measured_resolution(dm, v) for k, v in PROBE_VOX.items()
            }
            r["resp"][amp] = dm
        print(f"{method}: post-filter {post_fwhm:.2f} mm  ({time.time() - t:.0f} s)")
    else:
        pf = make_prior(*spec, x_s0, F0, obj0, xbar0)
        Fc, Hc = lir_spectra(x_s0, pf(1.0), centre)
        r["beta"] = beta = beta_for_target(Fc, Hc, target_fwhm_mm)
        prior = pf(beta)
        for k, v in PROBE_VOX.items():
            Fv, Hv = lir_spectra(x_s0, pf(1.0), v)
            r["pred"][k] = predicted_resolution(Fv, Hv, beta)
        x_c = solve(prior, ybar, s, xp.where(fov, x_s0, 0.0), num_epochs)
        r["x"] = x_c
        amps = probe_amps if spec[1] == "designed" else probe_amps[:1]
        for amp in amps:
            yp = ybar + A(probe_image(x_s0, amp))
            x_p = solve(prior, yp, s, x_c, num_epochs_warm)
            d = np_(x_p - x_c)
            r["meas"][amp] = {
                k: measured_resolution(d, v) for k, v in PROBE_VOX.items()
            }
            r["resp"][amp] = d
        print(f"{method}: beta {beta:.3g} ({time.time() - t:.0f} s)")
    res[method] = r

# %%
# **Measured (and predicted) transaxial resolution.**  Filled markers:
# measured; open markers: predicted from the local Fourier analysis.

names = list(PROBES)
fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
for i, (method, r) in enumerate(res.items()):
    xs_ = np.arange(len(names)) + 0.15 * (i - 1.5)
    meas = [r["meas"][1.0][k][:2].mean() for k in names]
    ax.plot(xs_, meas, "o", color=EXAMPLE_COLORS[i], ms=8, label=method)
    if r["pred"]:
        ax.plot(
            xs_,
            [r["pred"][k][:2].mean() for k in names],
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
ax.legend(ncols=2)
plt.show()

print(f"{'transaxial resolution (mm)':28s}" + "".join(f"{k:>11s}" for k in names))
for method, r in res.items():
    print(
        f"{method:28s}"
        + "".join(f"{r['meas'][1.0][k][:2].mean():11.1f}" for k in names)
    )
    if r["pred"]:
        print(
            f"{'  predicted':28s}"
            + "".join(f"{r['pred'][k][:2].mean():11.1f}" for k in names)
        )

# %%
# In our run (GPU):
#
# ==========================  ======  ====  =====  ===  ===  ====  =========  ==========
# transaxial resolution (mm)  centre  left  right  top  hot  cold  axial end  background
# ==========================  ======  ====  =====  ===  ===  ====  =========  ==========
# OSEM + filter (5.32 mm)     6.0     6.2   6.5    5.8  6.0  7.0   6.2        6.2
# quadratic, no kappa         6.0     5.0   5.6    5.3  7.9  4.4   8.7        5.9
# quadratic, designed kappa   5.9     6.6   6.4    5.8  6.2  5.7   6.0        6.3
# RDP, designed kappa         5.8     6.7   6.6    5.5  6.2  5.7   5.9        6.3
# ==========================  ======  ====  =====  ===  ===  ====  =========  ==========
#
# - Without :math:`\kappa` the resolution varies by a factor 2 (4.4 to
#   8.7 mm): the axial end of the scanner (fewer LORs) and the hot region
#   (more counts, more Poisson noise, less information per count) are much
#   blurrier, the cold region is sharper.
# - The designed :math:`\kappa` makes it nearly uniform (5.5 to 6.7 mm), for
#   the quadratic prior and for the RDP.  The prediction (open markers)
#   agrees with the measurement within 0.2 mm in most places; the largest
#   difference (0.4 mm) is in the cold region, which is small compared with
#   the window of the local Fourier analysis.
# - Post-smoothed OSEM is nearly as uniform (5.8 to 7.0 mm) without any
#   design: the EM step :math:`x / A^T 1` is normalised by the sensitivity,
#   so after a few epochs every region has converged about equally far.
#   It is blurrier in the cold region, where OSEM converges slowly.  MAP
#   needs the designed :math:`\kappa` to match this.
#
# **The responses.**  Each column a probe, each pair of rows a method: the
# transaxial (x-y) and the coronal (x-z) slice through the probe, 62.5 mm
# wide, normalised to the value at the probe.  The coronal slices show the
# whole axial FOV (44 mm): the responses are much narrower in z.

fig, axs = plt.subplots(
    2 * len(res),
    len(names),
    figsize=(13, 13),
    layout="constrained",
    height_ratios=[1, 0.75] * len(res),
)
for i, (method, r) in enumerate(res.items()):
    for j, k in enumerate(names):
        v = PROBE_VOX[k]
        d = r["resp"][1.0]
        xs_ = slice(v[0] - 12, v[0] + 13)
        e_xy = [-31.25, 31.25, -31.25, 31.25]
        e_xz = [
            -31.25,
            31.25,
            coords[2][0] - coords[2][v[2]],
            coords[2][-1] - coords[2][v[2]],
        ]
        for row, crop, e in (
            (2 * i, d[xs_, v[1] - 12 : v[1] + 13, v[2]], e_xy),  # transaxial (x-y)
            (2 * i + 1, d[xs_, v[1], :], e_xz),  # coronal (x-z)
        ):
            axs[row, j].imshow(
                crop.T / d[v],
                origin="lower",
                cmap="Greys",
                vmin=-0.1,
                vmax=1,
                extent=e,
            )
            axs[row, j].set_xticks([])
            axs[row, j].set_yticks([])
        if i == 0:
            axs[0, j].set_title(k)
    axs[2 * i, 0].set_ylabel(f"{method}\nx-y", fontsize="small")
    axs[2 * i + 1, 0].set_ylabel("x-z", fontsize="small")
plt.show()

# %%
# 6. Resolution is complicated
# ----------------------------
#
# **Anisotropy.**  The responses are wider in y than in x.  Frequencies along
# y are measured by LORs along x, which cross up to 260 mm of water in our
# elliptical body (170 mm along y): they are attenuated more and carry less
# information.  A scalar :math:`\kappa_j` scales the prior at voxel
# :math:`j` equally in all directions: it can set the *mean* resolution, not
# the ratio of x and y.  With the designed :math:`\kappa`, x is uniform
# (5.4 to 5.9 mm), y is not (5.7 mm at the top, 7.5 and 7.8 mm at the left
# and right ends of the body).  Correcting it needs directional weights
# :footcite:p:`Stayman2000,Nuyts2003` (a topic for another example).
#
# The **axial** resolution is about twice as fine (2.8 to 3.7 mm): this short
# scanner (44 mm axial FOV) measures axial frequencies with many more LORs
# than transaxial ones (and our voxels are 2.0 mm axially, 2.5 mm
# transaxially).  We set the target only for the transaxial resolution.

r = res["quadratic, designed kappa"]
fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
for a, lab in enumerate(("x", "y", "z")):
    ax.plot(
        np.arange(len(names)) + 0.15 * (a - 1),
        [r["meas"][1.0][k][a] for k in names],
        "o",
        ms=8,
        color=EXAMPLE_COLORS[a],
        label=lab,
    )
ax.set_xticks(range(len(names)), names)
ax.set_ylabel("resolution (mm)")
ax.set_title("quadratic prior, designed kappa: resolution per axis")
ax.legend(ncols=3)
plt.show()

# %%
# **Contrast dependence.**  The quadratic prior is linear around the
# solution: a 20 times stronger probe gives a 20 times stronger, otherwise
# identical response.  The RDP penalises relative differences: for the
# strong probe its curvature is lower and the response is sharper
# :footcite:p:`Ahn2008`: 4.5 to 5.4 mm instead of 5.5 to 6.7 mm.  OSEM is
# nearly linear here (0.2 to 0.6 mm sharper).  "The" resolution of an
# edge-preserving prior depends on the object.

print(f"{'transaxial resolution (mm)':34s}" + "".join(f"{k:>11s}" for k in names))
for method, r in res.items():
    for amp in r["meas"]:
        print(
            f"{method + f', probe x{amp:g}':34s}"
            + "".join(f"{r['meas'][amp][k][:2].mean():11.1f}" for k in names)
        )

fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained", sharey=True)
c = PROBE_VOX["centre"]
for a, method in zip(
    ax, ("OSEM + filter", "quadratic, designed kappa", "RDP, designed kappa")
):
    for i, amp in enumerate(probe_amps):
        prof = res[method]["resp"][amp][c[0] - 15 : c[0] + 16, c[1], c[2]]
        a.plot(
            coords[0][c[0] - 15 : c[0] + 16] - coords[0][c[0]],
            prof / prof.max(),
            color=EXAMPLE_COLORS[i],
            label=f"probe x{amp:g}",
        )
    a.set_title(method)
    a.set_xlabel("x (mm)")
ax[0].set_ylabel("normalised response")
ax[0].legend()
plt.show()

# %%
# 7. Low counts
# -------------
#
# Now Poisson data at two lower count levels.  With the designed
# :math:`\kappa`, :math:`\beta` stays the same at every count level (it is
# unit-free); the OSEM post-filter as well.  Only the pilot image (and so
# :math:`\kappa`) is computed from the noisy data.
#
# We report the noise (coefficient of variation in a uniform region), the
# mean of the hot and cold regions, and the number of **isolated hot
# voxels**: voxels above three times the background median with no neighbour
# above half their value (inside the body), or above the background median
# (outside).

uni = (((X + 40) / 25) ** 2 + ((Y + 45) / 20) ** 2 <= 1) & (np.abs(Z) < 15)
hot_core = ((X + 50) ** 2 + (Y - 20) ** 2 <= 15**2) & (np.abs(Z) < 15)
cold_core = (((X - 60) / 20) ** 2 + ((Y + 15) / 15) ** 2 <= 1) & (np.abs(Z) < 15)
far = ~binary_dilation(body, iterations=3) & fov_np
fp = np.ones((3, 3, 3), bool)
fp[1, 1, 1] = False


def isolated_hot(x):
    med = np.median(x[body])
    nmax = maximum_filter(x, footprint=fp, mode="constant")
    iso = nmax < 0.5 * x
    return int((iso & body & (x > 3 * med)).sum()), int((iso & far & (x > med)).sum())


rng = np.random.default_rng(1)
low = {}
conv_problems = {}  # for the convergence check (section 8)
for counts in counts_low:
    fac = counts / counts_high
    y = xp.asarray(rng.poisson(np_(fac * ybar)).astype(np.float32), device=dev)
    x_osem, x_s, F, obj, x_bar = pilot(y, fac * s)
    imgs = {
        "OSEM + filter": gaussian_smooth(x_osem, res["OSEM + filter"]["filter_fwhm"])
    }
    for method in ("quadratic, designed kappa", "RDP, designed kappa"):
        pf = make_prior(*METHODS[method], x_s, F, obj, x_bar)
        problem = (pf(res[method]["beta"]), y, fac * s, xp.where(fov, x_s, 0.0))
        imgs[method] = solve(*problem, num_epochs)
        conv_problems[(counts, method)] = problem
    low[counts] = {}
    for method, im in imgs.items():
        xn = np_(im) / (fac * scale)  # in units of the true activity
        iso_in, iso_out = isolated_hot(xn)
        low[counts][method] = xn
        print(
            f"{counts:.0e} counts  {method:27s} "
            f"resolution {res[method]['meas'][1.0]['background'][:2].mean():.1f} mm  "
            f"CoV {xn[uni].std() / xn[uni].mean():.3f}  "
            f"hot {xn[hot_core].mean():.2f} (4)  cold {xn[cold_core].mean():.2f} (0.25)  "
            f"isolated hot voxels in/out {iso_in}/{iso_out}  max outside {xn[far].max():.2f}"
        )

fig, axs = plt.subplots(
    2 * len(counts_low),
    3,
    figsize=(12, 4.2 * len(counts_low)),
    layout="constrained",
    height_ratios=[1, 0.3] * len(counts_low),
)
for i, counts in enumerate(counts_low):
    for j, (method, xn) in enumerate(low[counts].items()):
        kw = {"origin": "lower", "cmap": "Greys", "vmin": 0, "vmax": 2.5}
        axs[2 * i, j].imshow(xn[:, :, img_shape[2] // 2].T, extent=ext, **kw)
        axs[2 * i, j].set_ylim(-100, 100)
        axs[2 * i + 1, j].imshow(xn[:, iy0, :].T, extent=ext_xz, **kw)
        axs[2 * i, j].set_title(f"{method}, {counts:.0e} counts", fontsize="small")
        for a in (axs[2 * i, j], axs[2 * i + 1, j]):
            a.set_xticks([])
            a.set_yticks([])
    axs[2 * i, 0].set_ylabel("transaxial", fontsize="small")
    axs[2 * i + 1, 0].set_ylabel("coronal", fontsize="small")
plt.show()

# %%
# In our run (GPU):
#
# =========  ==============  ====  ===============  ==========================
# counts     method          CoV   isolated in/out  max outside (background 1)
# =========  ==============  ====  ===============  ==========================
# 3e6        OSEM + filter   0.17  0 / 0            0.3
# 3e6        quadratic       0.20  0 / 0            0.3
# 3e6        RDP             0.27  141 / 23         2.7
# 3e5        OSEM + filter   0.44  0 / 0            2.1
# 3e5        quadratic       0.55  0 / 0            0.9
# 3e5        RDP             1.50  774 / 514        8.3
# =========  ==============  ====  ===============  ==========================
#
# - At the same resolution at the centre, the quadratic prior is slightly
#   *noisier* than post-smoothed OSEM.  With a quadratic prior, MAP is not
#   better than post-smoothed ML at matched resolution
#   :footcite:p:`Nuyts2003`; its advantages are convergence (the result
#   does not depend on the number of iterations) and the resolution design.
# - The RDP produces **isolated hot voxels**, inside and outside the body,
#   already at 3e6 counts.  A single voxel far above its neighbours costs
#   the RDP little (it penalises *relative* differences), so once the noise
#   is large, the image breaks up into spikes.  The prediction (section 3)
#   assumes small perturbations and cannot see this.  The low floor of the
#   RDP :math:`\kappa` (0.1 of the mean activity), which gives the cold
#   region the target resolution, also means less smoothing in cold regions
#   and outside the body.
#   The spikes are not an artefact of stopping early: the closer SVRG gets
#   to the solution, the more spikes (at 3e5 counts, with the preconditioner
#   updated only at the anchors: CoV 1.21 after 50 epochs, 1.46 after 150;
#   see also section 8).  They belong to the RDP solution.
# - At 3e5 counts, SVRG needed the safeguard (step size reduced to 1/2
#   for the quadratic prior and 1/4 for the RDP).  Only
#   full-gradient steps with the EM preconditioner (and MAP-EM) are
#   guaranteed to decrease the objective with step size 1; SVRG converges
#   only with a step size small compared with the inverse curvature of the
#   *subset* objectives.  At low counts, with few counts per subset, the
#   subset gradients differ a lot (and the variance-reduced gradient
#   multiplies their differences by the number of subsets); the Poisson
#   curvature :math:`y / \bar y^2` is large where :math:`\bar y` is small
#   (outside the body); and the preconditioner, computed at the anchor, is
#   too large where the RDP curvature (:math:`\sim 1/x`) grows between
#   anchors.  Step size 1 is a heuristic that works at high counts.

# %%
# 8. Convergence of SVRG
# ----------------------
#
# How close to convergence are the low-count reconstructions after
# ``num_epochs`` epochs, and does it matter how often the diagonal
# preconditioner is updated?  We rerun the low-count problems with the
# preconditioner recomputed only at the anchors, every epoch, and before
# every subset step, and plot the objective :math:`f` relative to the lowest
# value :math:`f^*` found (by a run with three times as many epochs).  The x
# axis counts epochs: in every mode an anchor epoch costs one extra pass over
# all subsets, and updating the preconditioner costs no projections (only
# the prior curvature, which for the RDP is not negligible).  An
# upward jump is an anchor at which the objective increased: the safeguard
# returns to the previous anchor and halves the step size.

modes = ("anchor", "epoch", "subset")
fig, axs = plt.subplots(
    1, len(conv_problems), figsize=(3.6 * len(conv_problems), 3.6), layout="constrained"
)
for ax, ((counts, method), problem) in zip(np.atleast_1d(axs), conv_problems.items()):
    hist = {}
    for mode in modes:
        hist[mode] = []
        t0 = time.time()
        solve(*problem, num_epochs, mode=mode, history=hist[mode])
        print(
            f"{counts:.0e} counts  {method:27s} {mode:7s} "
            f"final objective {hist[mode][-1][1]:.8e}  ({time.time() - t0:.0f} s)"
        )
    ref = []
    solve(*problem, 3 * num_epochs, mode="subset", history=ref)
    f_star = min(o for h in [*hist.values(), ref] for _, o in h)
    print(f"{counts:.0e} counts  {method:27s} lowest objective {f_star:.8e}")
    for i, mode in enumerate(modes):
        e, o = np.array(hist[mode]).T
        ax.semilogy(
            e,
            np.maximum((o - f_star) / abs(f_star), 1e-12),
            "o-",
            ms=3,
            color=EXAMPLE_COLORS[i],
            label=f"update at {mode}",
        )
    ax.set_title(f"{method.split(',')[0]}, {counts:.0e} counts", fontsize="small")
    ax.set_xlabel("epoch")
    ax.grid(ls=":")
np.atleast_1d(axs)[0].set_ylabel("(f - f*) / |f*|")
np.atleast_1d(axs)[0].legend(fontsize="small")
plt.show()

# %%
# In our run (GPU, 50 epochs, 14 subsets):
#
# - At 3e6 counts all three modes converge alike, to a relative gap of
#   about 1e-8 (quadratic) and 1e-7 (RDP).
# - At 3e5 counts the safeguard halves the step size a few times in the
#   first 20 epochs (the spikes).  For the quadratic prior the modes end
#   alike (about 1e-6).  For the RDP, updating the preconditioner before
#   every subset step ends about 4 times closer (2e-5 instead of 7e-5): the
#   RDP curvature changes quickly in low-activity voxels, and an outdated
#   preconditioner forces smaller steps.  It costs no projections, but
#   evaluating the RDP curvature 14 times per epoch is not free (17 instead
#   of 11 s for 50 epochs); at equal time it still wins clearly, so we use
#   it by default (``precond_update``).
# - A relative gap of 1e-4 is not converged for the RDP at low counts: the
#   noise and the number of spikes still grow (section 7).  Fewer subsets
#   or more epochs help.

# %%
# **Summary**
#
# - The resolution of MAP reconstruction varies across a 3D TOF scanner;
#   the designed :math:`\kappa` (from one forward and one back projection)
#   makes it nearly uniform, and the local Fourier analysis predicts it well.
# - Quote resolution as the FWHM of the Gaussian with the same MTF50: the
#   FWHM of the sharply peaked LIR underestimates the blur.
# - Resolution is anisotropic, and for edge-preserving priors it depends on
#   the contrast: a single number is only a summary.
# - Always use the same resolution model for the data and the
#   reconstruction.  (The PETRIC reference reconstructions use none.)

print(f"total time {(time.time() - T0) / 60:.1f} min")

# %%
# References
# ----------
#
# .. footbibliography::
