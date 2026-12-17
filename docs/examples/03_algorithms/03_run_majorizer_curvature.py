"""
Why the curvature of the prior must be a majorizer
===================================================

:bdg-primary:`reconstruction` :bdg-secondary:`advanced` :bdg-light:`CPU`

The relative difference prior (RDP, :class:`.RelativeDifferencePotential`)

.. math::

    R(x) = \\sum_{(j,k)} w_{jk}\\,
    \\frac{(x_j - x_k)^2}{x_j + x_k + \\gamma |x_j - x_k| + \\varepsilon},
    \\qquad x \\geq 0,

is the most widely used edge-preserving prior in clinical PET.  It enters
the objective :math:`\\Phi = D + \\beta R` with the data fidelity :math:`D`
and the weight :math:`\\beta`.  Algorithms
with a fixed step size -- MAP-EM, or preconditioned (stochastic) gradient
methods such as SVRG -- need a curvature :math:`c` of :math:`\\beta R`.  A common
choice is :math:`2\\,\\operatorname{diag}(\\nabla^2 R)` (times :math:`\\beta`), which is cheap but not
an upper bound of the prior.  This example shows where it fails and that the
**separable majorizer**
(:meth:`.PairwisePrior.separable_majorizer_curvature`) does not -- for the
RDP and, in short, for the log-cosh prior.  The theory is in
:doc:`/theory/curvature`.

**You will learn**

- why :math:`2\\,\\operatorname{diag}(\\nabla^2 R)` can be orders of
  magnitude too small for a voxel next to a much colder neighbour, and why
  this gets worse with the edge preservation (:math:`\\gamma` of the RDP,
  small :math:`\\delta` of log-cosh),
- how MAP-EM (De Pierro) and a preconditioned gradient method behave with
  both curvatures at a sharp edge in a low-sensitivity region (as at the
  axial ends of a PET scanner),
- why the preconditioner needs a small **floor** on the image
  (:func:`.diagonal_em_preconditioner`),
- how to use spatially variant :math:`\\kappa_j \\kappa_k` weights.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py` (MAP-EM and
preconditioned gradient descent with :class:`.PairwisePrior`).
"""

# %%
# 0. Setup
# --------
#
# The forward model of this example is a cheap image-space model, so it runs
# on the CPU with NumPy (and SciPy for a reference solution).

import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from parallelproj._examples_utils import EXAMPLE_COLORS
from parallelproj.functions import (
    C2AffineObjective,
    LogCoshPotential,
    NegPoissonLogL,
    PairwisePrior,
    RelativeDifferencePotential,
    diagonal_em_preconditioner,
)
from parallelproj.operators import (
    CompositeLinearOperator,
    ElementwiseMultiplicationOperator,
    GaussianFilterOperator,
    NeighbourDifference,
)

rng = np.random.default_rng(1)

# %%
# 1. The curvature of one pair
# ----------------------------
#
# For one pair term :math:`f(a, b)` with :math:`a > b`, the second derivative
# with respect to the hotter voxel is
#
# .. math::
#
#     \frac{\partial^2 f}{\partial a^2} = \frac{2 (2b + \varepsilon)^2}{q^3},
#     \qquad q = a + b + \gamma (a - b) + \varepsilon,
#
# which goes to 0 if its neighbour :math:`b` goes to 0.  The optimal
# curvature of an isotropic quadratic majorizer of the pair term is
#
# .. math::
#
#     c^* = \frac{H(r, t; \gamma)}{a + b + \varepsilon},
#     \qquad r = b / a, \qquad t = \varepsilon / (a + b),
#
# with :math:`H` between :math:`8/9` and 4 for :math:`\gamma = 2`
# (:class:`.RelativeDifferencePotential` tabulates it once per
# :math:`\gamma`).  The first two panels compare
# :math:`2\, \partial^2 f / \partial x_j^2` with :math:`c^*` for the hot and
# the cold voxel of one pair as a function of the contrast :math:`r`.  A
# ratio below 1/2 means that a step with :math:`2 \operatorname{diag}(H)` can
# overshoot so much that the objective increases (:doc:`/theory/mm`).
#
# The third panel shows the same ratio for the **log-cosh** potential
# :math:`\delta \log\cosh(\Delta / \delta)` of the difference
# :math:`\Delta`: its majorizer curvature is :math:`2\,\omega(\Delta)` with
# Huber's :math:`\omega(t) = \phi'(t)/t`, and the ratio
# :math:`\phi''/\omega = 2u / \sinh(2u)`, :math:`u = \Delta/\delta`, decays
# exponentially across an edge: an edge-preserving log-cosh prior (small
# :math:`\delta`) has the same problem.

gammas = (0.0, 2.0, 4.0, 32.0)
r_plot = np.linspace(0, 1, 201)
eps_pair = 1e-3

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
for g, col in zip(gammas, EXAMPLE_COLORS):
    pair = PairwisePrior(RelativeDifferencePotential(gamma=g, eps=eps_pair), (2,))
    hot, cold = [], []
    for r in r_plot:
        x2 = np.array([1.0, r])
        c = pair.separable_majorizer_curvature(x2)
        d2 = 2 * pair.hessian_diag(x2)
        hot.append(d2[0] / c[0])
        cold.append(d2[1] / c[1])
    ax[0].semilogy(r_plot, hot, color=col, label=f"γ = {g:g}")
    ax[1].semilogy(r_plot, cold, color=col, label=f"γ = {g:g}")
for a, t in zip(ax[:2], ("RDP: hot voxel (pushed down)", "RDP: cold voxel (pulled up)")):
    a.set_xlabel("contrast r = min / max")
    a.set_title(t, loc="left")
lc = PairwisePrior(LogCoshPotential(delta=1.0), (2,))
u_plot = np.logspace(-2, 1.2, 200)
ratio_lc = [
    float((2 * lc.hessian_diag(np.array([u, 0.0])) / lc.separable_majorizer_curvature(np.array([u, 0.0])))[0])
    for u in u_plot
]
ax[2].loglog(u_plot, ratio_lc, color=EXAMPLE_COLORS[0])
ax[2].set_xlabel(r"difference / $\delta$")
ax[2].set_title("log-cosh (both voxels)", loc="left")
for a in ax:
    a.axhline(0.5, color="0.4", ls=":", lw=1)
    a.set_ylim(1e-7, 2)
ax[0].set_ylabel(r"$2\,\partial^2 f / \partial x_j^2 \;/\; c^*$")
ax[1].legend()
fig.show()

# %%
# For the hot voxel the ratio goes to 0 for every :math:`\gamma`; there the
# prior pushes the voxel *down*, and EM-type updates (which keep
# :math:`x > 0`) are protected.  For the cold voxel, which the prior pulls
# *up*, the worst ratio is about 0.67 for :math:`\gamma = 2`, 0.27 for
# :math:`\gamma = 4` and 0.007 for :math:`\gamma = 32`.  Hence MAP-EM with
# :math:`2 \operatorname{diag}(H)` typically survives :math:`\gamma = 2`, but
# fails for larger :math:`\gamma` -- including the :math:`\gamma = 4` used
# in the other examples -- once the prior is strong enough.

# %%
# 2. A sharp edge in a low-sensitivity region
# -------------------------------------------
#
# A 64 x 64 image with a warm background (1), two lesions (contrast 4 and 8)
# and a hot structure that touches the first rows.  The forward model is a
# nearly diagonal matrix :math:`A = \operatorname{diag}(\nu\, a)\, B` with a
# small Gaussian blur :math:`B` (:math:`\sigma` = 1 pixel) and a
# **triangular sensitivity profile** :math:`a` along the rows (1 in the
# centre, 0.02 in the first and last rows), as along the axis of a PET
# scanner.  The object ends two rows before the image edge: a sharp edge
# where the sensitivity is lowest -- the setting that is notoriously hard for
# preconditioned algorithms.  Low counts (:math:`\nu = 3` expected counts per voxel at
# sensitivity 1, ``counts`` below) and a contamination of 20 %.

n = 64
x_true = np.zeros((n, n))
x_true[2:-2, 4:-4] = 1.0
x_true[18:28, 14:24] = 4.0
x_true[40:44, 42:46] = 8.0
x_true[2:5, 30:36] = 4.0

counts = 3.0
sens_profile = 0.02 + 0.98 * (1 - np.abs(np.linspace(-1, 1, n)))
sens_rows = np.repeat(sens_profile[:, None], n, axis=1)
A = CompositeLinearOperator(
    (
        ElementwiseMultiplicationOperator(counts * sens_rows),
        GaussianFilterOperator((n, n), sigma=1.0),
    )
)
s = 0.2 * counts * sens_rows
y = rng.poisson(A(x_true) + s).astype(float)
adjoint_ones = A.adjoint(np.ones((n, n)))
data_fidelity = C2AffineObjective(NegPoissonLogL(y), A, s)

# %%
# Like in practice, the reconstructions start from a few (10) MLEM iterations,
# written as EM-preconditioned steps along the built-in gradient.
# The MLEM image is noisy: isolated hot voxels next to voxels close to 0 --
# exactly the high local contrasts where the two curvatures differ.

x_mlem = np.full((n, n), float(np.sum(y - s) / np.sum(A(np.ones((n, n))))))
for _ in range(10):
    x_mlem = np.clip(
        x_mlem - (x_mlem / adjoint_ones) * data_fidelity.gradient(x_mlem), 0, None
    )

# %%
# The spatially variant weights :math:`w_{jk} = \kappa_j \kappa_k` of
# :footcite:t:`Tsai2020`, :math:`\kappa_j = \sqrt{[A^T (y / \bar y^2 \odot A 1)]_j}`,
# give a more uniform resolution (here normalised to a mean
# :math:`\kappa^2` of 1 inside the object).  :math:`\bar y` is computed from a
# heavily smoothed MLEM image, to keep the noise out of :math:`\kappa`.

ybar_smooth = A(gaussian_filter(x_mlem, 3.0)) + s
kappa = np.sqrt(A.adjoint(y / ybar_smooth**2 * A(np.ones((n, n)))))
kappa /= np.sqrt(np.mean(kappa[2:-2, 4:-4] ** 2))

fig, ax = plt.subplots(1, 4, figsize=(14, 3.4), layout="constrained")
im = ax[0].imshow(x_true, cmap="Greys", vmin=0, vmax=8)
ax[0].set_title("true activity")
fig.colorbar(im, ax=ax[0])
ax[1].semilogx(sens_profile, np.arange(n), color=EXAMPLE_COLORS[0])
ax[1].invert_yaxis()
ax[1].set_xlabel("sensitivity a (log)")
ax[1].set_ylabel("row ('axial' position)")
ax[1].set_title("triangular sensitivity")
im = ax[2].imshow(x_mlem, cmap="Greys", vmin=0, vmax=8)
ax[2].set_title("start: MLEM, 10 iterations")
fig.colorbar(im, ax=ax[2])
im = ax[3].imshow(kappa, cmap="Greys")
ax[3].set_title("κ (from smoothed MLEM)")
fig.colorbar(im, ax=ax[3])
fig.show()

# %%
# 3. Algorithms
# -------------
#
# **MAP-EM (De Pierro)** combines the EM surrogate of the data fidelity with
# a separable quadratic surrogate of the prior with curvature :math:`c`; the
# update of every voxel is the positive root of a quadratic.  It is monotone
# if :math:`c` majorizes the prior (more precisely, if :math:`c \geq c_{\rm
# maj} / 2` for a majorizing :math:`c_{\rm maj}`).
#
# **Preconditioned gradient descent (PGD)**, the full-gradient version of the
# SVRG steps of the other examples, with step size 1:
# :math:`x^+ = [x - p \odot \nabla\Phi(x)]_+` with
# :math:`p = \underline{x} / (A^T 1 + c(\underline{x})\, \underline{x})`
# (:func:`.diagonal_em_preconditioner`).  Without a floor
# (:math:`\underline{x} = x`), :math:`p_j \propto x_j`: a voxel that an
# overshooting step sets to 0 stays at 0 forever.  With the default floor,
# :math:`\underline{x} = \max(x, 10^{-3} \langle x \rangle)` with the mean
# :math:`\langle x \rangle` over the field of view.

num_iter = 300


def run(alg: str, prior: PairwisePrior, kind: str, rel_floor: float = 1e-3):
    """objective values and final image of MAP-EM or PGD with curvature kind"""
    if kind == "2 diag(H)":
        curvature = lambda z: 2 * prior.hessian_diag(z)  # noqa: E731
    else:
        curvature = prior.separable_majorizer_curvature
    x = x_mlem.copy()
    obj = [data_fidelity(x) + prior(x)]
    for _ in range(num_iter):
        if alg == "MAP-EM":
            c = curvature(x)
            x_em = x * (adjoint_ones - data_fidelity.gradient(x)) / adjoint_ones
            b = adjoint_ones + prior.gradient(x) - c * x
            with np.errstate(all="ignore"):
                sq = np.sqrt(b**2 + 4 * c * adjoint_ones * x_em)
                x = np.where(b > 0, 2 * adjoint_ones * x_em / (b + sq), (sq - b) / (2 * c))
        else:
            p = diagonal_em_preconditioner(x, adjoint_ones, curvature, rel_floor=rel_floor)
            x = np.maximum(x - p * (data_fidelity.gradient(x) + prior.gradient(x)), 0)
        with np.errstate(all="ignore"):
            obj.append(data_fidelity(x) + prior(x) if np.all(np.isfinite(x)) else np.nan)
        if not np.isfinite(obj[-1]):
            obj += [np.nan] * (num_iter + 1 - len(obj))
            break
    return np.array(obj), x


def reference(prior: PairwisePrior, x0: np.ndarray):
    """L-BFGS-B with bounds x >= 0 (SciPy) as reference optimum"""

    def fun(v):
        xv = v.reshape(n, n)
        return data_fidelity(xv) + prior(xv), (data_fidelity.gradient(xv) + prior.gradient(xv)).ravel()

    res = minimize(fun, x0.ravel(), jac=True, method="L-BFGS-B", bounds=[(0, None)] * x0.size,
                   options=dict(maxiter=20000, maxcor=30, ftol=1e-16, gtol=1e-12))
    return res.x.reshape(n, n), res.fun


# %%
# 4. Reconstructions
# ------------------
#
# Two settings: :math:`\gamma = 4` (the default of the other examples) and
# :math:`\gamma = 32` (strongly edge preserving), both with the
# :math:`\kappa` weights, :math:`\beta = 3 \nu`,
# :math:`\varepsilon = 10^{-3}` (of the background activity) and the full
# 3 x 3 neighbourhood with inverse-distance weights
# (:class:`.NeighbourDifference`).  The tables of :math:`H` for both
# values of :math:`\gamma` ship with parallelproj (other values are computed
# on first use, about 20 s, then cached on disk).

runs = {
    "MAP-EM, 2 diag(H)": ("MAP-EM", "2 diag(H)", 0.0),
    "MAP-EM, majorizer": ("MAP-EM", "majorizer", 0.0),
    "PGD, 2 diag(H), no floor": ("PGD", "2 diag(H)", 0.0),
    "PGD, 2 diag(H)": ("PGD", "2 diag(H)", 1e-3),
    "PGD, majorizer": ("PGD", "majorizer", 1e-3),
}
styles = {
    "MAP-EM, 2 diag(H)": (EXAMPLE_COLORS[7], "-"),
    "MAP-EM, majorizer": (EXAMPLE_COLORS[2], "-"),
    "PGD, 2 diag(H), no floor": (EXAMPLE_COLORS[1], ":"),
    "PGD, 2 diag(H)": (EXAMPLE_COLORS[1], "--"),
    "PGD, majorizer": (EXAMPLE_COLORS[0], "--"),
}

settings = (4.0, 32.0)
neighbours = NeighbourDifference((n, n), "full", distance_weighting="inverse")
results = {}
t0 = time.time()
for g in settings:
    prior = PairwisePrior(
        RelativeDifferencePotential(gamma=g, eps=1e-3),
        neighbourhood=neighbours,
        kappa=kappa,
        beta=3 * counts,
    )
    out = {name: run(alg, prior, kind, fl) for name, (alg, kind, fl) in runs.items()}
    best = min(out.values(), key=lambda o: np.nan_to_num(o[0][-1], nan=np.inf))[1]
    x_ref, f_ref = reference(prior, best)
    f_star = min(f_ref, *(np.nanmin(o[0]) for o in out.values()))
    results[g] = dict(out=out, x_ref=x_ref, f_star=f_star)
print(f"all reconstructions: {time.time() - t0:.0f} s")

# %%
# Number of iterations in which the objective **increased**, and the number
# of voxels stuck at 0 although the reference is clearly positive there.

print(f"{'':28s}" + "".join(f"{f'γ = {g:g}':>14s}" for g in settings))
for name in runs:
    cells = []
    for key in settings:
        r = results[key]
        obj, x = r["out"][name]
        if not np.all(np.isfinite(obj)):
            cells.append(f"{'diverged':>14s}")
            continue
        ups = int(np.sum(np.diff(obj) > 1e-12 * np.abs(obj[1:])))
        stuck = int(np.sum((x == 0) & (r["x_ref"] > 0.05)))
        cells.append(f"{ups:4d} up {stuck:4d} z")
    print(f"{name:28s}" + "".join(f"{c:>14s}" for c in cells))

# %%
# 5. Convergence
# --------------
#
# Relative distance to the optimum, :math:`(\Phi(x^k) - \Phi^*) / |\Phi^*|`.

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
for a, key in zip(ax, settings):
    r = results[key]
    for name, (obj, _) in r["out"].items():
        col, ls = styles[name]
        gap = np.maximum((obj - r["f_star"]) / abs(r["f_star"]), 1e-12)
        a.semilogy(gap, color=col, ls=ls, lw=1.8, label=name)
    a.set_title(f"γ = {key:g}", loc="left")
    a.set_xlabel("iteration")
    a.set_ylim(1e-9, 10)
ax[0].set_ylabel("relative objective gap")
ax[0].legend(fontsize=8)
fig.show()

# %%
# 6. Images
# ---------
#
# Reference and final images (top) and their difference to the reference
# (bottom) for :math:`\gamma = 32`.  With :math:`2 \operatorname{diag}(H)`,
# single voxels keep oscillating (the isolated red and blue dots), at hot
# voxels next to colder neighbours; the preconditioned gradient method
# without the floor leaves holes (voxels stuck at 0).  With the majorizer,
# both algorithms converge monotonically towards the reference; the small
# remaining differences at the edge of the low-sensitivity region shrink with
# more iterations (a large :math:`\gamma` converges more slowly).

r = results[32.0]
names = list(runs)
fig, ax = plt.subplots(2, 6, figsize=(17, 6.2), layout="constrained")
vmax = 1.1 * float(r["x_ref"].max())
ax[0, 0].imshow(r["x_ref"], cmap="Greys", vmin=0, vmax=vmax)
ax[0, 0].set_title("reference", fontsize=9)
ax[1, 0].imshow(x_mlem, cmap="Greys", vmin=0, vmax=vmax)
ax[1, 0].set_title("start (MLEM-10)", fontsize=9)
for k, name in enumerate(names):
    x = r["out"][name][1]
    finite = np.all(np.isfinite(x))
    ax[0, k + 1].imshow(np.nan_to_num(x), cmap="Greys", vmin=0, vmax=vmax)
    ax[0, k + 1].set_title(name if finite else f"{name}\n(diverged)", fontsize=9)
    im = ax[1, k + 1].imshow(np.nan_to_num(x - r["x_ref"]) if finite else np.zeros_like(x), cmap="RdBu_r", vmin=-1, vmax=1)
    ax[1, k + 1].set_title("difference to reference", fontsize=9)
fig.colorbar(im, ax=ax[1, :], shrink=0.8)
for a in ax.ravel():
    a.set_xticks([])
    a.set_yticks([])
fig.show()

# %%
# Summary
# -------
#
# - :math:`2 \operatorname{diag}(\nabla^2 R)` is not an upper bound of the
#   RDP.  It is up to many orders of magnitude too small for a voxel next to
#   a much colder neighbour, increasingly so for larger :math:`\gamma`.
# - With :math:`2 \operatorname{diag}(H)`, MAP-EM and the preconditioned
#   gradient method lose their monotonicity for :math:`\gamma = 32`.  For
#   :math:`\gamma = 4` they work in this small 2D problem with the full
#   neighbourhood, but there is no guarantee: with the axis neighbourhood or a
#   stronger prior, MAP-EM with :math:`2 \operatorname{diag}(H)` fails already
#   for :math:`\gamma \approx 3 - 5` (the cold-voxel ratio is 0.27 for
#   :math:`\gamma = 4`).  The log-cosh prior has the same problem for small
#   :math:`\delta`.
# - The **separable majorizer**
#   (:meth:`.PairwisePrior.separable_majorizer_curvature`) keeps
#   MAP-EM monotone for every :math:`\gamma`, and together with the floor of
#   :func:`.diagonal_em_preconditioner` it makes preconditioned gradient steps
#   with step size 1 robust.  Where :math:`2 \operatorname{diag}(H)` works, it
#   can be somewhat faster: it is not a guaranteed bound and therefore less
#   conservative.
# - The floor (:math:`\underline{x} = \max(x, 10^{-3} \langle x \rangle)`) matters for
#   preconditioners :math:`\propto x`: without it, voxels set to 0 by one
#   step stay at 0, whatever the value of :math:`\gamma`.
#
# .. seealso::
#
#    The theory: :doc:`/theory/curvature` and :doc:`/theory/preconditioners`.
#
#    **Next:** :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`
#    -- subset methods that converge (SVRG, SAGA-EM) with the RDP and 3D TOF
#    data.
#
# References
# ----------
#
# .. footbibliography::

# sphinx_gallery_thumbnail_number = 4
