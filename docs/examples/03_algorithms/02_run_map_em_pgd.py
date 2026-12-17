"""
MAP-EM and preconditioned gradient descent with a smooth prior
==============================================================

:bdg-primary:`reconstruction` :bdg-secondary:`intermediate` :bdg-light:`CPU or GPU`

.. warning::

    **Fewer iterations in the documentation.**  The documentation is built on
    CPU-only machines with a limited build time (Read the Docs), so on a CPU
    this example runs only 15 instead of 200 iterations, and the results shown
    here are **not converged**.  When you run it yourself, use the full number:
    on a GPU this happens automatically; on a CPU set the environment variable
    ``PARALLELPROJ_EXAMPLES_FULL_ITERATIONS=1`` (or increase the number in the
    code).

MLEM images become noisier with every iteration.  A prior :math:`R` turns
the reconstruction into a well-posed MAP problem,

.. math::

    \\hat x = \\operatorname*{argmin}_{x \\geq 0}\\; D(x) + \\beta R(x),

with the negative Poisson log-likelihood :math:`D`.  This example solves it
with the two basic algorithms for smooth priors, both with one forward and
one back projection per iteration:

- De Pierro's **MAP-EM** :footcite:p:`DePierro1995` keeps the simplicity of
  MLEM: every iteration minimises a separable surrogate of the objective in
  closed form, needs no step size and never increases the objective;
- **preconditioned gradient descent (PGD)** takes a projected gradient step
  with the diagonal EM-type preconditioner :math:`x / (S + c(x)\\, x)` and step
  size 1.  It needs only the gradient of the prior, and it is the building
  block of the subset methods (SVRG) of the later examples.

**You will learn**

- how to build smooth priors of neighbouring voxels with
  :class:`.PairwisePrior`: a pair potential (log-cosh, relative
  difference), a neighbourhood with distance weights
  (:class:`.NeighbourDifference`) and spatially variant :math:`\\kappa`
  weights,
- how to write De Pierro's MAP-EM update with the separable majorizer of the
  prior (:meth:`.PairwisePrior.separable_majorizer_curvature`),
- how to write PGD with :func:`.diagonal_em_preconditioner`, and why it is
  closely related to MAP-EM,
- how to choose the prior weights :math:`\\beta` for approximately matched
  background noise, and what :math:`\\beta` does.

The theory is in :doc:`/theory/mm`, :doc:`/theory/curvature` and
:doc:`/theory/preconditioners`.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem.py`
(MLEM and the forward model).
"""

# %%
# 0. Setup
# --------
#
# Every example selects its array backend (NumPy, CuPy or PyTorch) and device
# (CPU or GPU) with ``suggest_array_backend_and_device``: PyTorch on a CUDA
# GPU if available, otherwise the best available backend on the CPU.  The
# same code runs unchanged on all of them.

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.optimize import minimize

import parallelproj.operators
import parallelproj.pet_lors
import parallelproj.pet_scanners
import parallelproj.projectors
from parallelproj import Array, to_numpy_array
from parallelproj._examples_utils import (
    EXAMPLE_COLORS,
    elliptic_cylinder_phantom,
    iterations_for_device,
    suggest_array_backend_and_device,
)
from parallelproj.functions import (
    C2AffineObjective,
    LogCoshPotential,
    NegPoissonLogL,
    PairwisePrior,
    RelativeDifferencePotential,
    diagonal_em_preconditioner,
)
from parallelproj.operators import NeighbourDifference

# to choose explicitly, e.g. suggest_array_backend_and_device("numpy", "cpu")
xp, dev = suggest_array_backend_and_device()

num_iter = iterations_for_device(dev, cpu=15, gpu=200, what="iterations")

# %%
# 1. Scanner, forward model and data
# ----------------------------------
#
# The small scanner (16 sides, 5 rings) and the 55 x 55 x 8 image (2 mm
# voxels) of the other examples, non-TOF (every iteration uses all data;
# TOF is used with subsets in
# :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`).  The
# forward model :math:`A` combines a resolution model (2 mm FWHM), the
# projector and attenuation; the contamination :math:`s` is constant (half
# the mean of the trues).  The ground truth is an elliptic cylinder
# (activity 1) with hot and cold spherical inserts.

scanner = parallelproj.pet_scanners.RegularPolygonPETScannerGeometry(
    xp,
    dev,
    radius=65.0,
    num_sides=16,
    num_lor_endpoints_per_side=12,
    lor_spacing=2.3,
    ring_positions=xp.linspace(-10, 10, 5, device=dev),
    symmetry_axis=2,
)
img_shape = (55, 55, 8)
voxel_size = (2.0, 2.0, 2.0)
lor_desc = parallelproj.pet_lors.RegularPolygonPETLORDescriptor(
    scanner,
    parallelproj.pet_lors.Michelogram(scanner.num_rings, max_ring_difference=2, span=1),
    radial_trim=10,
    sinogram_order=parallelproj.pet_lors.SinogramSpatialAxisOrder.RVP,
)
proj = parallelproj.projectors.RegularPolygonPETProjector(
    lor_desc, img_shape=img_shape, voxel_size=voxel_size
)

x_true = elliptic_cylinder_phantom(
    xp, dev, image_shape=img_shape, voxel_size=voxel_size
)
att_sino = xp.exp(-proj(0.01 * xp.astype(x_true > 0, xp.float32)))
res_model = parallelproj.operators.GaussianFilterOperator(
    img_shape, sigma=[2.0 / (2.3548 * vs) for vs in voxel_size]
)
A = parallelproj.operators.CompositeLinearOperator(
    (
        parallelproj.operators.ElementwiseMultiplicationOperator(att_sino),
        proj,
        res_model,
    )
)

trues = A(x_true)
s = xp.full(trues.shape, 0.5 * float(xp.mean(trues)), dtype=xp.float32, device=dev)
np.random.seed(1)
y = xp.asarray(
    np.random.poisson(to_numpy_array(trues + s)), dtype=xp.float32, device=dev
)
print(f"{float(xp.sum(y)):.3g} counts")

S = A.adjoint(xp.ones(A.out_shape, dtype=xp.float32, device=dev))  # sensitivity image
fov = S > 0
# the data fidelity D(x): the negative Poisson log-likelihood composed with
# the affine forward model ybar(x) = A x + s.  ``call_and_gradient`` returns
# D(x) and grad D(x) = A^T (1 - y / ybar) with a single forward projection.
# exact=True is fine because s > 0 in every bin, so ybar > 0.  If ybar can be
# 0 in a bin with counts (no or zero contamination), use the default mode
# NegPoissonLogL(y) instead.
data_fidelity = C2AffineObjective(NegPoissonLogL(y, exact=True), A, s)

# %%
# 2. Starting image and :math:`\kappa` weights
# --------------------------------------------
#
# All reconstructions start from 5 MLEM iterations.  The spatially variant
# pair weights :math:`\kappa_j \kappa_k` :footcite:p:`Tsai2020`, with
# :math:`\kappa_j = \sqrt{[A^T (y / \bar y^2 \odot A 1)]_j}`, balance prior
# and data locally; :math:`\bar y` is computed from the **heavily smoothed**
# starting image, so that its noise does not enter the weights.


def mlem(x: Array, num: int) -> Array:
    for _ in range(num):
        # MLEM as an EM-preconditioned step along the built-in gradient
        grad = data_fidelity.gradient(x)
        x = xp.where(fov, xp.clip(x - x / xp.where(fov, S, 1.0) * grad, 0, None), 0.0)
    return x


x0 = mlem(xp.astype(fov, xp.float32), 5)

x_smooth = xp.asarray(
    gaussian_filter(to_numpy_array(x0), 3.0), dtype=xp.float32, device=dev
)
kappa = xp.sqrt(A.adjoint(y / (A(x_smooth) + s) ** 2 * A(xp.ones_like(x_smooth))))
kappa = kappa / float(xp.sqrt(xp.mean(kappa[x_true > 0] ** 2)))

# %%
# 3. Pairwise priors
# ------------------
#
# A :class:`.PairwisePrior` sums a **pair potential** :math:`\psi` over all
# pairs of neighbouring voxels,
#
# .. math::
#
#     R(x) = \sum_{(j, k)} w_{jk}\, \psi(x_k, x_j).
#
# The neighbourhood is the full 3 x 3 x 3 neighbourhood (26 neighbours, every
# pair counted once), with the neighbours weighted by their inverse distance
# (:class:`.NeighbourDifference`); the pair weights are the distance weights
# times :math:`\kappa_j \kappa_k`.  Two edge-preserving potentials
# (:doc:`/theory/problem`; the quadratic potential
# :class:`.QuadraticPotential` works the same way, but smooths edges):
#
# - **log-cosh** :math:`\delta \log\cosh((x_k - x_j)/\delta)`: quadratic for
#   differences below :math:`\delta` (here 0.2, in units of the activity),
#   linear above (edge preserving),
# - **relative difference (RDP)** :footcite:p:`Nuyts2002`
#   :math:`(x_k - x_j)^2 / (x_k + x_j + \gamma |x_k - x_j| + \varepsilon)`:
#   penalises *relative* differences, :math:`\gamma = 4` (edge preserving),
#   :math:`\varepsilon = 10^{-3}` of the background activity.
#
# The prior weights :math:`\beta` were chosen so that the two converged
# reconstructions have approximately the same background noise (section 8).

neighbours = NeighbourDifference(
    img_shape, "full", voxel_size=voxel_size, distance_weighting="inverse"
)


def make_prior(potential, beta: float) -> PairwisePrior:
    return PairwisePrior(potential, neighbourhood=neighbours, kappa=kappa, beta=beta)


priors = {
    "log-cosh": make_prior(LogCoshPotential(delta=0.2), beta=0.5),
    "RDP": make_prior(RelativeDifferencePotential(gamma=4.0, eps=1e-3), beta=3.0),
}

# %%
# 4. MAP-EM
# ---------
#
# De Pierro's update (:doc:`/theory/mm`) combines the EM surrogate of the
# data term, with the **EM statistic** :math:`e = x \odot A^T (y / \bar y)
# = x \odot (S - \nabla D(x))`,
# and a separable quadratic majorizer of the prior with the curvature
# :math:`c(x)` (``prior.separable_majorizer_curvature(x)``, including
# :math:`\beta`).  The new value of every voxel is the positive root of
#
# .. math::
#
#     c_j z_j^2 + b_j z_j - e_j = 0, \qquad b = S + \beta \nabla R(x) - c \odot x,
#
# computed in the numerically stable form for each sign of :math:`b_j`.  For
# :math:`\beta = 0` it is the MLEM update :math:`z = e / S`.  The objective is
# recorded together with the gradient (``data_fidelity.call_and_gradient``,
# no extra projection).


def map_em(prior: PairwisePrior, x: Array, num: int):
    objective = []
    for _ in range(num):
        D, grad_data = data_fidelity.call_and_gradient(x)
        objective.append(D + prior(x))
        e = x * xp.clip(S - grad_data, 0, None)
        c = prior.separable_majorizer_curvature(x)
        b = S + prior.gradient(x) - c * x
        sq = xp.sqrt(b * b + 4 * c * e)
        z = xp.where(b > 0, 2 * e / (b + sq), (sq - b) / (2 * xp.where(c > 0, c, 1.0)))
        x = xp.where(fov, z, 0.0)
    objective.append(data_fidelity(x) + prior(x))
    return x, np.asarray(objective)


# %%
# 5. Preconditioned gradient descent
# ----------------------------------
#
# PGD takes the projected step
#
# .. math::
#
#     x^+ = \bigl[x - p \odot \nabla \Phi(x)\bigr]_+, \qquad
#     \nabla \Phi(x) = \nabla D(x) + \beta \nabla R(x), \qquad
#     p = \frac{\underline{x}}{S + c(\underline{x})\, \underline{x}},
#
# with the gradient of the data term
# :math:`\nabla D(x) = A^T (1 - y / \bar y(x)) = S - A^T (y / \bar y(x))`
# (``data_fidelity.gradient``), step size 1 and the
# preconditioner of :func:`.diagonal_em_preconditioner`
# (separable majorizer :math:`c` of the prior, floor
# :math:`\underline{x} = \max(x, 10^{-3} \langle x \rangle)` with the mean
# :math:`\langle x \rangle` over the field of view, 0 outside the field of view).
# Here :math:`p` is recomputed in every iteration; it costs no projection.
#
# **Relation to MAP-EM** (:doc:`/theory/preconditioners`): one Newton step on
# De Pierro's surrogate, starting at :math:`x`, is
# :math:`x - x \odot \nabla\Phi(x) / (A^T(y/\bar y) + c\, x)`.  PGD is this
# step with :math:`A^T(y/\bar y)` replaced by :math:`S` (equal at an MLEM fixed
# point), which makes it exactly MLEM for :math:`\beta = 0`.  MAP-EM instead
# minimises the surrogate exactly.  Close to the solution the two updates are
# almost the same; far from it MAP-EM is guaranteed to decrease
# :math:`\Phi`, PGD is not (the projection and the step size 1 come without
# guarantee), but in practice it behaves well with the majorizer and the floor.


def pgd(prior: PairwisePrior, x: Array, num: int):
    objective = []
    for _ in range(num):
        D, grad_data = data_fidelity.call_and_gradient(x)
        objective.append(D + prior(x))
        grad = grad_data + prior.gradient(x)
        p = diagonal_em_preconditioner(x, S, prior, mask=fov)
        x = xp.clip(x - p * grad, 0, None)
    objective.append(data_fidelity(x) + prior(x))
    return x, np.asarray(objective)


results = {}
for name, prior in priors.items():
    results[name] = {
        "MAP-EM": map_em(prior, x0, num_iter),
        "PGD": pgd(prior, x0, num_iter),
    }
    print(f"{name:9s}: MAP-EM and PGD done")
x_mlem = mlem(x0, num_iter)

# %%
# 6. Reference optimum
# --------------------
#
# To measure convergence we need the optimum :math:`\Phi^*`, from an
# **independent** solver that converges much further than the runs we
# compare: L-BFGS-B (SciPy, float64, bounds :math:`x \geq 0`).  Plain
# L-BFGS-B suffers from the same bad scaling as unpreconditioned gradient
# descent, so we apply it to scaled variables :math:`x = d \odot u` with
# :math:`d = \sqrt{p}` and the same preconditioner :math:`p` as PGD (data
# term *and* prior curvature): in :math:`u` the objective has a curvature of
# about 1 in every voxel.  L-BFGS-B keeps the scaling fixed, so it is
# restarted every 50 evaluations with :math:`d` recomputed at the best image
# so far (the curvature of an edge-preserving prior changes as the edges
# sharpen).  The reference has to be much more accurate than the smallest
# gap we plot, which shrinks with the number of iterations, so it gets
# ``min(100, 2 * num_iter)`` evaluations (each one forward and one back
# projection): 30 on the CPU (a relative accuracy of about
# :math:`10^{-4}` for the RDP, :math:`10^{-7}` for log-cosh), 100 on a GPU
# (about :math:`10^{-7}`).


def lbfgs_reference(prior: PairwisePrior, x: Array, num_eval: int, restart: int = 50):
    best = [np.inf, x]
    history = [
        data_fidelity(x) + prior(x)
    ]  # best objective after every evaluation
    for start in range(0, num_eval, restart):
        n = min(restart, num_eval - start)
        d = to_numpy_array(
            xp.sqrt(diagonal_em_preconditioner(best[1], S, prior, mask=fov))
        ).astype(np.float64)
        free = d > 0

        def fun(u):
            z = xp.asarray((d * u.reshape(d.shape)).astype(np.float32), device=dev)
            D, grad_data = data_fidelity.call_and_gradient(z)
            f = D + prior(z)
            if f < best[0]:
                best[:] = [f, z]
            history.append(min(best[0], history[-1]))
            grad = grad_data + prior.gradient(z)
            return f, (d * to_numpy_array(grad)).ravel()

        u0 = np.where(
            free, to_numpy_array(best[1]) / np.where(free, d, 1.0), 0.0
        ).ravel()
        bounds = [(0.0, None) if f else (0.0, 0.0) for f in free.ravel()]
        opts = dict(maxiter=n, maxfun=n, maxcor=20, ftol=0.0, gtol=0.0)
        minimize(fun, u0, jac=True, method="L-BFGS-B", bounds=bounds, options=opts)
    return best[1], np.asarray(history)


f_star, ref_history, x_ref = {}, {}, {}
for name, prior in priors.items():
    x_ref[name], ref_history[name] = lbfgs_reference(
        prior, x0, num_eval=min(100, 2 * num_iter)
    )
    f_star[name] = min(
        ref_history[name][-1], *(r[1].min() for r in results[name].values())
    )

# %%
# 7. Convergence
# --------------
#
# Left: the relative objective gap :math:`(\Phi(x^k) - \Phi^*) /
# (\Phi(x^0) - \Phi^*)`.  Middle: the change in every iteration; MAP-EM
# decreases the objective in every iteration (the curvature majorizes the
# prior), PGD in practice as well.  The curves of the two algorithms nearly
# coincide, as expected from their relation (section 5), and so do the images
# (printed below).  Both converge slowly with one forward and one back
# projection per iteration; subsets speed this up
# (:ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`).
#
# Right: the preconditioned L-BFGS-B reference per evaluation (dotted; same
# cost per step as one iteration: one forward and one back projection), with
# MAP-EM for comparison (the reference curves end in a drop to 0 because
# their last value *is* :math:`\Phi^*`).  L-BFGS-B converges much faster per
# projection: a quasi-Newton method with the same diagonal scaling learns the
# coupling between neighbouring voxels from its gradient history.  Why do the
# later examples not use it?  It needs the *full* gradient in every step,
# exact function values for its line search, and float64 on the host; it does
# not combine with subsets, which give the largest speed-up for
# realistic data sizes.  MAP-EM and PGD are the building blocks of the subset
# methods (SAGA-EM, SVRG).

styles = {"MAP-EM": "-", "PGD": "--"}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), layout="constrained")
for (name, runs), col in zip(results.items(), EXAMPLE_COLORS):
    for alg, (_, obj) in runs.items():
        increases = int(np.sum(np.diff(obj) > 1e-12 * np.abs(obj[1:])))
        print(
            f"{name:9s} {alg:6s}: objective increased in {increases} of {num_iter} iterations"
        )
        gap = (obj - f_star[name]) / (obj[0] - f_star[name])
        ax[0].semilogy(
            np.maximum(gap, 1e-12), styles[alg], color=col, label=f"{name}, {alg}"
        )
        ax[1].semilogy(
            np.maximum(-np.diff(obj) / abs(obj[0]), 1e-16),
            styles[alg],
            color=col,
            label=f"{name}, {alg}",
        )
for name, col in zip(priors, EXAMPLE_COLORS):
    h = ref_history[name]
    ax[2].semilogy(
        np.maximum((h - f_star[name]) / (h[0] - f_star[name]), 1e-12),
        ":",
        color=col,
        lw=1.5,
        label=f"{name}, prec. L-BFGS-B",
    )
    obj = results[name]["MAP-EM"][1]
    ax[2].semilogy(
        (obj - f_star[name]) / (obj[0] - f_star[name]),
        "-",
        color=col,
        label=f"{name}, MAP-EM",
    )
ax[2].set_xlabel("iteration / evaluation (one forward + back projection)")
ax[2].set_ylabel(r"$(\Phi - \Phi^*) / (\Phi_0 - \Phi^*)$")
ax[2].set_ylim(1e-10, 2)
ax[2].legend(fontsize=8)
ax[0].set_xlabel("iteration k")
ax[0].set_ylabel(r"$(\Phi(x^k) - \Phi^*) / (\Phi(x^0) - \Phi^*)$")
ax[1].set_xlabel("iteration k")
ax[1].set_ylabel(r"$(\Phi(x^k) - \Phi(x^{k+1})) / |\Phi(x^0)|$")
for a in ax:
    a.grid(True, which="both", alpha=0.3)
ax[0].legend()
fig.show()

for name, runs in results.items():
    x_em, x_pgd = (to_numpy_array(runs[a][0]) for a in ("MAP-EM", "PGD"))
    diff = np.abs(x_em - x_pgd).max() / np.abs(x_em).max()
    print(
        f"{name:9s}: max |MAP-EM - PGD| / max MAP-EM after {num_iter} iterations: {diff:.1e}"
    )

# %%
# The final iterates (central slice) of MAP-EM and PGD, the reference, and
# the differences to the reference.  MAP-EM and PGD are almost identical;
# their difference to the optimum shows how far the iterations still are
# from convergence -- mostly at edges and in small structures, which
# converge last.

sl = img_shape[2] // 2
vmax = 1.1 * float(xp.max(x_true))
fig, ax = plt.subplots(2, 5, figsize=(17, 6.6), layout="constrained")
for row, name in enumerate(priors):
    ref = to_numpy_array(x_ref[name])[..., sl]
    em, pg = (to_numpy_array(results[name][a][0])[..., sl] for a in ("MAP-EM", "PGD"))
    panels = [
        (em, f"{name}: MAP-EM, {num_iter} it."),
        (pg, f"{name}: PGD, {num_iter} it."),
        (ref, f"{name}: reference (L-BFGS-B)"),
    ]
    for a, (img, title) in zip(ax[row, :3], panels):
        im0 = a.imshow(img.T, cmap="Greys", vmin=0, vmax=vmax, origin="lower")
        a.set_title(title, fontsize=9)
    for a, (img, title) in zip(
        ax[row, 3:], [(em - ref, "MAP-EM - reference"), (pg - ref, "PGD - reference")]
    ):
        im1 = a.imshow(img.T, cmap="RdBu_r", vmin=-0.5, vmax=0.5, origin="lower")
        a.set_title(title, fontsize=9)
for a in ax.ravel():
    a.set_axis_off()
fig.colorbar(im0, ax=ax[:, 2], fraction=0.05, shrink=0.8)
fig.colorbar(im1, ax=ax[:, 4], fraction=0.05, shrink=0.8)
fig.show()

# %%
# 8. Reconstructions with matched background noise
# ------------------------------------------------
#
# Central slice of the reconstructions, and a profile through the hottest
# insert (MAP-EM; the PGD images are visually the same).  The table lists the
# background noise (coefficient of variation in a region of activity 1, at
# least 3 voxels away from any insert) and the mean value in every insert.
# With the chosen :math:`\beta` the background noise of the two converged
# reconstructions (200 iterations on a GPU) is approximately matched; with
# the few CPU iterations of the documentation build the images are not
# converged yet.

xt = to_numpy_array(x_true)
bg = binary_erosion(xt == 1.0, iterations=3)
hot = xt == xt.max()
sl = img_shape[2] // 2
images = {"truth": xt, f"MLEM ({num_iter + 5} it.)": to_numpy_array(x_mlem)}
images.update({name: to_numpy_array(r["MAP-EM"][0]) for name, r in results.items()})

insert_values = [float(v) for v in np.unique(xt) if v not in (0.0, 1.0)]
print(f"{'':16s} {'bg. CoV':>8s}" + "".join(f"{'insert ' + format(v, 'g'):>12s}" for v in insert_values))
for name, img in images.items():
    if name != "truth":
        means = "".join(f"{img[xt == v].mean():12.2f}" for v in insert_values)
        print(f"{name:16s} {img[bg].std() / img[bg].mean():8.3f}{means}")

i_hot = np.argwhere(hot[..., sl])[0]
fig, ax = plt.subplots(1, 5, figsize=(15, 3.4), layout="constrained")
for a, (name, img) in zip(ax[:4], images.items()):
    im = a.imshow(
        img[..., sl].T, cmap="Greys", vmin=0, vmax=1.1 * xt.max(), origin="lower"
    )
    a.set_title(name)
    a.set_axis_off()
fig.colorbar(im, ax=ax[:4], fraction=0.02)
for (name, img), col in zip(images.items(), ["k", "0.6"] + list(EXAMPLE_COLORS)):
    ax[4].plot(
        img[:, i_hot[1], sl], color=col, lw=1.5 if name != "truth" else 1.0, label=name
    )
ax[4].set_title("profile through the hot insert")
ax[4].legend(fontsize=7)
fig.show()

# %%
# 9. The prior weight
# -------------------
#
# The RDP for increasing :math:`\beta`: less noise, but also less contrast in
# small structures.  :math:`\beta` has to be chosen for the task; for a
# comparable effect at a different number of counts for the same activity
# (e.g. a longer acquisition), scale it with the counts.

betas = (1.0, 3.0, 10.0, 30.0)
fig, ax = plt.subplots(1, len(betas), figsize=(13, 3.4), layout="constrained")
for a, beta in zip(ax, betas):
    if beta == 3.0:
        img = images["RDP"]
    else:  # MAP-EM
        img = to_numpy_array(
            map_em(
                make_prior(RelativeDifferencePotential(gamma=4.0, eps=1e-3), beta),
                x0,
                num_iter,
            )[0]
        )
    a.imshow(img[..., sl].T, cmap="Greys", vmin=0, vmax=1.1 * xt.max(), origin="lower")
    a.set_title(f"RDP, β = {beta:g}: hot insert {img[hot].mean():.2f}", fontsize=9)
    a.set_axis_off()
fig.show()

# %%
# Summary
# -------
#
# - :class:`.PairwisePrior` builds all smooth priors from a pair potential, a
#   neighbourhood (:class:`.NeighbourDifference`, with distance weights) and
#   :math:`\kappa` weights.
# - De Pierro's MAP-EM is MLEM plus the separable majorizer of the prior: a
#   closed-form, positive update per voxel, no step size, monotone.
# - PGD with the preconditioner :math:`\underline{x} / (S + c(\underline{x})\,
#   \underline{x})` and step size 1 is (almost) one Newton step on the same
#   surrogate.  It converges at about the same rate, needs only gradients, and
#   it is what SVRG uses with subsets.
# - Both use all data in every iteration and converge slowly; subset
#   methods that converge are shown in
#   :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`.
#
# .. seealso::
#
#    **Next:** :ref:`sphx_glr_auto_examples_03_algorithms_03_run_majorizer_curvature.py`
#    -- why the curvature in the update must be a majorizer (and what goes
#    wrong with twice the Hessian diagonal).
#
# References
# ----------
#
# .. footbibliography::

# sphinx_gallery_thumbnail_number = 3
