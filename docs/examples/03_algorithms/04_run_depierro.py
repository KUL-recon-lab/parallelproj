"""
MAP-EM with a smooth prior
==========================

:bdg-primary:`reconstruction` :bdg-secondary:`intermediate` :bdg-light:`CPU or GPU`

MLEM images become noisier with every iteration.  A prior :math:`R` turns
the reconstruction into a well-posed MAP problem,

.. math::

    \\hat x = \\operatorname*{argmin}_{x \\geq 0}\\; D(x) + \\beta R(x),

with the negative Poisson log-likelihood :math:`D`.  De Pierro's **MAP-EM**
algorithm :footcite:p:`DePierro1995` keeps the simplicity of MLEM: every
iteration minimises a separable surrogate of the objective in closed form,
needs no step size and never increases the objective.

**You will learn**

- how to build smooth priors of neighbouring voxels with
  :class:`.PairwisePrior`: a pair potential (quadratic, log-cosh, relative
  difference), a neighbourhood with distance weights
  (:class:`.NeighbourDifference`) and spatially variant :math:`\\kappa`
  weights,
- how to write De Pierro's MAP-EM update with the separable majorizer of the
  prior (:meth:`.PairwisePrior.separable_majorizer_curvature`),
- how the three priors compare at the same noise level, and what the prior
  weight :math:`\\beta` does.

The theory behind the update is in :doc:`/theory/mm` and
:doc:`/theory/curvature`.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem_svrg.py`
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
    LogCoshPotential,
    NegPoissonLogL,
    PairwisePrior,
    QuadraticPotential,
    RelativeDifferencePotential,
)
from parallelproj.operators import NeighbourDifference

# to choose explicitly, e.g. suggest_array_backend_and_device("numpy", "cpu")
xp, dev = suggest_array_backend_and_device()

num_iter = iterations_for_device(dev, cpu=40, gpu=200, what="MAP-EM iterations")

# %%
# 1. Scanner, forward model and data
# ----------------------------------
#
# The small scanner (16 sides, 5 rings) and the 55 x 55 x 8 image (2 mm
# voxels) of the other examples, non-TOF (every MAP-EM iteration uses all
# data; TOF is used with subsets in
# :ref:`sphx_glr_auto_examples_03_algorithms_10_run_rdp_svrg_saga.py`).  The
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

x_true = elliptic_cylinder_phantom(xp, dev, image_shape=img_shape, voxel_size=voxel_size)
att_sino = xp.exp(-proj(0.01 * xp.astype(x_true > 0, xp.float32)))
res_model = parallelproj.operators.GaussianFilterOperator(
    img_shape, sigma=[2.0 / (2.3548 * vs) for vs in voxel_size]
)
A = parallelproj.operators.CompositeLinearOperator(
    (parallelproj.operators.ElementwiseMultiplicationOperator(att_sino), proj, res_model)
)

trues = A(x_true)
s = xp.full(trues.shape, 0.5 * float(xp.mean(trues)), dtype=xp.float32, device=dev)
np.random.seed(1)
y = xp.asarray(np.random.poisson(to_numpy_array(trues + s)), dtype=xp.float32, device=dev)
print(f"{float(xp.sum(y)):.3g} counts")

S = A.adjoint(xp.ones(A.out_shape, dtype=xp.float32, device=dev))  # sensitivity image
fov = S > 0
data_fidelity = NegPoissonLogL(y)  # evaluated on ybar = A x + s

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
        x = xp.where(fov, x * A.adjoint(y / (A(x) + s)) / xp.where(fov, S, 1.0), 0.0)
    return x


x0 = mlem(xp.astype(fov, xp.float32), 5)

x_smooth = xp.asarray(gaussian_filter(to_numpy_array(x0), 3.0), dtype=xp.float32, device=dev)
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
# times :math:`\kappa_j \kappa_k`.  The potentials
# (:doc:`/theory/problem`):
#
# - **quadratic** :math:`\tfrac12 (x_k - x_j)^2`: smooths everything,
#   including edges,
# - **log-cosh** :math:`\delta \log\cosh((x_k - x_j)/\delta)`: quadratic for
#   differences below :math:`\delta` (here 0.2, in units of the activity),
#   linear above (edge preserving),
# - **relative difference (RDP)** :footcite:p:`Nuyts2002`
#   :math:`(x_k - x_j)^2 / (x_k + x_j + \gamma |x_k - x_j| + \varepsilon)`:
#   penalises *relative* differences, :math:`\gamma = 4` (edge preserving),
#   :math:`\varepsilon = 10^{-3}` of the background activity.
#
# The prior weights :math:`\beta` were chosen so that the three
# reconstructions have about the same noise in the background (section 6).

neighbours = NeighbourDifference(img_shape, "full", voxel_size=voxel_size, distance_weighting="inverse")


def make_prior(potential, beta: float) -> PairwisePrior:
    return PairwisePrior(potential, neighbourhood=neighbours, kappa=kappa, beta=beta)


priors = {
    "quadratic": make_prior(QuadraticPotential(), beta=3.0),
    "log-cosh": make_prior(LogCoshPotential(delta=0.2), beta=1.0),
    "RDP": make_prior(RelativeDifferencePotential(gamma=4.0, eps=1e-3), beta=3.0),
}

# %%
# 4. MAP-EM
# ---------
#
# De Pierro's update (:doc:`/theory/mm`) combines the EM surrogate of the
# data term, with the **EM statistic** :math:`e = x \odot A^T (y / \bar y)`,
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
# recorded with the expected data :math:`\bar y` of every iteration (no extra
# projection).


def map_em(prior: PairwisePrior, x: Array, num: int):
    objective = []
    for _ in range(num):
        ybar = A(x) + s
        objective.append(data_fidelity(ybar) + prior(x))
        e = x * A.adjoint(y / ybar)
        c = prior.separable_majorizer_curvature(x)
        b = S + prior.gradient(x) - c * x
        sq = xp.sqrt(b * b + 4 * c * e)
        z = xp.where(b > 0, 2 * e / (b + sq), (sq - b) / (2 * xp.where(c > 0, c, 1.0)))
        x = xp.where(fov, z, 0.0)
    objective.append(data_fidelity(A(x) + s) + prior(x))
    return x, np.asarray(objective)


results = {}
for name, prior in priors.items():
    results[name] = map_em(prior, x0, num_iter)
    print(f"{name:9s}: MAP-EM done")
x_mlem = mlem(x0, num_iter)

# %%
# 5. Monotone convergence
# -----------------------
#
# The objective decreases in every iteration (the curvature majorizes the
# prior).  The plot shows the decrease per iteration,
# :math:`\Phi(x^k) - \Phi(x^{k+1}) > 0`, relative to :math:`|\Phi(x^0)|`:
# monotone, but slower and slower -- MAP-EM needs many iterations.

fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
for (name, (_, obj)), col in zip(results.items(), EXAMPLE_COLORS):
    increases = int(np.sum(np.diff(obj) > 1e-12 * np.abs(obj[1:])))
    print(f"{name:9s}: objective increased in {increases} of {num_iter} iterations")
    ax.semilogy(np.maximum(-np.diff(obj) / abs(obj[0]), 1e-16), color=col, label=name)
ax.set_xlabel("MAP-EM iteration k")
ax.set_ylabel(r"$(\Phi(x^k) - \Phi(x^{k+1})) / |\Phi(x^0)|$")
ax.legend()
fig.show()

# %%
# 6. The three priors at the same noise level
# -------------------------------------------
#
# Central slice of the reconstructions, and a profile through the hottest
# insert.  The background noise (coefficient of variation in a region of
# activity 1, at least 3 voxels away from any insert) is about the same; the
# **edge-preserving priors keep more contrast**, the RDP the most.

xt = to_numpy_array(x_true)
bg = binary_erosion(xt == 1.0, iterations=3)
hot = xt == xt.max()
sl = img_shape[2] // 2
images = {"truth": xt, f"MLEM ({num_iter + 5} it.)": to_numpy_array(x_mlem)}
images.update({name: to_numpy_array(x) for name, (x, _) in results.items()})

print(f"{'':16s} {'background CoV':>15s} {'hot insert mean':>16s} (truth {xt.max():.1f})")
for name, img in images.items():
    if name != "truth":
        print(f"{name:16s} {img[bg].std() / img[bg].mean():15.3f} {img[hot].mean():16.2f}")

i_hot = np.argwhere(hot[..., sl])[0]
fig, ax = plt.subplots(1, 6, figsize=(17, 3.4), layout="constrained")
for a, (name, img) in zip(ax[:5], images.items()):
    im = a.imshow(img[..., sl].T, cmap="Greys", vmin=0, vmax=1.1 * xt.max(), origin="lower")
    a.set_title(name)
    a.set_axis_off()
fig.colorbar(im, ax=ax[:5], fraction=0.02)
for (name, img), col in zip(images.items(), ["k"] + list(EXAMPLE_COLORS)):
    ax[5].plot(img[:, i_hot[1], sl], color=col, lw=1.5 if name != "truth" else 1.0, label=name)
ax[5].set_title("profile through the hot insert")
ax[5].legend(fontsize=7)
fig.show()

# %%
# 7. The prior weight
# -------------------
#
# The RDP for increasing :math:`\beta`: less noise, but also less contrast in
# small structures.  :math:`\beta` has to be chosen for the task; for a
# comparable effect across count levels, scale it with the counts.

betas = (1.0, 3.0, 10.0, 30.0)
fig, ax = plt.subplots(1, len(betas), figsize=(13, 3.4), layout="constrained")
for a, beta in zip(ax, betas):
    if beta == 3.0:
        img = images["RDP"]
    else:
        img = to_numpy_array(map_em(make_prior(RelativeDifferencePotential(gamma=4.0, eps=1e-3), beta), x0, num_iter)[0])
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
# - At the same noise level, the edge-preserving priors (log-cosh, RDP) keep
#   more contrast than the quadratic prior.
# - MAP-EM uses all data in every iteration and converges slowly; subset
#   methods that converge are shown in
#   :ref:`sphx_glr_auto_examples_03_algorithms_10_run_rdp_svrg_saga.py`.
#
# .. seealso::
#
#    **Next:** :ref:`sphx_glr_auto_examples_03_algorithms_09_run_rdp_majorizer.py`
#    -- why the curvature in the update must be a majorizer (and what goes
#    wrong with twice the Hessian diagonal).
#
# References
# ----------
#
# .. footbibliography::

# sphinx_gallery_thumbnail_number = 2
