"""
Subset methods that converge: SVRG and SAGA-EM
==============================================

:bdg-primary:`reconstruction` :bdg-secondary:`advanced` :bdg-light:`CPU or GPU`

.. warning::

    **Fewer iterations in the documentation.**  The documentation is built on
    CPU-only machines with a limited build time (Read the Docs), so on a CPU
    this example runs only 5 instead of 30 epochs, and the results shown here
    are **not converged**.  When you run it yourself, use the full number: on a
    GPU this happens automatically; on a CPU set the environment variable
    ``PARALLELPROJ_EXAMPLES_FULL_ITERATIONS=1`` (or increase the number in the
    code).

Ordered subsets make the first iterations of MLEM and MAP-EM almost
:math:`m` times faster (:math:`m` subsets), but with a fixed number of
subsets they do not converge: they end in a limit cycle around the solution.
**Variance-reduced** subset methods keep the speed-up *and* converge.  This
example reconstructs 3D TOF data with the relative difference prior and
compares two of them with OS-MAP-EM:

- **SVRG** :footcite:p:`Johnson2013`: preconditioned gradient steps with a
  variance-reduced subset gradient,
- **SAGA-EM**: De Pierro's MAP-EM update with a SAGA-type
  :footcite:p:`Defazio2014` variance-reduced estimate of the back projection.

The theory is in :doc:`/theory/subset_algorithms`.

**You will learn**

- how to set up subsets of a TOF sinogram, their objectives and gradients
  :math:`\\nabla D_k(x)`, and the subset back projections
  :math:`r^{(k)}(x) = A_k^T (y_k / \\bar y_k(x))`,
- how to write SVRG with the preconditioner of
  :func:`.diagonal_em_preconditioner` (separable majorizer of the prior, floor)
  and step size 1,
- how to write SAGA-EM,
- how OS-MAP-EM, SVRG and SAGA-EM compare in data passes.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py` (MAP-EM and
preconditioned gradient descent with :class:`.PairwisePrior`) and
:ref:`sphx_glr_auto_examples_03_algorithms_03_run_majorizer_curvature.py` (the
curvature of the prior and the preconditioner floor).
"""

# %%
# 0. Setup
# --------
#
# Every example selects its array backend (NumPy, CuPy or PyTorch) and device
# (CPU or GPU) with ``suggest_array_backend_and_device``: PyTorch on a CUDA
# GPU if available, otherwise the best available backend on the CPU.  The
# same code runs unchanged on all of them.

from copy import copy

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

import parallelproj.operators
import parallelproj.pet_lors
import parallelproj.pet_scanners
import parallelproj.projectors
import parallelproj.tof
from parallelproj import Array, to_numpy_array
from parallelproj._examples_utils import (
    EXAMPLE_COLORS,
    elliptic_cylinder_phantom,
    iterations_for_device,
    suggest_array_backend_and_device,
)
from parallelproj.functions import (
    C2AffineObjective,
    NegPoissonLogL,
    PairwisePrior,
    RelativeDifferencePotential,
    diagonal_em_preconditioner,
)
from parallelproj.operators import NeighbourDifference

# to choose explicitly, e.g. suggest_array_backend_and_device("numpy", "cpu")
xp, dev = suggest_array_backend_and_device()

# %%
# 1. Settings
# -----------
#
# ``num_subsets`` subsets of the sinogram views; an **epoch** is one sweep
# over all subsets.  The relative difference prior (RDP) has the
# edge-preservation parameter ``gamma``, the smoothing ``eps`` (relative to
# the background activity 1) and the weight ``beta``.

num_subsets = 12
num_epochs = iterations_for_device(dev, cpu=5, gpu=30, what="epochs")
num_passes_ref = 3 * num_epochs  # data passes of the longer run for the reference optimum

gamma = 4.0
eps = 1e-3
beta = 3.0

# %%
# 2. Scanner, forward model and data
# ----------------------------------
#
# The small scanner (16 sides, 5 rings), span-1 sinogram and 55 x 55 x 8 image
# (2 mm voxels) of the other examples, now with **TOF** (13 TOF bins of
# 12 mm).  The forward model :math:`A` combines an image-based resolution
# model (2 mm FWHM), the TOF projector and attenuation; the contamination
# :math:`s` is constant (half the mean of the trues).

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

proj.tof_parameters = parallelproj.tof.TOFParameters(
    num_tofbins=13, tofbin_width=12.0, sigma_tof=12.0
)
res_model = parallelproj.operators.GaussianFilterOperator(
    img_shape, sigma=[2.0 / (2.3548 * vs) for vs in voxel_size]
)


def tof_attenuation(att: Array, p) -> parallelproj.operators.LinearOperator:
    """attenuation (no TOF axis) repeated over the TOF bins of projector p"""
    return parallelproj.operators.ElementwiseMultiplicationOperator(
        xp.broadcast_to(xp.expand_dims(att, axis=-1), p.out_shape)
    )


A = parallelproj.operators.CompositeLinearOperator((tof_attenuation(att_sino, proj), proj, res_model))

trues = A(x_true)
s = xp.full(trues.shape, 0.5 * float(xp.mean(trues)), dtype=xp.float32, device=dev)
np.random.seed(1)
y = xp.asarray(np.random.poisson(to_numpy_array(trues + s)), dtype=xp.float32, device=dev)
print(f"{float(xp.sum(y)):.3g} counts")

# %%
# 3. Subsets
# ----------
#
# The views are distributed over the subsets (views :math:`k, k + m,
# \dots`).  Every subset operator :math:`A_k` chains the resolution model, a
# copy of the projector that projects only the views of the subset, and the
# attenuation of these views.  The key quantities of all algorithms below are
# the **subset gradient** of the data term and the **subset back projection
# of the ratio**
#
# .. math::
#
#     \nabla D_k(x) = A_k^T \Bigl(1 - \frac{y_k}{\bar y_k(x)}\Bigr), \qquad
#     r^{(k)}(x) = A_k^T \frac{y_k}{\bar y_k(x)} = S_k - \nabla D_k(x),
#     \qquad S_k = A_k^T 1,
#
# one subset forward and back projection (:math:`1/m` of a data pass).  The
# gradient comes from the subset objectives
# ``C2AffineObjective(NegPoissonLogL(y_k), A_k, s_k)``.

subset_views, subset_slices = lor_desc.get_distributed_views_and_slices(num_subsets, len(proj.out_shape))
_, subset_slices_att = lor_desc.get_distributed_views_and_slices(num_subsets, 3)
proj.clear_cached_lor_endpoints()

A_k, y_k, s_k = [], [], []
for k in range(num_subsets):
    p = copy(proj)
    p.views = subset_views[k]
    A_k.append(
        parallelproj.operators.CompositeLinearOperator(
            (tof_attenuation(att_sino[subset_slices_att[k]], p), p, res_model)
        )
    )
    y_k.append(y[subset_slices[k]])
    s_k.append(s[subset_slices[k]])

S_k = [Ak.adjoint(xp.ones(Ak.out_shape, dtype=xp.float32, device=dev)) for Ak in A_k]
S = sum(S_k)  # sensitivity image A^T 1
fov = S > 0


# subset objectives D_k(x): negative Poisson log-likelihood of A_k x + s_k.
# exact=True is fine because s > 0 in every bin, so the expectation is > 0.
# If it can be 0 in a bin with counts (no or zero contamination), use the
# default mode NegPoissonLogL(y_k[k]) instead.
D_k = [
    C2AffineObjective(NegPoissonLogL(y_k[k], exact=True), A_k[k], s_k[k])
    for k in range(num_subsets)
]


def subset_gradient(k: int, x: Array) -> Array:
    """grad D_k(x) = A_k^T (1 - y_k / ybar_k(x))"""
    return D_k[k].gradient(x)


def ratio_backprojection(k: int, x: Array) -> Array:
    """r^(k)(x) = A_k^T (y_k / ybar_k(x)) = S_k - grad D_k(x)"""
    return xp.clip(S_k[k] - subset_gradient(k, x), 0, None)


# %%
# 4. Warm start and :math:`\kappa`
# --------------------------------
#
# All algorithms start from **one OSEM epoch** from a uniform image -- a quick
# and noisy image, as usual in practice.  :math:`\kappa` (spatially variant
# pair weights :math:`\kappa_j \kappa_k` :footcite:p:`Tsai2020`) is computed
# from the heavily smoothed warm-start image.

x_init = xp.astype(fov, xp.float32)
for k in range(num_subsets):
    x_init = xp.where(fov, x_init * ratio_backprojection(k, x_init) / xp.where(fov, S_k[k], 1.0), 0.0)

x_smooth = xp.asarray(gaussian_filter(to_numpy_array(x_init), 3.0), dtype=xp.float32, device=dev)
kappa = xp.sqrt(A.adjoint(y / (A(x_smooth) + s) ** 2 * A(xp.ones_like(x_smooth))))
kappa = kappa / float(xp.sqrt(xp.mean(kappa[x_true > 0] ** 2)))

# %%
# 5. Prior and objective
# ----------------------
#
# The RDP as a :class:`.PairwisePrior` with the full 3 x 3 x 3 neighbourhood
# (inverse-distance weights) and :math:`\kappa`, as in
# :ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py`.  The prior
# costs no projections, so all algorithms below use its **exact** gradient
# and majorizer curvature in every update; only the data term is split into
# subsets.  The objective :math:`\Phi = D + \beta R` (with :math:`D` summed in
# float64) is evaluated once per epoch, for monitoring only.

neighbours = NeighbourDifference(img_shape, "full", voxel_size=voxel_size, distance_weighting="inverse")
prior = PairwisePrior(RelativeDifferencePotential(gamma=gamma, eps=eps), neighbourhood=neighbours, kappa=kappa, beta=beta)
data_fidelity = NegPoissonLogL(y, exact=True)  # s > 0, see section 3


def objective(x: Array) -> float:
    return data_fidelity(A(x) + s) + prior(x)


def map_em_update(e: Array, x: Array, sens: Array) -> Array:
    """De Pierro: positive root of c z^2 + (sens + grad R - c x) z - e = 0"""
    c = prior.separable_majorizer_curvature(x)
    b = sens + prior.gradient(x) - c * x
    sq = xp.sqrt(b * b + 4 * c * e)
    z = xp.where(b > 0, 2 * e / (b + sq), (sq - b) / (2 * xp.where(c > 0, c, 1.0)))
    return xp.where(fov, z, 0.0)


rng = np.random.default_rng(0)

# %%
# 6. OS-MAP-EM
# ------------
#
# One MAP-EM update per subset, with the subset statistic
# :math:`e = m\, x \odot r^{(k)}(x)` and sensitivity :math:`m S_k`.  Fast in
# the first epochs, but no convergence.  1 data pass per epoch.


def os_map_em(x: Array):
    passes, obj = [0], [objective(x)]
    for _ in range(num_epochs):
        for k in rng.permutation(num_subsets):
            x = map_em_update(num_subsets * x * ratio_backprojection(k, x), x, num_subsets * S_k[k])
        passes.append(passes[-1] + 1)
        obj.append(objective(x))
    return x, passes, obj


# %%
# 7. SVRG
# -------
#
# Every second epoch starts at an **anchor** :math:`\tilde x`: all subset
# gradients :math:`\nabla D_k(\tilde x)` are computed and stored (one
# data pass), a full preconditioned gradient step is taken, and the
# preconditioner
#
# .. math::
#
#     p = \frac{\underline{x}}{S + c(\underline{x})\, \underline{x}}, \qquad
#     \underline{x} = \max(\tilde x, 10^{-3} \langle \tilde x \rangle)
#
# is updated (:func:`.diagonal_em_preconditioner`, majorizer curvature
# :math:`c` of the prior; :math:`\underline{x}` is the anchor with a floor at
# :math:`10^{-3}` of its mean :math:`\langle \tilde x \rangle` over the field
# of view).  The subset steps use the variance-reduced
# gradient
#
# .. math::
#
#     g = \nabla D(\tilde x) + m \bigl(\nabla D_k(x) - \nabla D_k(\tilde x)\bigr)
#     + \beta \nabla R(x), \qquad x \leftarrow [x - p \odot g]_+ ,
#
# with step size 1.  An epoch with an anchor costs 2 data passes, the others 1,
# so SVRG is run for a budget of data passes, not for a number of epochs.


def svrg(x: Array, max_passes: int):
    passes, obj = [0], [objective(x)]
    epoch = 0
    while passes[-1] < max_passes:
        if epoch % 2 == 0:
            grad_anchor = [subset_gradient(k, x) for k in range(num_subsets)]
            grad_D_anchor = sum(grad_anchor)
            p = diagonal_em_preconditioner(x, S, prior, mask=fov)
            x = xp.clip(x - p * (grad_D_anchor + prior.gradient(x)), 0, None)
            cost = 2
        else:
            cost = 1
        for k in rng.permutation(num_subsets):
            g = grad_D_anchor + num_subsets * (subset_gradient(k, x) - grad_anchor[k]) + prior.gradient(x)
            x = xp.clip(x - p * g, 0, None)
        passes.append(passes[-1] + cost)
        obj.append(objective(x))
        epoch += 1
    return x, passes, obj


# %%
# 8. SAGA-EM
# ----------
#
# SAGA stores the subset back projections :math:`r^{(k)}`, all computed at the
# start image (one data pass), and replaces the one of the visited subset.
# (Filling the store during the OSEM warm start would save this pass, but
# the stored :math:`r^{(k)}` then belong to very different images and SAGA-EM
# was slower and erratic in the first epochs.)  The
# variance-reduced estimate of the full back projection,
#
# .. math::
#
#     \hat r = \sum_j r^{(j)}_{\rm stored} + m \bigl(r^{(k)}(x) - r^{(k)}_{\rm stored}\bigr),
#
# gives the EM statistic :math:`\hat e = x \odot \max(\hat r, 0)` of a MAP-EM
# update with the full sensitivity :math:`S`.  Since :math:`\nabla D = S -
# \sum_j r^{(j)}`, this is SAGA's gradient estimate turned into an EM-type
# step: positive iterates, no step size.  1 data pass per epoch, no anchors.
#
# (The SVRG analogue, the stochastic EM with variance reduction of
# :footcite:t:`Chen2018`, uses anchors like SVRG; it behaved like SVRG in our
# tests and is not shown.  Variance reduction has to be applied to
# :math:`r`, not to the EM statistic :math:`x \odot r` -- see
# :doc:`/theory/subset_algorithms`.)


def saga_em(x: Array, epochs: int):
    store = [ratio_backprojection(k, x) for k in range(num_subsets)]
    r_sum = sum(store)
    passes, obj = [1], [objective(x)]
    for _ in range(epochs):
        for k in rng.permutation(num_subsets):
            r_new = ratio_backprojection(k, x)
            r_hat = r_sum + num_subsets * (r_new - store[k])
            r_sum = r_sum + (r_new - store[k])
            store[k] = r_new
            x = map_em_update(x * xp.clip(r_hat, 0, None), x, S)
        passes.append(passes[-1] + 1)
        obj.append(objective(x))
    return x, passes, obj


# %%
# 9. Reconstructions
# ------------------
#
# All three start from the warm-start image and get (about) the same budget
# of ``num_epochs`` data passes: ``num_epochs`` epochs of OS-MAP-EM and
# SAGA-EM (plus the pass that fills the store of SAGA-EM), about two thirds
# as many epochs of SVRG.  The reference optimum :math:`\Phi^*` comes from a
# three times longer SVRG run.

results = {
    "OS-MAP-EM": os_map_em(x_init),
    "SVRG": svrg(x_init, num_epochs),  # budget in data passes
    "SAGA-EM": saga_em(x_init, num_epochs),
}
x_ref, _, obj_ref = svrg(x_init, num_passes_ref)
f_star = min(min(obj_ref), *(min(r[2]) for r in results.values()))

# %%
# 10. Convergence
# ---------------
#
# Normalised objective gap :math:`(\Phi - \Phi^*) / (\Phi_0 - \Phi^*)`
# (:math:`\Phi_0`: warm start) against the number of data passes (one
# forward and one back projection of all data), the dominant cost.  Gaps
# close to the accuracy of the reference (its last few epochs) are not
# meaningful.

colors = {"OS-MAP-EM": EXAMPLE_COLORS[3], "SVRG": EXAMPLE_COLORS[0], "SAGA-EM": EXAMPLE_COLORS[7]}
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
for name, (_, passes, obj) in results.items():
    gap = np.maximum((np.asarray(obj) - f_star) / (obj[0] - f_star), 1e-12)
    ax.semilogy(passes, gap, "-o", ms=3, color=colors[name], label=name)
ax.set_xlabel("data passes")
ax.set_ylabel(r"$(\Phi - \Phi^*) / (\Phi_0 - \Phi^*)$")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.show()

# %%
# 11. Images
# ----------
#
# Central slice after the (equal) budget of data passes of each algorithm, the reference, and a
# profile through the hottest insert.

xt = to_numpy_array(x_true)
sl = img_shape[2] // 2
images = {"reference": to_numpy_array(x_ref), "warm start (OSEM, 1 epoch)": to_numpy_array(x_init)}
images.update({name: to_numpy_array(r[0]) for name, r in results.items()})

fig, ax = plt.subplots(1, 6, figsize=(18, 3.4), layout="constrained")
vmax = 1.1 * float(xt.max())
for a, (name, img) in zip(ax[:5], images.items()):
    im = a.imshow(img[..., sl].T, cmap="Greys", vmin=0, vmax=vmax, origin="lower")
    a.set_title(name, fontsize=9)
    a.set_axis_off()
fig.colorbar(im, ax=ax[:5], fraction=0.02)
i_hot = np.argwhere((xt == xt.max())[..., sl])[0]
ax[5].plot(xt[:, i_hot[1], sl], color="k", lw=1, label="truth")
for name, img in images.items():
    if name in colors or name == "reference":
        ax[5].plot(img[:, i_hot[1], sl], color=colors.get(name, "0.5"), lw=1.5, label=name)
ax[5].set_title("profile through the hot insert", fontsize=9)
ax[5].legend(fontsize=7)
fig.show()

# %%
# Summary
# -------
#
# - **OS-MAP-EM** is fast in the first epochs but does not converge.
# - **SVRG** (preconditioner with the majorizer curvature and the floor, step
#   size 1) and **SAGA-EM** (variance-reduced back projection + MAP-EM update)
#   converge with subsets.  SVRG needs only gradients; SAGA-EM keeps the
#   iterates positive and needs no step size and no anchor passes.
# - Both store one image per subset; the memory is dominated by the data.
#   The same algorithms with listmode data:
#   :ref:`sphx_glr_auto_examples_04_listmode_algorithms_00_run_listmode_svrg_saga_em.py`.
#
# .. seealso::
#
#    **Next:** :ref:`sphx_glr_auto_examples_03_algorithms_05_run_pdhg_spdhg_dtv.py`
#    -- PDHG and SPDHG with a non-smooth prior (directional total variation).
#
# References
# ----------
#
# .. footbibliography::

# sphinx_gallery_thumbnail_number = 1
