"""
Listmode SVRG and SAGA-EM with the relative difference prior
============================================================

:bdg-primary:`reconstruction` :bdg-secondary:`advanced` :bdg-light:`CPU or GPU`

.. warning::

    **Fewer iterations in the documentation.**  The documentation is built on
    CPU-only machines with a limited build time (Read the Docs), so on a CPU
    this example runs only 4 instead of 30 epochs, and the results shown here
    are **not converged**.  When you run it yourself, use the full number: on a
    GPU this happens automatically; on a CPU set the environment variable
    ``PARALLELPROJ_EXAMPLES_FULL_ITERATIONS=1`` (or increase the number in the
    code).

The subset methods of
:ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py` -- OS-MAP-EM,
SVRG and SAGA-EM -- reconstruct **TOF listmode data** with the relative
difference prior (RDP) with exactly the same update formulas.  Only the
subset back projection of the ratio changes: every event is a bin with one
count,

.. math::

    r^{(k)}(x) = A_{{\\rm LM},k}^T \\frac{1}{A_{{\\rm LM},k}\\, x + s_k},

where subset :math:`k` holds every :math:`m`-th event.  The sensitivity
image :math:`S = A^T 1` cannot be computed from the events; it comes from
the (sinogram) forward model of all possible LORs.

**You will learn**

- how to convert a sinogram into an event list and set up the listmode
  forward model,
- that the listmode negative log-likelihood :class:`.NegPoissonLogLListmode`
  has the same gradient as the sinogram one (the values differ by a
  constant),
- how to sort the events once to speed up the TOF listmode projections on
  GPUs,
- how to set up listmode subsets, their objectives and gradients,
- how to compute :math:`\\kappa` and the objective from listmode data,
- that OS-MAP-EM, SVRG and SAGA-EM need no change for listmode data, and
  that listmode SVRG converges like sinogram SVRG.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`
(the algorithms, for sinograms) and
:ref:`sphx_glr_auto_examples_02_pet_sinogram_projections_04_run_pet_listmode_projector.py`
(the listmode projector).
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
from scipy.ndimage import gaussian_filter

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
    NegPoissonLogLListmode,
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
# As in the sinogram example: ``num_subsets`` subsets, RDP with ``gamma``,
# ``eps`` (relative to the background activity) and ``beta``.
# ``count_factor`` scales the activity, and with it the number of events.
# The data term and the RDP both scale like the activity, so ``beta`` needs
# no count scaling; with 15 % of the counts of the sinogram example, we use
# twice its ``beta`` for a smoother image.

num_subsets = 12
num_epochs = iterations_for_device(dev, cpu=4, gpu=30, what="epochs")
num_epochs_ref = 2 * num_epochs  # longer run for the reference optimum

count_factor = 0.15

gamma = 4.0
eps = 1e-3
beta = 6.0  # smoother than the sinogram example (fewer counts)

# %%
# 2. Scanner, forward model and data
# ----------------------------------
#
# The scanner, image and TOF forward model (resolution model, TOF projector,
# attenuation) of the sinogram example.  The data are simulated as a TOF
# sinogram and converted to an event list with
# :meth:`.RegularPolygonPETProjector.convert_sinogram_to_listmode`.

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

x_true = count_factor * elliptic_cylinder_phantom(
    xp, dev, image_shape=img_shape, voxel_size=voxel_size
)
x_att = 0.01 * xp.astype(x_true > 0, xp.float32)
att_sino = xp.exp(-proj(x_att))

proj.tof_parameters = parallelproj.tof.TOFParameters(
    num_tofbins=13, tofbin_width=12.0, sigma_tof=12.0
)
res_model = parallelproj.operators.GaussianFilterOperator(
    img_shape, sigma=[2.0 / (2.3548 * vs) for vs in voxel_size]
)
A = parallelproj.operators.CompositeLinearOperator(
    (
        parallelproj.operators.ElementwiseMultiplicationOperator(
            xp.broadcast_to(xp.expand_dims(att_sino, axis=-1), proj.out_shape)
        ),
        proj,
        res_model,
    )
)

trues = A(x_true)
s_bin = 0.5 * float(xp.mean(trues))  # constant contamination per bin
np.random.seed(1)
y = xp.asarray(
    np.random.poisson(to_numpy_array(trues + s_bin)), dtype=xp.int16, device=dev
)
start_coords, end_coords, tofbins = proj.convert_sinogram_to_listmode(y)
num_events = start_coords.shape[0]
print(f"{num_events:.3g} events")

# the sensitivity image needs all possible LORs: from the sinogram model
S = A.adjoint(xp.ones(A.out_shape, dtype=xp.float32, device=dev))
fov = S > 0
s_sum = s_bin * float(np.prod(A.out_shape))  # total expected contamination

# %%
# 3. Sorting the events
# ---------------------
#
# The TOF listmode projectors process consecutive events together (on GPUs
# 32 at a time) and are much faster when these events touch the same region
# of the image.  :meth:`.ListmodePETProjector.event_sort_order` returns the
# order that sorts the events by the direction of their LOR and the position
# of their TOF bin in the image.  We sort the event list **once**, before the
# reconstruction; all other per-event arrays (here none: attenuation factors
# and contamination are computed from the sorted events below) have to be
# reordered in the same way.
#
# .. note::
#
#     The gain depends on the hardware and the size of the problem: up to an
#     order of magnitude on GPUs with millions of events and an image that is
#     much bigger than the GPU caches, little on CPUs and for small problems
#     like this one.  The order of the events does not change the result of a
#     projection.

lm_proj_all = parallelproj.projectors.ListmodePETProjector(
    start_coords, end_coords, img_shape, voxel_size, proj.img_origin
)
lm_proj_all.tof_parameters = proj.tof_parameters
lm_proj_all.event_tofbins = tofbins
order = lm_proj_all.event_sort_order()

start_coords = xp.take(start_coords, order, axis=0)
end_coords = xp.take(end_coords, order, axis=0)
tofbins = xp.take(tofbins, order, axis=0)
del lm_proj_all

# %%
# 4. Listmode subsets
# -------------------
#
# Subset :math:`k` holds the events :math:`k, k + m, k + 2m, \dots` of the
# sorted list: every subset is spread evenly over the data and is sorted as
# well (for a time-ordered or shuffled event list you can also sort every
# subset on its own).  Every
# subset operator :math:`A_{{\rm LM},k}` chains the resolution model, a
# :class:`.ListmodePETProjector` for the events of the subset, and their
# attenuation factors.  The contamination of an event is the contamination
# :math:`s` of its bin.


def listmode_operator(start: Array, end: Array, bins: Array) -> parallelproj.operators.LinearOperator:
    lm_proj = parallelproj.projectors.ListmodePETProjector(
        start, end, img_shape, voxel_size, proj.img_origin
    )
    att = xp.exp(-lm_proj(x_att))  # non-TOF projection: attenuation factors
    lm_proj.tof_parameters = proj.tof_parameters
    lm_proj.event_tofbins = bins
    lm_proj.tof = True
    return parallelproj.operators.CompositeLinearOperator(
        (parallelproj.operators.ElementwiseMultiplicationOperator(att), lm_proj, res_model)
    )


A_k = [
    listmode_operator(
        xp.asarray(start_coords[k::num_subsets], copy=True),
        xp.asarray(end_coords[k::num_subsets], copy=True),
        xp.asarray(tofbins[k::num_subsets], copy=True),
    )
    for k in range(num_subsets)
]
s_k = [xp.full(Ak.out_shape, s_bin, dtype=xp.float32, device=dev) for Ak in A_k]


# subset objectives D_k(x): the listmode negative log-likelihood of the events
# of subset k, with 1 / m of the sensitivity image and of the total expected
# contamination.  The default (eps = 0, exact log-likelihood) is fine because
# s > 0 for every event, so the expectation is > 0.  If it can be 0 for an
# event (no or zero contamination), pass eps > 0.
D_k = [
    NegPoissonLogLListmode(A_k[k], S / num_subsets, s_k[k], s_sum / num_subsets)
    for k in range(num_subsets)
]


def subset_gradient(k: int, x: Array) -> Array:
    """grad D_k(x) = S / m - A_LM,k^T (1 / ybar_k(x)): every event has one count"""
    return D_k[k].gradient(x)


def ratio_backprojection(k: int, x: Array) -> Array:
    """r^(k)(x) = A_LM,k^T (1 / ybar_k(x)) = S / m - grad D_k(x)"""
    return xp.clip(S / num_subsets - subset_gradient(k, x), 0, None)


# %%
# For comparison, the **sinogram** subsets of the same data (views
# distributed over the subsets, as in the sinogram example) and their
# gradients :math:`A_k^T (1 - y_k / \bar y_k)`.

y_sino = xp.astype(y, xp.float32)
views, slices = lor_desc.get_distributed_views_and_slices(num_subsets, len(proj.out_shape))
_, slices_att = lor_desc.get_distributed_views_and_slices(num_subsets, 3)
proj.clear_cached_lor_endpoints()
A_sino_k = []
for k in range(num_subsets):
    p_k = copy(proj)
    p_k.views = views[k]
    att_k = xp.broadcast_to(xp.expand_dims(att_sino[slices_att[k]], axis=-1), p_k.out_shape)
    A_sino_k.append(
        parallelproj.operators.CompositeLinearOperator(
            (parallelproj.operators.ElementwiseMultiplicationOperator(att_k), p_k, res_model)
        )
    )


# exact=True: the contamination s_bin is > 0 in every bin (see above)
D_sino_k = [
    C2AffineObjective(
        NegPoissonLogL(y_sino[slices[k]], exact=True),
        A_sino_k[k],
        xp.full(A_sino_k[k].out_shape, s_bin, dtype=xp.float32, device=dev),
    )
    for k in range(num_subsets)
]


def subset_gradient_sino(k: int, x: Array) -> Array:
    """grad D_k(x) = A_k^T (1 - y_k / ybar_k(x)) for sinogram subset k"""
    return D_sino_k[k].gradient(x)


# %%
# 5. Warm start and :math:`\kappa`
# --------------------------------
#
# One listmode OSEM epoch from a uniform image (subset sensitivity
# :math:`S / m`).  :math:`\kappa_j^2 = \sum_i a_{ij}^2 y_i / \bar y_i^2` is
# approximated (as usual) by :math:`[A^T (y \odot A 1 / \bar y^2)]_j`; with
# listmode data, the sum over bins weighted by :math:`y_i` is a sum over
# events, i.e. it needs the subset operators only.

x_init = xp.astype(fov, xp.float32)
for k in range(num_subsets):
    x_init = xp.where(fov, num_subsets * x_init * ratio_backprojection(k, x_init) / xp.where(fov, S, 1.0), 0.0)

x_smooth = xp.asarray(gaussian_filter(to_numpy_array(x_init), 3.0), dtype=xp.float32, device=dev)
ones = xp.ones(img_shape, dtype=xp.float32, device=dev)
kappa = xp.sqrt(sum(Ak.adjoint(Ak(ones) / (Ak(x_smooth) + sk) ** 2) for Ak, sk in zip(A_k, s_k)))
kappa = kappa / float(xp.sqrt(xp.mean(kappa[x_true > 0] ** 2)))

# %%
# 6. Prior and objective
# ----------------------
#
# The RDP as a :class:`.PairwisePrior` (full neighbourhood, inverse-distance
# weights, :math:`\kappa`).  The objective :math:`\Phi = D + \beta R` uses the
# listmode negative log-likelihood :class:`.NegPoissonLogLListmode` of all
# events (equal to the sinogram one up to a constant), evaluated once per
# epoch, for monitoring only.

neighbours = NeighbourDifference(img_shape, "full", voxel_size=voxel_size, distance_weighting="inverse")
prior = PairwisePrior(
    RelativeDifferencePotential(gamma=gamma, eps=eps * count_factor),
    neighbourhood=neighbours,
    kappa=kappa,
    beta=beta,
)
lm_proj_all = listmode_operator(start_coords, end_coords, tofbins)
data_fidelity = NegPoissonLogLListmode(
    lm_proj_all, S, xp.full(lm_proj_all.out_shape, s_bin, dtype=xp.float32, device=dev), s_sum
)

# %%
# **Sinogram and listmode log-likelihood.**  Every event from bin :math:`i`
# contributes :math:`\log \bar y_i`, and there are :math:`y_i` such events, so
# :math:`\sum_e \log \bar y_{i_e} = \sum_i y_i \log \bar y_i`: the listmode
# and the sinogram negative log-likelihood (:class:`.NegPoissonLogL`, which
# returns the deviance) differ by a constant that depends only on the data,
# and their gradients are equal.  We check this at two different images.

sino_fidelity = C2AffineObjective(NegPoissonLogL(y_sino, exact=True), A, xp.full(A.out_shape, s_bin, dtype=xp.float32, device=dev))
for x_test, name in ((x_init, "warm start"), (x_smooth, "smoothed warm start")):
    g_sino, g_lm = sino_fidelity.gradient(x_test), data_fidelity.gradient(x_test)
    rel = float(xp.max(xp.abs(g_sino - g_lm))) / float(xp.max(xp.abs(g_sino)))
    print(
        f"{name:20s}: D_sino - D_LM = {sino_fidelity(x_test) - data_fidelity(x_test):.6e}, "
        f"max. relative gradient difference {rel:.1e}"
    )


def objective(x: Array) -> float:
    return data_fidelity(x) + prior(x)


def map_em_update(e: Array, x: Array, sens: Array) -> Array:
    """De Pierro: positive root of c z^2 + (sens + grad R - c x) z - e = 0"""
    c = prior.separable_majorizer_curvature(x)
    b = sens + prior.gradient(x) - c * x
    sq = xp.sqrt(b * b + 4 * c * e)
    z = xp.where(b > 0, 2 * e / (b + sq), (sq - b) / (2 * xp.where(c > 0, c, 1.0)))
    return xp.where(fov, z, 0.0)


rng = np.random.default_rng(0)

# %%
# 7. The three algorithms
# -----------------------
#
# Identical to the sinogram example, with the listmode ``subset_gradient``
# and ``ratio_backprojection``; the subset sensitivity of OS-MAP-EM is
# :math:`m S_k = S`.  ``svrg`` takes the subset gradient as an argument, so
# that it also runs with the sinogram subsets.


def os_map_em(x: Array):
    passes, obj = [0], [objective(x)]
    for _ in range(num_epochs):
        for k in rng.permutation(num_subsets):
            x = map_em_update(num_subsets * x * ratio_backprojection(k, x), x, S)
        passes.append(passes[-1] + 1)
        obj.append(objective(x))
    return x, passes, obj


def svrg(x: Array, epochs: int, subset_gradient=subset_gradient):
    passes, obj = [0], [objective(x)]
    for epoch in range(epochs):
        if epoch % 2 == 0:  # anchor: all subset gradients, full step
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
    return x, passes, obj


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
# 8. Reconstructions and convergence
# ----------------------------------
#
# All start from the warm-start image; the reference optimum :math:`\Phi^*`
# comes from a twice as long SVRG run.  A data pass is one forward and one
# back projection of all events (listmode) or of all sinogram bins
# (sinogram SVRG, dashed with crosses).  The objective of all runs is the same function
# of the image.

results = {
    "OS-MAP-EM (LM)": os_map_em(x_init),
    "SVRG (LM)": svrg(x_init, num_epochs),
    "SAGA-EM (LM)": saga_em(x_init, num_epochs),
    "SVRG (sinogram)": svrg(x_init, num_epochs, subset_gradient_sino),
}
x_ref, _, obj_ref = svrg(x_init, num_epochs_ref)
f_star = min(min(obj_ref), *(min(r[2]) for r in results.values()))

colors = {
    "OS-MAP-EM (LM)": EXAMPLE_COLORS[3],
    "SVRG (LM)": EXAMPLE_COLORS[0],
    "SAGA-EM (LM)": EXAMPLE_COLORS[7],
    "SVRG (sinogram)": EXAMPLE_COLORS[0],
}
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
for name, (_, passes, obj) in results.items():
    gap = np.maximum((np.asarray(obj) - f_star) / (obj[0] - f_star), 1e-12)
    sino = "sinogram" in name
    ax.semilogy(
        passes, gap, "--" if sino else "-", marker="x" if sino else "o",
        ms=6 if sino else 3, color=colors[name], label=name,
    )
ax.set_xlabel("data passes")
ax.set_ylabel(r"$(\Phi - \Phi^*) / (\Phi_0 - \Phi^*)$")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.show()

# %%
# Listmode and sinogram SVRG nearly coincide: their subsets differ (every
# :math:`m`-th event versus every :math:`m`-th view), but after variance
# reduction the subset choice hardly matters.  OS-MAP-EM levels off, SVRG and
# SAGA-EM keep converging.

# %%
# 9. Images
# ---------

xt = to_numpy_array(x_true)
sl = img_shape[2] // 2
images = {"reference": to_numpy_array(x_ref), "warm start (LM-OSEM, 1 epoch)": to_numpy_array(x_init)}
images.update({name: to_numpy_array(r[0]) for name, r in results.items()})

fig, ax = plt.subplots(1, 6, figsize=(18, 3.4), layout="constrained")
vmax = 1.1 * float(xt.max())
for a, (name, img) in zip(ax, images.items()):
    im = a.imshow(img[..., sl].T, cmap="Greys", vmin=0, vmax=vmax, origin="lower")
    a.set_title(name, fontsize=9)
    a.set_axis_off()
fig.colorbar(im, ax=ax, fraction=0.02)
fig.show()

# %%
# Summary
# -------
#
# - OS-MAP-EM, SVRG and SAGA-EM need only the subset ratio back projections
#   :math:`r^{(k)}`; for listmode data these are back projections of
#   :math:`1 / \bar y` over the events of the subset, with the sensitivity
#   image from the full forward model.
# - The listmode and the sinogram negative log-likelihood differ by a
#   constant and have the same gradient.
# - The convergence per data pass is the same as for sinograms: OS-MAP-EM
#   stalls, SVRG and SAGA-EM converge, and listmode SVRG follows sinogram
#   SVRG.  (A listmode data pass is cheaper than a sinogram pass when there
#   are fewer events than sinogram bins, as for TOF data at clinical counts.)
# - SVRG and SAGA-EM store one image per subset; the event list itself
#   dominates the memory.
#
# .. seealso::
#
#    **Next:** :ref:`sphx_glr_auto_examples_04_listmode_algorithms_01_lm_spdhg.py`
#    -- listmode SPDHG with a non-smooth total variation prior.

# sphinx_gallery_thumbnail_number = 1
