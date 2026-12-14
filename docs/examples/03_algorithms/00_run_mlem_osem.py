"""
MLEM and OSEM
=============

:bdg-primary:`reconstruction` :bdg-secondary:`intermediate` :bdg-light:`CPU or GPU`

.. warning::

    **Fewer iterations in the documentation.**  The documentation is built on
    CPU-only machines with a limited build time (Read the Docs), so on a CPU
    this example runs only 4 instead of 50 data passes, and the results shown
    here are **not converged**.  When you run it yourself, use the full number:
    on a GPU this happens automatically; on a CPU set the environment variable
    ``PARALLELPROJ_EXAMPLES_FULL_ITERATIONS=1`` (or increase the number in the
    code).

Maximum-likelihood PET reconstruction minimises the negative Poisson
log-likelihood of the measured data.  This example reconstructs simulated TOF
data with the two classic algorithms: **MLEM** (monotone and convergent, but
slow) and **OSEM** (ordered subsets: much faster in the first iterations, but
without convergence).  We compare them per **data pass** (one forward and
one back projection of all data), the main cost of every algorithm.

**You will learn**

- how to set up a complete TOF forward model :math:`\\bar{y}(x) = A x + s`
  and split it into subsets of views,
- how the EM update can be written as a preconditioned gradient step and
  implemented with :class:`.C2AffineObjective` and :class:`.NegPoissonLogL`,
- why OSEM is fast and why it does not converge.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_02_pet_sinogram_projections_01_run_pet_non_tof_sinogram_projector.py`
(projector, resolution model and attenuation) and
:ref:`sphx_glr_auto_examples_02_pet_sinogram_projections_02_run_pet_tof_sinogram_projector.py`
(TOF projector).
"""

# %%
# 0. Setup
# --------
#
# Every example selects its array backend (NumPy, CuPy or PyTorch) and device
# (CPU or GPU) with ``suggest_array_backend_and_device``: PyTorch on a CUDA
# GPU if available, otherwise the best available backend on the CPU.  The
# same code runs unchanged on all of them.

from __future__ import annotations

from copy import copy

import matplotlib.pyplot as plt
import numpy as np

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
from parallelproj.functions import C1Function, C2AffineObjective, NegPoissonLogL

# to choose explicitly, e.g. suggest_array_backend_and_device("numpy", "cpu")
xp, dev = suggest_array_backend_and_device()

# %%
# 1. Reconstruction settings
# --------------------------
#
# OSEM splits the data into ``num_subsets`` subsets.  An **epoch** is one
# cycle through all subsets and costs one data pass, like one MLEM iteration.
# We run OSEM with 24 and with 6 subsets and MLEM for the same number of data
# passes.  The long MLEM reference (``num_passes * 24`` iterations, i.e. as
# many updates as OSEM with 24 subsets) only runs with the full number of
# iterations (on a GPU).

num_subsets = 24
num_subsets_small = 6

# fewer data passes on the CPU
num_passes = iterations_for_device(dev, cpu=4, gpu=50, what="data passes")
num_iter_mlem_ref = num_passes * num_subsets

# the MLEM reference (1200 iterations) only runs with the full number of
# iterations: on a GPU, or with PARALLELPROJ_EXAMPLES_FULL_ITERATIONS=1
run_mlem_ref = num_iter_mlem_ref >= 1000

# %%
# 2. Scanner, sinogram and image
# ------------------------------
#
# We use a small regular polygon scanner (16 sides, 5 rings), a span-1
# sinogram with a maximum ring difference of 2, and an image of
# 55 x 55 x 8 voxels of 2 mm.  The ground truth :math:`x_{true}` is an
# elliptic cylinder with hot and cold spherical inserts.

num_rings = 5
scanner = parallelproj.pet_scanners.RegularPolygonPETScannerGeometry(
    xp,
    dev,
    radius=65.0,
    num_sides=16,
    num_lor_endpoints_per_side=12,
    lor_spacing=2.3,
    ring_positions=xp.linspace(-10, 10, num_rings, device=dev),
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

# %%
# 3. Forward model :math:`\bar{y}(x) = A x + s`
# ---------------------------------------------
#
# The linear operator :math:`A` combines an image-based resolution model
# (Gaussian, 2 mm FWHM), a TOF projector (13 TOF bins of 12 mm) and
# attenuation (water, :math:`\mu` = 0.01 / mm, inside the phantom).  The
# attenuation sinogram is computed with the projector *before* TOF is enabled,
# so it has no TOF axis; for TOF, ``xp.broadcast_to`` repeats it over the TOF
# bins without copying data (a zero-stride view).
#
# .. note::
#     The algorithms below work with any operator that subclasses
#     :class:`.LinearOperator` (e.g. the high-level projectors).  Leave out
#     the ``proj.tof_parameters`` line to reconstruct non-TOF data.

x_att = 0.01 * xp.astype(x_true > 0, xp.float32)
att_sino = xp.exp(-proj(x_att))

proj.tof_parameters = parallelproj.tof.TOFParameters(
    num_tofbins=13, tofbin_width=12.0, sigma_tof=12.0
)

att_values = (
    xp.broadcast_to(xp.expand_dims(att_sino, axis=-1), proj.out_shape)
    if proj.tof
    else att_sino
)
att_op = parallelproj.operators.ElementwiseMultiplicationOperator(att_values)

res_model = parallelproj.operators.GaussianFilterOperator(
    proj.in_shape, sigma=[2.0 / (2.3548 * float(vs)) for vs in proj.voxel_size]
)

pet_lin_op = parallelproj.operators.CompositeLinearOperator((att_op, proj, res_model))

# %%
# 4. Simulated data
# -----------------
#
# The noise-free data are :math:`A x_{true} + s`, with a constant
# contamination :math:`s` (scatter and randoms) of half the mean of
# :math:`A x_{true}`.  The measured data :math:`y` are a Poisson realisation.

noise_free_data = pet_lin_op(x_true)

contamination = xp.full(
    noise_free_data.shape,
    0.5 * float(xp.mean(noise_free_data)),
    device=dev,
    dtype=xp.float32,
)

noise_free_data += contamination

np.random.seed(1)
y = xp.asarray(
    np.random.poisson(to_numpy_array(noise_free_data)),
    device=dev,
    dtype=xp.float32,
)

# %%
# 5. Subset forward models :math:`A^k`
# ------------------------------------
#
# ``get_distributed_views_and_slices`` distributes the sinogram views over the
# subsets.  The views define a subset projector (a copy of the full projector
# that projects only these views); the slices extract the matching subset of
# the data, contamination and attenuation sinograms.  Each subset operator
# :math:`A^k` chains the resolution model, the subset projector and the
# subset of the attenuation sinogram.



def subset_operators(m: int) -> tuple[list, list]:
    """subset operators A^k and data slices for m subsets of views"""
    views, slices = proj.lor_descriptor.get_distributed_views_and_slices(
        m, len(proj.out_shape)
    )
    # the attenuation sinogram has no TOF axis: slices for 3 dimensions
    _, slices_non_tof = proj.lor_descriptor.get_distributed_views_and_slices(m, 3)
    # clear the cached LOR endpoints since we create many copies of the projector
    proj.clear_cached_lor_endpoints()

    linops = []
    for k in range(m):
        subset_proj = copy(proj)
        subset_proj.views = views[k]
        subset_att_sino = att_sino[slices_non_tof[k]]
        subset_att_values = (
            xp.broadcast_to(
                xp.expand_dims(subset_att_sino, axis=-1), subset_proj.out_shape
            )
            if subset_proj.tof
            else subset_att_sino
        )
        linops.append(
            parallelproj.operators.CompositeLinearOperator(
                [
                    parallelproj.operators.ElementwiseMultiplicationOperator(
                        subset_att_values
                    ),
                    subset_proj,
                    res_model,
                ]
            )
        )
    return linops, slices


# %%
# 6. The EM update as a preconditioned gradient step
# --------------------------------------------------
#
# Both algorithms minimise the negative Poisson log-likelihood
#
# .. math::
#     f(x) = \sum_i \bar{y}_i - y_i \log \bar{y}_i, \qquad \bar{y}(x) = A x + s
#
# subject to :math:`x \geq 0`.  (The values of :class:`.NegPoissonLogL`
# plotted below are the Poisson deviance, which differs from :math:`f` by a
# constant that depends only on the data.)  The EM update used in MLEM and
# OSEM is
# :footcite:p:`Dempster1977` :footcite:p:`Shepp1982` :footcite:p:`Lange1984`
# :footcite:p:`Hudson1994`
#
# .. math::
#     x^+ = \frac{x}{A^T 1} A^T \frac{y}{A x + s}
#
# which can be rewritten as a preconditioned gradient descent step with
# diagonal preconditioner :math:`D = \operatorname{diag}(x / (A^T 1))`:
#
# .. math::
#     x^+ = x - D \, \nabla_x f(x).
#
# We implement this as a single function used by both MLEM and OSEM.


def em_update(
    x_cur: Array,
    data_fidelity: C1Function,
    adj_ones: Array,
    img_mask: Array | None = None,
) -> Array:
    """One EM update rewritten as a preconditioned gradient descent step.

    Computes :math:`x^+ = x - D \\nabla f(x)` where the diagonal
    preconditioner is :math:`D = \\operatorname{diag}(x / (A^T 1))`.
    Voxels outside the FOV are excluded via ``img_mask`` to avoid
    division by the zero sensitivity values in ``adj_ones``.

    Parameters
    ----------
    x_cur : Array
        Current image estimate.
    data_fidelity : C1Function
        Differentiable data-fidelity term whose gradient is evaluated at
        ``x_cur``.
    adj_ones : Array
        Sensitivity image :math:`A^T 1` (or subset variant
        :math:`(A^k)^T 1`).
    img_mask : Array or None, optional
        Boolean FOV mask (``True`` inside the FOV).  Preconditioner is
        zeroed outside the FOV so that zero-sensitivity voxels do not
        produce NaN / Inf.  Pass ``None`` when every voxel is in the FOV.

    Returns
    -------
    Array
        Updated image :math:`x^+`, same shape as ``x_cur``.
    """
    if img_mask is None:
        d = x_cur / adj_ones
    else:
        d = xp.where(img_mask, x_cur / adj_ones, xp.zeros_like(x_cur))
    return x_cur - d * data_fidelity.gradient(x_cur)


# %%
# 7. Subset objectives, sensitivity images and FOV mask
# -----------------------------------------------------
#
# For every subset :math:`k` we define the data fidelity :math:`f_k`
# (:class:`.C2AffineObjective` of :class:`.NegPoissonLogL`) and the subset
# sensitivity image :math:`(A^k)^T 1`; the full data fidelity :math:`f` is
# used by MLEM and to evaluate the objective of all algorithms.
#
# The scanner's cylindrical field of view (FOV) does not cover every voxel of
# the image grid.  Voxels outside the FOV are never intersected by any LOR, so
# their sensitivity :math:`(A^T 1)_i = 0`, and dividing by it in the EM
# preconditioner would produce NaN / Inf values that corrupt the
# reconstruction.  :meth:`.RegularPolygonPETProjector.fov_mask` returns a
# boolean array that is ``True`` inside the FOV.  ``fov_mask`` is set to
# ``None`` when every image voxel is inside the FOV (no masking needed).
#
# .. note::
#     By default :class:`.NegPoissonLogL` evaluates a "safe epsilon"
#     (shifted Poisson) surrogate: a tiny ``eps = rel_eps * mean(y)`` is
#     added to the measured and the expected data.  This is finite for any
#     non-negative expectation (never ``nan`` / ``inf``), at the price of a
#     tiny (~``rel_eps``) bias that vanishes at the fit.  Since our
#     contamination is strictly positive, the expected data ``A x + s`` is
#     positive in every bin and we can use ``exact=True`` to evaluate the
#     unmodified log-likelihood instead (bins with ``y = 0`` are still
#     handled exactly), see
#     :ref:`sphx_glr_auto_examples_03_algorithms_08_run_mlem_negpoissonlogl_modes.py`.

exact_mode = bool(xp.min(contamination) > 0)


def subset_objectives(m: int) -> tuple[list[C1Function], list[Array]]:
    """subset data fidelities f_k and subset sensitivity images for m subsets"""
    linops, slices = subset_operators(m)
    fidelities = [
        C2AffineObjective(
            NegPoissonLogL(y[sl], exact=exact_mode), linops[k], contamination[sl]
        )
        for k, sl in enumerate(slices)
    ]
    sens = [op.adjoint(xp.ones(op.out_shape, dtype=xp.float32, device=dev)) for op in linops]
    return fidelities, sens


full_data_fidelity = C2AffineObjective(
    NegPoissonLogL(y, exact=exact_mode), pet_lin_op, contamination
)
adjoint_ones = pet_lin_op.adjoint(
    xp.ones(pet_lin_op.out_shape, dtype=xp.float32, device=dev)
)

cyl_mask = proj.fov_mask()
fov_mask = None if bool(xp.all(cyl_mask)) else cyl_mask

x_start = xp.ones(pet_lin_op.in_shape, dtype=xp.float32, device=dev)
if fov_mask is not None:
    x_start = xp.where(fov_mask, x_start, xp.zeros_like(x_start))

# %%
# 8. MLEM
# -------
#
# One MLEM iteration uses the full data (:math:`A`, :math:`y`, :math:`s`)
# and the full sensitivity image :math:`A^T 1`.  Every iteration decreases
# the objective, and the iterates converge to the maximum-likelihood
# solution, but slowly.  All algorithms start from a uniform image.


def mlem(num_iter: int) -> tuple[Array, list[float]]:
    x = xp.asarray(x_start, copy=True)
    obj = [full_data_fidelity(x)]
    for i in range(num_iter):
        print(f"MLEM iteration {(i + 1):04} / {num_iter:04}", end="\r")
        x = em_update(x, full_data_fidelity, adjoint_ones, fov_mask)
        obj.append(full_data_fidelity(x))
    print()
    return x, obj


x_mlem, obj_mlem = mlem(num_passes)

# %%
# 9. OSEM
# -------
#
# One OSEM epoch cycles through all :math:`m` subsets, each update using the
# subset operator :math:`A^k`, the subset data and the subset sensitivity
# :math:`(A^k)^T 1` :footcite:p:`Hudson1994`.  Every subset update is an EM
# step for the data of *one* subset; it costs :math:`1/m` of a data pass, and
# in the first iterations it improves the image almost as much as a full
# MLEM iteration.  OSEM is therefore up to :math:`m` times faster.
#
# **Why OSEM does not converge.**  At the maximum-likelihood solution
# :math:`\hat x`, the full gradient :math:`\nabla f(\hat x) = \sum_k \nabla
# f_k(\hat x)` is zero, but the subset gradients :math:`\nabla f_k(\hat x)` are
# not (the subsets contain different noisy data).  An OSEM subset update
# therefore moves *away* from :math:`\hat x`, and with a fixed number of
# subsets the iterates end in a **limit cycle** around the solution instead
# of converging.  The more subsets, the faster the start and the larger the
# limit cycle.  Subset methods that converge (SVRG, SAGA-EM) correct the
# subset gradients, see
# :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`.


def osem(m: int) -> tuple[Array, list[float]]:
    fidelities, sens = subset_objectives(m)
    x = xp.asarray(x_start, copy=True)
    obj = [full_data_fidelity(x)]
    for i in range(num_passes):
        print(f"OSEM ({m} subsets) epoch {(i + 1):04} / {num_passes:04}", end="\r")
        for k in range(m):
            x = em_update(x, fidelities[k], sens[k], fov_mask)
        obj.append(full_data_fidelity(x))
    print()
    return x, obj


x_osem, obj_osem = osem(num_subsets)
x_osem_small, obj_osem_small = osem(num_subsets_small)

if run_mlem_ref:
    _, obj_mlem_ref = mlem(num_iter_mlem_ref)

# %%
# 10. Convergence per data pass
# -----------------------------
#
# The negative Poisson log-likelihood :math:`f(x)` against the number of data
# passes.  With the full number of iterations (on a GPU), the grey line shows
# the value MLEM reaches after ``num_iter_mlem_ref`` iterations -- as many
# updates as OSEM with 24 subsets.

curves = {
    "MLEM": (obj_mlem, EXAMPLE_COLORS[0]),
    f"OSEM ({num_subsets_small} subsets)": (obj_osem_small, EXAMPLE_COLORS[7]),
    f"OSEM ({num_subsets} subsets)": (obj_osem, EXAMPLE_COLORS[3]),
}
f_min = min(min(obj) for obj, _ in curves.values())
if run_mlem_ref:
    f_min = min(f_min, obj_mlem_ref[-1])

fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
for label, (obj, color) in curves.items():
    ax.plot(np.arange(len(obj)), obj, "-o", ms=3, color=color, label=label)
if run_mlem_ref:
    ax.axhline(
        obj_mlem_ref[-1],
        color="0.4",
        ls="--",
        label=f"MLEM ({num_iter_mlem_ref} iterations)",
    )
# zoom: from the value after one MLEM iteration down to the lowest value
ax.set_ylim(f_min - 0.05 * (obj_mlem[1] - f_min), obj_mlem[1])
ax.set_xlabel("data passes")
ax.set_ylabel("negative Poisson log-likelihood f(x)")
ax.grid(True, alpha=0.3)
ax.legend()
fig.show()

# %%
# Per data pass, OSEM decreases the objective much faster than MLEM, and the
# more subsets, the faster.  With the full number of iterations, both OSEM
# curves level off at different values (their limit cycles), above the value
# that MLEM reaches with as many updates.

# %%
# 11. Images
# ----------
#
# Central slice of the final images, with the same colour scale.  After the
# same number of data passes, the OSEM images are sharper (more converged)
# -- and noisier: without a prior, the noise grows as the iterates approach
# the maximum-likelihood solution.  Priors are added in
# :ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py`.

sl = img_shape[2] // 2
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), layout="constrained")
vmax = 1.1 * float(xp.max(x_true))
for a, (img, title) in zip(
    ax,
    (
        (x_true, "ground truth"),
        (x_mlem, f"MLEM, {num_passes} it."),
        (x_osem_small, f"OSEM {num_subsets_small} subsets, {num_passes} ep."),
        (x_osem, f"OSEM {num_subsets} subsets, {num_passes} ep."),
    ),
):
    im = a.imshow(to_numpy_array(img)[..., sl].T, cmap="Greys", vmin=0, vmax=vmax, origin="lower")
    a.set_title(title, fontsize=9)
    a.set_axis_off()
fig.colorbar(im, ax=ax, fraction=0.02)
fig.show()

# %%
# Summary
# -------
#
# - The EM update is a preconditioned gradient step with preconditioner
#   :math:`\operatorname{diag}(x / (A^T 1))`; MLEM applies it to the full
#   data, OSEM to one subset at a time.
# - OSEM with :math:`m` subsets is up to :math:`m` times faster per data pass
#   in the first iterations, but it does not converge: it ends in a limit
#   cycle whose size grows with the number of subsets.
# - Compare algorithms per data pass, the dominant cost.
# - Voxels outside the scanner FOV have zero sensitivity and must be masked
#   in the preconditioner.
#
# .. seealso::
#
#    The theory: :doc:`/theory/mm` and :doc:`/theory/subset_algorithms`.
#
#    **Next:** :ref:`sphx_glr_auto_examples_03_algorithms_01_run_fbp.py`
#    -- filtered back projection versus MLEM.
#
# .. rubric:: References
#
# .. footbibliography::

# sphinx_gallery_thumbnail_number = 1
