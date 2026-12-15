"""
PETRIC data: post-smoothed OSEM and MAP with the RDP (preconditioned SVRG)
==========================================================================

:bdg-primary:`real data` :bdg-secondary:`advanced` :bdg-light:`GPU recommended`

Two reconstructions of a data set of the `PETRIC
<https://github.com/SyneRBI/PETRIC>`_ challenges:

1. the clinical standard: a few epochs of **OSEM** :footcite:p:`Hudson1994`
   from a uniform image, stopped early and smoothed with a Gaussian
   post-filter;
2. the MAP problem of the challenge: the Poisson log-likelihood of the data
   plus the **relative difference prior** (RDP) :footcite:p:`Nuyts2002`
   with spatially variant weights :math:`\\kappa` :footcite:p:`Tsai2020`,

   .. math::

       \\hat x = \\arg\\min_{x \\geq 0} \\; \\sum_i \\bigl(\\bar y_i(x) - y_i
       \\log \\bar y_i(x)\\bigr) + \\beta R(x), \\qquad \\bar y = m \\odot (A x
       + a),

   solved with a few epochs of **preconditioned SVRG**
   :footcite:p:`Johnson2013` -- the algorithm of the winning submission of
   PETRIC 2 -- started from the post-smoothed OSEM image.

Both are compared with the reference image of the challenge (the converged
MAP solution, computed with STIR) using the metrics of the challenge.

**You will learn**

- how to reconstruct real (non-TOF or TOF) data with the forward model
  :math:`\\bar y = m \\odot (A x + a)` and view subsets,
- how PETRIC's objective (penalisation factor, :math:`\\varepsilon`,
  :math:`\\kappa`, neighbour weights) is set up with
  :class:`.RelativeDifferencePrior`, with STIR's units converted,
- how to write SVRG with the diagonal EM preconditioner plus the curvature
  of the prior, and how close a few epochs get to the converged solution
  (much closer than post-smoothed OSEM).

**Prerequisites:**
:ref:`sphx_glr_auto_examples_07_real_data_00_petric_data.py` (reading the data,
units), :ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem.py`
(OSEM) and :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`
(SVRG and its preconditioner).

.. note::

    This example needs a PETRIC data set and is **not run** when the
    documentation is built; see
    :ref:`sphx_glr_auto_examples_07_real_data_00_petric_data.py` for the
    download and the helpers in `petric_utils.py
    <https://github.com/KUL-recon-lab/parallelproj/blob/main/docs/examples/07_real_data/petric_utils.py>`_;
    set ``dataset_dir`` below (or the environment variable
    ``PARALLELPROJ_PETRIC_DATASETDIR``) to the directory of your data set.
    An epoch takes seconds on a GPU and minutes on a CPU.
"""

# %%
# 0. Setup
# --------

import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from parallelproj._examples_utils import (
    EXAMPLE_COLORS,
    suggest_array_backend_and_device,
)
from parallelproj.functions import (
    NegPoissonLogL,
    RelativeDifferencePrior,
    diagonal_em_preconditioner,
)
from parallelproj.operators import NeighbourDifference

from petric_utils import (
    gaussian_smooth,
    load_petric_data,
    petric_metrics,
    petric_num_subsets,
    show_images,
    subset_models,
)

xp, dev = suggest_array_backend_and_device()

# the directory of the data set: the environment variable
# PARALLELPROJ_PETRIC_DATASETDIR if it is set, otherwise the default below
# (adapt it to your download)
dataset_dir = Path(os.environ.get("PARALLELPROJ_PETRIC_DATASETDIR", "data/Siemens_mMR_NEMA_IQ"))

# %%
# 1. Settings
# -----------
#
# OSEM: the number of epochs (sweeps over all subsets) and the FWHM of the
# Gaussian post-filter; early stopping and post-smoothing both control the
# noise.  SVRG: the number of epochs and the step size :math:`\alpha_t` of
# update :math:`t`.
#
# Two step-size settings (``step_size_mode``):
#
# - ``"safe"``: :math:`\alpha_t = 1`.  With the preconditioner of section 5
#   this is the "natural" choice: for the data term alone, a step of size 1
#   from the anchor is an EM update, and the curvature of the prior
#   majorizes the prior.
# - ``"fast"``: :math:`\alpha_t = \max(1, 3.5 / (1 + 0.01\, t))`, starting
#   at 3.5 and decaying to 1 (the schedule of the winning PETRIC 2
#   submission).  Converges much faster in practice, but there is **no
#   guarantee**: on some data sets it diverges (the objective printed at
#   the anchors increases); use ``"safe"`` then.
#
# On the default data set (Siemens mMR NEMA IQ of PETRIC 1, 28 subsets,
# GPU) with ``"fast"``, all metrics of section 7 are below the thresholds
# of the challenge after 5 SVRG epochs (RMSE whole object 0.002, RMSE
# background 0.002, AEM 0.004; about 1.5 s per epoch), and they keep
# decreasing (0.0014, 0.0009, 0.0010 after 8 epochs).  With 14 subsets ``"fast"`` needs 7 epochs, ``"safe"`` more
# than 12 (AEM 0.014 after 12 epochs), and without the curvature of the
# prior in the preconditioner, SVRG diverges on this data set with both
# step sizes.  (These numbers were obtained with a 5 mm post-filter of the
# OSEM start image; the default 8 mm is a better start.)

num_osem_epochs = 3
post_filter_fwhm_mm = 8.0

# number of view subsets (OSEM and SVRG); None: the rule of section 2
num_subsets = None

num_svrg_epochs = 6
step_size_mode = "fast"  # "fast": 3.5 decaying to 1, no guarantee; "safe": 1


def step_size(t: int) -> float:
    """SVRG step size of update t"""
    return max(1.0, 3.5 / (1 + 0.01 * t)) if step_size_mode == "fast" else 1.0


# %%
# 2. Data and subsets
# -------------------
#
# The views are distributed over the subsets (views :math:`k, k + n_s,
# \dots`).  The number of subsets :math:`n_s` is the divisor of the number
# of views closest to "9 unmashed views per subset" (2.5 times as many for
# strongly mashed views; ``petric_utils.petric_num_subsets``): 28 subsets for the
# mMR.  The winning submission of PETRIC 2 used 16 unmashed views per
# subset, for the low-count PETRIC 2 data.  Set ``num_subsets`` above to
# override the rule.  Every
# subset model :math:`A_k x = m_k \odot (P_k x)` (``petric_utils.subset_models``)
# projects only the views of the subset; :math:`s_k = m_k \odot a_k` is the
# contamination of the subset.

data = load_petric_data(dataset_dir, xp, dev)
if num_subsets is None:
    num_subsets = petric_num_subsets(data)
A_k, y_k, s_k = subset_models(data, num_subsets)
print(f"{data.name}: {data.projector.lor_descriptor.num_views} views -> {num_subsets} subsets")

fov = data.fov_mask()
S_k = [Ak.adjoint(xp.ones(Ak.out_shape, dtype=xp.float32, device=dev)) for Ak in A_k]  # A_k^T 1
S = sum(S_k)  # sensitivity A^T 1

# %%
# The data term :math:`D(x) = \sum_k D_k(x)`, :math:`D_k(x) = f_k(A_k x +
# s_k)`, with :math:`f_k` a :class:`.NegPoissonLogL` in its default ("safe")
# mode: finite also in bins with :math:`\bar y = 0` (e.g. :math:`m = 0` in
# the gaps between detectors), where :math:`y / \bar y` would give ``nan``;
# one global :math:`\varepsilon` for all subsets.

eps_d = 1e-6 * float(xp.mean(data.prompts))
f_k = [NegPoissonLogL(y, eps=eps_d) for y in y_k]  # f_k(ybar_k)


def subset_data_gradient(k: int, x):
    """gradient of the data term of subset k, A_k^T grad f_k(A_k x + s_k), and its value"""
    ybar = A_k[k](x) + s_k[k]
    return A_k[k].adjoint(f_k[k].gradient(ybar)), f_k[k](ybar)


# %%
# 3. Early-stopped, post-smoothed OSEM
# ------------------------------------
#
# .. math::
#
#     x \leftarrow \frac{x}{A_k^T 1} \odot A_k^T \frac{y_k}{A_k x + s_k}
#     = x - \frac{x}{A_k^T 1} \odot \nabla D_k(x)
#
# for :math:`k = 1, \dots, n_s`, inside the FOV, starting from a uniform
# image: an EM-preconditioned gradient step on the data term of subset
# :math:`k`.

x = xp.astype(fov, xp.float32)
t0 = time.time()
for epoch in range(num_osem_epochs):
    for k in range(num_subsets):
        grad, _ = subset_data_gradient(k, x)
        x = xp.where(fov, x - x / xp.where(S_k[k] > 0, S_k[k], 1.0) * grad, 0.0)
    print(f"OSEM epoch {epoch + 1}/{num_osem_epochs} ({time.time() - t0:.0f} s)")

x_osem = xp.clip(gaussian_smooth(x, post_filter_fwhm_mm, data.voxel_size), 0, None)

# %%
# 4. PETRIC's MAP objective
# -------------------------
#
# PETRIC uses STIR's RDP with :math:`\gamma = 2`, the full :math:`3 \times
# 3 \times 3` neighbourhood with inverse-distance weights, the :math:`\kappa`
# map of the data set, :math:`\varepsilon = 10^{-3} \max x_\text{OSEM}` and
# the penalisation factor of the data set.  STIR's image is
# :math:`\Delta x` times ours and STIR weights a neighbour at distance
# :math:`d` by :math:`\Delta x / d` (parallelproj: :math:`d_0 / d`, the
# smallest voxel size :math:`d_0`), so the same objective in parallelproj
# units needs :math:`\beta = \beta_\text{STIR} \Delta x^2 / d_0` and
# :math:`\varepsilon = 10^{-3} \max x_\text{OSEM}` of the converted OSEM
# image of the data set (``PETRICData.rdp_parameters``; checked against
# STIR: same value and gradient).

beta, eps = data.rdp_parameters()
neighbours = NeighbourDifference(
    data.image_geometry.shape, "full", voxel_size=data.voxel_size, distance_weighting="inverse"
)
prior = RelativeDifferencePrior(
    data.image_geometry.shape, eps=eps, gamma=2.0, beta=beta, diff_op=neighbours, kappa=data.kappa
)
print(f"beta {beta:.4g} (penalisation factor {data.penalisation_factor:.4g}), eps {eps:.4g}")

# %%
# 5. Preconditioned SVRG
# ----------------------
#
# The gradient of the objective is :math:`\nabla \Phi(x) = \sum_k \nabla
# D_k(x) + \beta \nabla R(x)`.  At the start of every second epoch, SVRG
# computes and stores all :math:`\nabla D_k` at an **anchor**
# :math:`\tilde x` (one data pass) and takes a full gradient step; the other
# updates use the variance-reduced gradient
#
# .. math::
#
#     g = \sum_l \nabla D_l(\tilde x)
#     + n_s \bigl(\nabla D_k(x) - \nabla D_k(\tilde x)\bigr)
#     + \beta \nabla R(x), \qquad
#     x \leftarrow [x - \alpha_t\, p \odot g]_+ ,
#
# with the subsets in random order and the diagonal preconditioner
#
# .. math::
#
#     p = \frac{\underline{x}}{A^T 1 + c(\underline{x})\, \underline{x}}, \qquad
#     \underline{x} = \max(\tilde x, 10^{-3} \langle \tilde x \rangle)
#
# (:func:`.diagonal_em_preconditioner`): the EM preconditioner plus the
# separable majorizer curvature :math:`c` of the prior, updated at every
# anchor.  Without the curvature, the steps are far too large where the
# prior dominates (low sensitivity, low activity), and SVRG diverges.  The prior costs no
# projections and enters with its exact gradient (its terms of the
# variance reduction cancel).  The objective is recorded at the anchors
# (the data term comes for free with the gradients): it must decrease.
# With ``step_size_mode = "fast"`` it may not; use ``"safe"`` then
# (section 1).

x = x_osem
rng = np.random.default_rng(1)

history = {"epoch": [0], "metrics": [petric_metrics(data, x)], "objective": []}
update = 0  # update number t of the step size
t0 = time.time()
for epoch in range(num_svrg_epochs):
    if epoch % 2 == 0:  # anchor: all subset gradients at the current image
        grad_anchor, data_terms = zip(*(subset_data_gradient(k, x) for k in range(num_subsets)))
        history["objective"].append((epoch, sum(data_terms) + float(prior(x))))
        grad_data_anchor = sum(grad_anchor)
        p = diagonal_em_preconditioner(x, S, prior, mask=fov)
        x = xp.clip(x - step_size(update) * p * (grad_data_anchor + prior.gradient(x)), 0, None)
        update += 1
    for k in rng.permutation(num_subsets):
        grad, _ = subset_data_gradient(k, x)
        g = grad_data_anchor + num_subsets * (grad - grad_anchor[k]) + prior.gradient(x)
        x = xp.clip(x - step_size(update) * p * g, 0, None)
        update += 1
    history["epoch"].append(epoch + 1)
    history["metrics"].append(petric_metrics(data, x))
    print(f"SVRG epoch {epoch + 1}/{num_svrg_epochs} ({time.time() - t0:.0f} s): {history['metrics'][-1]}")

x_svrg = x

# %%
# 6. Results
# ----------
#
# The post-smoothed OSEM image, the SVRG image and the reference image of
# the challenge, in STIR units (``PETRICData.to_stir_units``: parallelproj
# image times the x voxel size), with the same colour scale (top: linear,
# bottom: square root to compress the dynamic range), through the hottest
# voxel of the reference.  OSEM is noisier in the background and has less
# contrast in the small spheres; SVRG is close to the reference after a
# few epochs.

g = data.image_geometry
images = {
    f"OSEM {num_osem_epochs} ep. x {num_subsets} subsets + {post_filter_fwhm_mm:g} mm": data.to_stir_units(x_osem),
    f"MAP-RDP, SVRG {num_svrg_epochs} epochs": data.to_stir_units(x_svrg),
}
if data.reference is not None:
    images["reference (PETRIC)"] = data.to_stir_units(data.reference)
fig, (ix, iy, iz) = show_images(images, g)
fig.show()

# %%
# The differences to the reference (same slices; the colour scale is 10% of
# the maximum of the reference).

if data.reference is not None:
    ref = images["reference (PETRIC)"]
    vd = 0.1 * float(ref.max())
    ext = [n * v for n, v in zip(g.shape, g.voxel_size)]
    fig, ax = plt.subplots(2, 2, figsize=(8, 4 + 4 * ext[2] / ext[1]), layout="constrained",
                           height_ratios=[ext[1], ext[2]])
    kw = {"cmap": "seismic", "vmin": -vd, "vmax": vd, "origin": "lower"}
    for j, (title, label) in enumerate(zip(images, ["post-smoothed OSEM", "MAP-RDP (SVRG)"])):
        diff = images[title] - ref
        ax[0, j].imshow(diff[:, ::-1, iz].T, extent=(0, ext[0], 0, ext[1]), **kw)
        pi = ax[1, j].imshow(diff[:, iy, :].T, extent=(0, ext[0], 0, ext[2]), **kw)
        ax[0, j].set_title(f"{label} - reference", fontsize="medium")
    fig.colorbar(pi, ax=ax, shrink=0.7, label="image - reference (STIR units)")
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.show()

# %%
# A profile along x through the hottest voxel.

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
xmm = g.gantry_origin[0] + g.voxel_size[0] * np.arange(g.shape[0])
for (title, im), col in zip(images.items(), EXAMPLE_COLORS):
    ax.plot(xmm, im[:, iy, iz], label=title, color=col)
ax.set_xlabel("x [mm]")
ax.set_ylabel("activity (STIR units)")
ax.legend(fontsize="small")
ax.grid(alpha=0.3)
fig.show()

# %%
# 7. Convergence
# --------------
#
# The PETRIC metrics (relative to the mean of the reference in the
# background) after every SVRG epoch; epoch 0 is the post-smoothed OSEM
# start image.  The dashed lines are the thresholds of the challenge: an
# algorithm "converged" when all metrics stay below them.  Data sets
# without VOIs show the RMSE in the object instead.  Below: the objective
# at the anchors (it must decrease).  On the mMR NEMA IQ data of PETRIC 1
# all three metrics are below the thresholds from epoch 5 on.

if data.reference is not None:
    thresholds = {"RMSE_whole_object": 0.01, "RMSE_background": 0.01, "AEM_VOI": 0.005}
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for name, col in zip(history["metrics"][0], EXAMPLE_COLORS):
        ax.semilogy(history["epoch"], [m[name] for m in history["metrics"]], "o-", color=col, label=name)
        if name in thresholds:
            ax.axhline(thresholds[name], color=col, ls="--", lw=1)
    ax.set_xlabel("SVRG epoch (0: post-smoothed OSEM)")
    ax.set_ylabel("metric")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.show()

for epoch, obj in history["objective"]:
    print(f"objective at the start of SVRG epoch {epoch + 1}: {obj:.10g}")

# %%
# References
# ----------
#
# .. footbibliography::
