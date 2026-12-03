"""
PETRIC data: MAP reconstruction with the RDP and preconditioned SVRG
====================================================================

:bdg-primary:`real data` :bdg-secondary:`advanced` :bdg-light:`GPU recommended`

The `PETRIC <https://github.com/SyneRBI/PETRIC>`_ challenges asked for the
fastest solution of a MAP problem: the Poisson log-likelihood of the data
plus the **relative difference prior** (RDP) :footcite:p:`Nuyts2002` with
spatially variant weights :math:`\\kappa` :footcite:p:`Tsai2020`,

.. math::

    \\hat x = \\arg\\min_{x \\geq 0} \\; \\sum_i \\bigl(\\bar y_i(x) - y_i \\log \\bar y_i(x)\\bigr) + \\beta R(x),
    \\qquad \\bar y = m \\odot (A x + a).

This example sets up exactly this objective with parallelproj (the
parameters of STIR's RDP converted to parallelproj units) and runs a few
epochs of **preconditioned SVRG** :footcite:p:`Johnson2013` -- the
algorithm of the winning submission of PETRIC 2 -- starting from the OSEM
image of the data set.  The result is compared with the reference image of
the challenge (the converged solution, computed with STIR).

**You will learn**

- how PETRIC's objective (penalisation factor, :math:`\\varepsilon`,
  :math:`\\kappa`, neighbour weights) is set up with
  :class:`.RelativeDifferencePrior` and STIR's units converted,
- how to write preconditioned SVRG with view subsets for real data,
- how close a few epochs get to the converged MAP solution.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_07_petric_00_petric_data.py` (reading the data,
units), :ref:`sphx_glr_auto_examples_07_petric_01_petric_osem.py` (subsets)
and :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py` (SVRG
and its preconditioner).

.. note::

    This example needs a PETRIC data set and is **not run** when the
    documentation is built; see
    :ref:`sphx_glr_auto_examples_07_petric_00_petric_data.py` for the
    download, the environment variables ``PETRIC_DATA`` and
    ``PETRIC_DATASET`` and the helpers in `utils.py
    <https://github.com/KUL-recon-lab/parallelproj/blob/main/docs/examples/07_petric/utils.py>`_.  It is meant to stay short: a few epochs give an
    image close to the reference; increase ``num_epochs`` to get closer.
    An epoch takes seconds on a GPU and minutes on a CPU.
"""

# %%
# 0. Setup
# --------

import time

import matplotlib.pyplot as plt
import numpy as np
from utils import (
    gaussian_smooth,
    load_petric_data,
    petric_dataset_dir,
    petric_metrics,
    petric_num_subsets,
    subset_models,
)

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

xp, dev = suggest_array_backend_and_device()

# %%
# 1. Settings
# -----------
#
# The number of SVRG epochs (one epoch: one sweep over all subsets; 4--6
# epochs give an image close to the solution, more epochs get closer), the
# step sizes :math:`\alpha_t = \alpha_0 / (1 + \eta\, t)` (slowly decreasing
# with the update number :math:`t`) and the FWHM of the Gaussian filter
# applied to the OSEM start image (removes its noise).

num_epochs = 5
alpha0 = 1.0
eta = 0.01
init_filter_fwhm_mm = 6.0

# %%
# 2. Data, subsets and sensitivity
# --------------------------------
#
# As in :ref:`sphx_glr_auto_examples_07_petric_01_petric_osem.py`: subset
# models :math:`A_k x = m_k \odot (P_k x)` with prompts :math:`y_k` and
# contamination :math:`s_k = m_k \odot a_k`.

data = load_petric_data(petric_dataset_dir(), xp, dev)
num_subsets = petric_num_subsets(data)
A_k, y_k, s_k = subset_models(data, num_subsets)
print(f"{data.name}: {data.projector.lor_descriptor.num_views} views -> {num_subsets} subsets")

fov = data.fov_mask()
S = sum(Ak.adjoint(xp.ones(Ak.out_shape, dtype=xp.float32, device=dev)) for Ak in A_k)  # A^T 1

# %%
# 3. The objective
# ----------------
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
# image (``PETRICData.rdp_parameters``).  (Checked against STIR: same value
# and gradient.)

beta, eps = data.rdp_parameters()
neighbours = NeighbourDifference(
    data.image_geometry.shape, "full", voxel_size=data.voxel_size, distance_weighting="inverse"
)
prior = RelativeDifferencePrior(
    data.image_geometry.shape, eps=eps, gamma=2.0, beta=beta, diff_op=neighbours, kappa=data.kappa
)
print(f"beta {beta:.4g} (penalisation factor {data.penalisation_factor:.4g}), eps {eps:.4g}")


# The data term :math:`D(x) = \sum_k D_k(x)`, :math:`D_k(x) = f_k(A_k x +
# s_k)`, with :math:`f_k` a :class:`.NegPoissonLogL` in its default ("safe")
# mode: finite also in bins
# with :math:`\bar y = 0` (e.g. :math:`m = 0` in the gaps between
# detectors), with one global :math:`\varepsilon` for all subsets.

eps_d = 1e-6 * float(xp.mean(data.prompts))
f_k = [NegPoissonLogL(y, eps=eps_d) for y in y_k]  # f_k(ybar_k)


def subset_data_gradient(k: int, x):
    """gradient of the data term of subset k, A_k^T grad D_k(A_k x + s_k), and its value"""
    ybar = A_k[k](x) + s_k[k]
    return A_k[k].adjoint(f_k[k].gradient(ybar)), f_k[k](ybar)


# %%
# 4. Preconditioned SVRG
# ----------------------
#
# The gradient of the objective is :math:`\nabla \Phi(x) = \sum_k \nabla
# D_k(x) + \beta \nabla R(x)` with the subset gradients :math:`\nabla D_k(x)
# = A_k^T \nabla f_k(A_k x + s_k)`.  At the start of every second epoch,
# SVRG computes and stores all :math:`\nabla D_k` at an **anchor**
# :math:`\tilde x` (one data pass) and takes a full gradient step; the other
# updates use the variance-reduced gradient
#
# .. math::
#
#     g = \sum_j \nabla D_j(\tilde x)
#     + n_s \bigl(\nabla D_k(x) - \nabla D_k(\tilde x)\bigr)
#     + \beta \nabla R(x), \qquad
#     x \leftarrow [x - \alpha_t\, p \odot g]_+ ,
#
# with the subsets in random order and the diagonal preconditioner
# :math:`p = \tilde x / (S + c(\tilde x) \tilde x)`
# (:func:`.diagonal_em_preconditioner`: EM preconditioner plus the
# separable majorizer curvature :math:`c` of the prior), updated at every
# anchor.  The prior costs no projections and enters with its exact
# gradient (the prior terms of the variance reduction cancel).  The
# objective is recorded at the anchors (the data term comes for free with
# the gradients).

x = xp.where(fov, gaussian_smooth(data.osem, init_filter_fwhm_mm, data.voxel_size), 0.0)
x = xp.clip(x, 0, None)
rng = np.random.default_rng(1)

history = {"epoch": [0], "metrics": [petric_metrics(data, x)], "objective": []}
update = 0  # update number t of the step size
t0 = time.time()
for epoch in range(num_epochs):
    if epoch % 2 == 0:  # anchor: all subset gradients at the current image
        grad_anchor, data_terms = zip(*(subset_data_gradient(k, x) for k in range(num_subsets)))
        history["objective"].append((epoch, sum(data_terms) + float(prior(x))))
        grad_data_anchor = sum(grad_anchor)
        p = diagonal_em_preconditioner(x, S, prior, mask=fov)
        x = xp.clip(x - alpha0 / (1 + eta * update) * p * (grad_data_anchor + prior.gradient(x)), 0, None)
        update += 1
    for k in rng.permutation(num_subsets):
        grad, _ = subset_data_gradient(k, x)
        g = grad_data_anchor + num_subsets * (grad - grad_anchor[k]) + prior.gradient(x)
        x = xp.clip(x - alpha0 / (1 + eta * update) * p * g, 0, None)
        update += 1
    history["epoch"].append(epoch + 1)
    history["metrics"].append(petric_metrics(data, x))
    print(f"epoch {epoch + 1}/{num_epochs} ({time.time() - t0:.0f} s): {history['metrics'][-1]}")

# %%
# 5. Results
# ----------
#
# The start image (smoothed OSEM), the SVRG image and the reference image
# of the challenge, in STIR units, and the difference to the reference.
# The slices go through the hottest voxel of the reference image.

g = data.image_geometry
ext = [n * v for n, v in zip(g.shape, g.voxel_size)]
x_init = xp.where(fov, gaussian_smooth(data.osem, init_filter_fwhm_mm, data.voxel_size), 0.0)
images = {
    "start: smoothed OSEM": data.to_stir_units(x_init),
    f"SVRG, {num_epochs} epochs": data.to_stir_units(x),
}
if data.reference is not None:
    images["reference (PETRIC)"] = data.to_stir_units(data.reference)
    hot = images["reference (PETRIC)"]
else:
    hot = images[f"SVRG, {num_epochs} epochs"]
ix, iy, iz = np.unravel_index(np.argmax(hot), hot.shape)
vmax = 1.2 * float(np.percentile(hot, 99.9))

ncol = len(images) + (data.reference is not None)
fig, ax = plt.subplots(2, ncol, figsize=(3.6 * ncol, 7), layout="constrained")
panels = [(t, im, {"cmap": "Greys", "vmin": 0, "vmax": vmax}) for t, im in images.items()]
if data.reference is not None:
    diff = images[f"SVRG, {num_epochs} epochs"] - images["reference (PETRIC)"]
    panels.append(("SVRG - reference", diff, {"cmap": "seismic", "vmin": -0.2 * vmax, "vmax": 0.2 * vmax}))
for i, (title, im, kw) in enumerate(panels):
    ax[0, i].imshow(im[:, ::-1, iz].T, origin="lower", extent=(0, ext[0], 0, ext[1]), **kw)
    ax[1, i].imshow(im[:, iy, :].T, origin="lower", extent=(0, ext[0], 0, ext[2]), **kw)
    ax[0, i].set_title(title, fontsize="medium")
for a in ax.ravel():
    a.set_xticks([])
    a.set_yticks([])
fig.show()

# %%
# A profile along x through the hottest voxel.

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
xmm = g.gantry_origin[0] + g.voxel_size[0] * np.arange(g.shape[0])
for (title, im), col in zip(images.items(), EXAMPLE_COLORS[2:]):
    ax.plot(xmm, im[:, iy, iz], label=title, color=col)
ax.set_xlabel("x [mm]")
ax.set_ylabel("activity (STIR units)")
ax.legend(fontsize="small")
ax.grid(alpha=0.3)
fig.show()

# %%
# 6. Convergence
# --------------
#
# The PETRIC metrics after every epoch (relative to the mean of the
# reference in the background; the dashed lines are the thresholds of the
# challenge: an algorithm "converged" when all metrics stay below them) and
# the objective at the anchors.  Data sets without VOIs show the RMSE in
# the object instead.

if data.reference is not None:
    thresholds = {"RMSE_whole_object": 0.01, "RMSE_background": 0.01, "AEM_VOI": 0.005}
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for (name, col) in zip(history["metrics"][0], EXAMPLE_COLORS):
        ax.semilogy(history["epoch"], [m[name] for m in history["metrics"]], "o-", color=col, label=name)
        if name in thresholds:
            ax.axhline(thresholds[name], color=col, ls="--", lw=1)
    ax.set_xlabel("epoch")
    ax.set_ylabel("metric")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.show()

for epoch, obj in history["objective"]:
    print(f"objective at the start of epoch {epoch + 1}: {obj:.10g}")

# %%
# References
# ----------
#
# .. footbibliography::
