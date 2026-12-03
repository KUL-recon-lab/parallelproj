"""
PETRIC data: early-stopped, post-smoothed OSEM
==============================================

:bdg-primary:`real data` :bdg-secondary:`intermediate` :bdg-light:`GPU recommended`

The clinical standard reconstruction of real data: a few epochs of
**OSEM** :footcite:p:`Hudson1994` from a uniform image, stopped early and
smoothed with a Gaussian filter.  This example reconstructs a data set of
the `PETRIC <https://github.com/SyneRBI/PETRIC>`_ challenges with
parallelproj and compares the result with the OSEM image provided with the
data (reconstructed with STIR) and with the reference image of the
challenge (the solution of a MAP problem with the relative difference
prior, see
:ref:`sphx_glr_auto_examples_07_petric_02_petric_map_rdp_svrg.py`).

**You will learn**

- how to reconstruct real (non-TOF or TOF) data with the forward model
  :math:`\\bar y = m \\odot (A x + a)` and view subsets,
- how to choose the number of subsets from the number of views,
- how to compare a parallelproj image with a STIR image (units).

**Prerequisites:**
:ref:`sphx_glr_auto_examples_07_petric_00_petric_data.py` (reading the data,
units) and
:ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem.py` (MLEM and
OSEM).

.. note::

    This example needs a PETRIC data set and is **not run** when the
    documentation is built; see
    :ref:`sphx_glr_auto_examples_07_petric_00_petric_data.py` for the
    download, the environment variables ``PETRIC_DATA`` and
    ``PETRIC_DATASET`` and the helpers in `utils.py
    <https://github.com/KUL-recon-lab/parallelproj/blob/main/docs/examples/07_petric/utils.py>`_.  An epoch takes seconds on a GPU and minutes on a
    CPU (depending on the data set).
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

from parallelproj import to_numpy_array
from parallelproj._examples_utils import suggest_array_backend_and_device
from parallelproj.functions import NegPoissonLogL

xp, dev = suggest_array_backend_and_device()

# %%
# 1. Settings
# -----------
#
# The number of OSEM epochs (sweeps over all subsets) and the FWHM of the
# Gaussian post-filter.  Early stopping and post-smoothing both control the
# noise; a few epochs with many subsets are typical for clinical data.

num_epochs = 3
post_filter_fwhm_mm = 5.0

# %%
# 2. Data and subsets
# -------------------
#
# The views are distributed over the subsets (views :math:`k, k + n_s,
# \dots`).  The number of subsets :math:`n_s` is the divisor of the number
# of views closest to "16 unmashed views per subset" (40 for strongly
# mashed views) -- the rule of the winning submission of PETRIC 2.  Every
# subset model :math:`A_k x = m_k \odot (P_k x)` (``utils.subset_models``)
# projects only the views of the subset; :math:`s_k = m_k \odot a_k` is the
# contamination of the subset.

data = load_petric_data(petric_dataset_dir(), xp, dev)
num_subsets = petric_num_subsets(data)
A_k, y_k, s_k = subset_models(data, num_subsets)
print(f"{data.name}: {data.projector.lor_descriptor.num_views} views -> {num_subsets} subsets")

fov = data.fov_mask()
S_k = [Ak.adjoint(xp.ones(Ak.out_shape, dtype=xp.float32, device=dev)) for Ak in A_k]  # subset sensitivities

# %%
# 3. OSEM
# -------
#
# .. math::
#
#     x \leftarrow \frac{x}{A_k^T 1} \odot A_k^T \frac{y_k}{A_k x + s_k}
#     = x - \frac{x}{A_k^T 1} \odot \nabla D_k(x)
#
# for :math:`k = 1, \dots, n_s`, inside the FOV, starting from a uniform
# image: an EM-preconditioned gradient step on the negative Poisson
# log-likelihood :math:`D_k(x) = f_k(A_k x + s_k)` of subset :math:`k`,
# :math:`\nabla D_k(x) = A_k^T \nabla f_k(A_k x + s_k)`.  :math:`f_k` is a
# :class:`.NegPoissonLogL` in its default ("safe") mode: it is finite
# also in bins with :math:`\bar y = 0` (e.g. :math:`m = 0` in the gaps
# between detectors), where :math:`y / \bar y` would give ``nan``.  One
# global :math:`\varepsilon` for all subsets.

eps_d = 1e-6 * float(xp.mean(data.prompts))
f_k = [NegPoissonLogL(y, eps=eps_d) for y in y_k]  # f_k(ybar_k)

x = xp.astype(fov, xp.float32)
t0 = time.time()
for epoch in range(num_epochs):
    for k in range(num_subsets):
        grad = A_k[k].adjoint(f_k[k].gradient(A_k[k](x) + s_k[k]))  # grad D_k(x)
        x = xp.where(fov, x - x / xp.where(S_k[k] > 0, S_k[k], 1.0) * grad, 0.0)
    print(f"epoch {epoch + 1}/{num_epochs} ({time.time() - t0:.0f} s)")

x_osem = gaussian_smooth(x, post_filter_fwhm_mm, data.voxel_size)

# %%
# 4. Comparison
# -------------
#
# Our OSEM image (unsmoothed and post-smoothed), the OSEM image of the data
# set (STIR) and the reference image of the challenge, in STIR units
# (``PETRICData.to_stir_units``: parallelproj image times the x voxel
# size), with the same colour scale.  The slice through the hottest voxel of
# the reference image (or of our image without a reference).

images = {
    f"OSEM, {num_epochs} epochs x {num_subsets} subsets": data.to_stir_units(x),
    f"+ {post_filter_fwhm_mm:g} mm FWHM post-filter": data.to_stir_units(x_osem),
    "OSEM image of the data set (STIR)": data.to_stir_units(data.osem),
}
if data.reference is not None:
    images["reference image (PETRIC)"] = data.to_stir_units(data.reference)

hot = to_numpy_array(data.reference if data.reference is not None else x_osem)
ix, iy, iz = np.unravel_index(np.argmax(hot), hot.shape)
vmax = 1.2 * float(np.percentile(list(images.values())[-1], 99.9))

fig, ax = plt.subplots(2, len(images), figsize=(3.6 * len(images), 7), layout="constrained")
g = data.image_geometry
ext = [n * v for n, v in zip(g.shape, g.voxel_size)]
for i, (title, im) in enumerate(images.items()):
    ax[0, i].imshow(im[:, ::-1, iz].T, cmap="Greys", vmin=0, vmax=vmax, origin="lower", extent=(0, ext[0], 0, ext[1]))
    ax[1, i].imshow(im[:, iy, :].T, cmap="Greys", vmin=0, vmax=vmax, origin="lower", extent=(0, ext[0], 0, ext[2]))
    ax[0, i].set_title(title, fontsize="medium")
for a in ax.ravel():
    a.set_xticks([])
    a.set_yticks([])
fig.show()

# %%
# A profile along x through the hottest voxel.

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
xmm = g.gantry_origin[0] + g.voxel_size[0] * np.arange(g.shape[0])
for title, im in images.items():
    ax.plot(xmm, im[:, iy, iz], label=title)
ax.set_xlabel("x [mm]")
ax.set_ylabel("activity (STIR units)")
ax.legend(fontsize="small")
ax.grid(alpha=0.3)
fig.show()

# %%
# The PETRIC metrics w.r.t. the reference image (if present).  OSEM does
# not solve the MAP problem of the reference, so the differences are large:
# :ref:`sphx_glr_auto_examples_07_petric_02_petric_map_rdp_svrg.py` solves
# that problem, starting from an OSEM image.

if data.reference is not None:
    for title, im in [("OSEM", x), ("OSEM + post-filter", x_osem), ("OSEM image of the data set", data.osem)]:
        metrics = petric_metrics(data, im)
        print(f"{title:28s}: " + ", ".join(f"{k} {v:.4f}" for k, v in metrics.items()))

# %%
# References
# ----------
#
# .. footbibliography::
