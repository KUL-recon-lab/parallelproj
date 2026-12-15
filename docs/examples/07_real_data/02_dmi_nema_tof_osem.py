"""
GE Discovery MI: TOF OSEM of a NEMA image quality phantom
=========================================================

:bdg-primary:`real data` :bdg-secondary:`intermediate` :bdg-light:`GPU with 32 GB or CPU`

TOF OSEM reconstruction of a 2 h acquisition (:math:`2 \\cdot 10^9` prompts)
of the NEMA image quality phantom on a GE Discovery MI 4-ring PET/CT.  The
TOF emission sinogram and all correction sinograms (normalisation, dead time,
attenuation, randoms, TOF scatter) were created with the vendor's research
toolbox and are available on Zenodo
(`doi:10.5281/zenodo.24021775 <https://doi.org/10.5281/zenodo.24021775>`_,
CC BY 4.0).  parallelproj ships the LOR geometry and the TOF parameters of
this scanner type (:func:`.get_lor_descriptor_G2`,
:func:`.get_tof_parameters_G2`), so that the sinograms can be reconstructed
directly.

The forward model is

.. math::

    \\bar y(x) = m \\odot P\\, G\\, x + s ,

with the image-based Gaussian resolution model :math:`G`, the TOF projector
:math:`P`, the multiplicative corrections :math:`m` (attenuation and dead
time over normalisation) and the contamination :math:`s` (TOF scatter plus
randoms).

**You will learn**

- how to set up the sinogram projector of a real TOF scanner,
- how the vendor's correction sinograms enter the forward model,
- how to run OSEM on real TOF sinogram data,
- how to check the forward model by comparing its expectation with the
  measured prompts.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem.py` (MLEM and
OSEM with simulated data).

.. note::

    This example needs the data and is **not run** when the documentation is
    built.  Download ``acq1.zip`` (27 GB) from the `Zenodo record
    <https://zenodo.org/records/24021775>`_, unpack it, and set ``data_dir``
    below to the unpacked folder ``acq1`` (or the environment variable
    ``PARALLELPROJ_DMI_DATADIR``).  Only its subfolder
    ``ge_correction_sinograms`` (19 GB) is used.

    The TOF sinograms are big (:math:`4.1 \\cdot 10^9` bins): the example
    needs about 25 GB of memory and runs on a GPU with at least 32 GB,
    otherwise on the CPU (slow).  It needs ``h5py`` and ``torch``.  The
    first run converts the vendor's files to ``.npy`` files in that subfolder
    (about 21 GB), which are much faster to read in later runs.
"""

# %%
# 0. Setup
# --------

import os
from copy import copy
from pathlib import Path

import array_api_compat.torch as xp
import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io import loadmat

import parallelproj.functions
import parallelproj.operators
import parallelproj.pet_lors
import parallelproj.projectors
import parallelproj.tof
from parallelproj import Array, to_numpy_array
from parallelproj._examples_utils import show_vol_cuts

# the unpacked acq1.zip: the environment variable PARALLELPROJ_DMI_DATADIR if
# it is set, otherwise the default below (adapt it to your download)
data_dir = Path(os.environ.get("PARALLELPROJ_DMI_DATADIR", "data/acq1"))

# the emission and correction sinograms
sino_dir = data_dir / "ge_correction_sinograms"
if not (sino_dir / "tofPrompts_f1b1.mat").exists():
    raise FileNotFoundError(
        f"no sinograms in '{sino_dir}'.  Download and unpack acq1.zip from "
        "https://zenodo.org/records/24021775 and set data_dir (or the environment "
        "variable PARALLELPROJ_DMI_DATADIR) to the unpacked folder acq1."
    )

# GPU if it has enough memory for the TOF sinograms, otherwise CPU
if torch.cuda.is_available() and torch.cuda.mem_get_info()[1] >= 32e9:
    dev = "cuda"
else:
    dev = "cpu"
print(f"using device: {dev}")

# %%
# 1. Settings
# -----------

img_shape = (200, 200, 71)
voxel_size = (2.0, 2.0, 2.78)  # mm

num_epochs = 4
num_subsets = 34

fwhm_mm = 4.0  # FWHM of the image-based Gaussian resolution model

# %%
# 2. Scanner and projector
# ------------------------
#
# The LOR descriptor "G2" describes the sinograms of the Discovery MI with
# 4 axial units (36 rings, 34 detector modules, 1261 planes).  The sinogram
# axes are (radial bin, view, plane, TOF bin).

lor_desc = parallelproj.pet_lors.get_lor_descriptor_G2(xp, dev)
proj = parallelproj.projectors.RegularPolygonPETProjector(lor_desc, img_shape, voxel_size)
proj.tof_parameters = parallelproj.tof.get_tof_parameters_G2()
print(f"TOF sinogram shape {proj.out_shape}")

# %%
# 3. Reading the data
# -------------------
#
# The vendor's toolbox stores the sinograms as MATLAB files: the smaller
# ones in the old format (read with :func:`scipy.io.loadmat`, radial and
# view axis swapped), the big TOF sinograms as HDF5 files (read with
# ``h5py``).  All sinograms are converted to the axis order of the projector
# and cached as ``.npy`` files.


def load_mat_sinogram(name: str) -> Array:
    """non-TOF sinogram of an (old format) MATLAB file, axes (radial, view, plane)"""
    print(f"reading {name}")
    sino = np.ascontiguousarray(np.swapaxes(loadmat(sino_dir / name)["data"], 1, 2))
    return xp.asarray(sino, device=dev)


# %%
# **TOF prompts**, stored view by view.

prompts_cache = sino_dir / "tofPrompts_f1b1.npy"

if prompts_cache.exists():
    prompts_np = np.load(prompts_cache)
else:
    print("reading tofPrompts_f1b1.mat")
    prompts_np = np.zeros(proj.out_shape, dtype=np.int8)
    with h5py.File(sino_dir / "tofPrompts_f1b1.mat", "r") as f:
        for i in range(lor_desc.num_views):
            prompts_np[:, i, :, :] = f[f"view{i + 1}"][:].T
    np.save(prompts_cache, prompts_np)

prompts = xp.asarray(prompts_np, device=dev)
del prompts_np
print(f"{float(xp.sum(prompts, dtype=xp.float64)):.3g} prompts")

# %%
# **Multiplicative corrections** :math:`m`: attenuation factors times dead
# time correction over normalisation (non-TOF sinograms).

mult_cache = sino_dir / "mult_corrections.npy"

if mult_cache.exists():
    mult_corrections = xp.asarray(np.load(mult_cache), device=dev)
else:
    dead_time = load_mat_sinogram("dtPuc_f1b1.mat")
    norm = load_mat_sinogram("norm.mat")
    att_factors = load_mat_sinogram("acf_f1b1.mat")
    mult_corrections = att_factors * dead_time / norm
    np.save(mult_cache, to_numpy_array(mult_corrections))
    del dead_time, norm, att_factors

# %%
# **Contamination** :math:`s`: the TOF scatter estimate plus the randoms,
# which are distributed uniformly over the TOF bins.

contam_cache = sino_dir / "contaminations_tof.npy"

if contam_cache.exists():
    contamination = xp.asarray(np.load(contam_cache), device=dev)
else:
    randoms = load_mat_sinogram("randoms_f1b1.mat") / proj.tof_parameters.num_tofbins
    print("reading tofScatter_f1b1.mat")
    with h5py.File(sino_dir / "tofScatter_f1b1.mat", "r") as f:
        contamination = xp.asarray(
            np.moveaxis(f["data"], [0, 1, 2, 3], [1, 3, 2, 0]),
            device=dev,
            dtype=xp.float32,
        )
    contamination += xp.expand_dims(randoms, axis=-1)
    np.save(contam_cache, to_numpy_array(contamination))
    del randoms

# %%
# 4. Subset forward models
# ------------------------
#
# The views are distributed over the subsets.  Every subset operator chains
# the resolution model, a copy of the projector restricted to the views of
# the subset, and the multiplicative corrections of these views.

res_model = parallelproj.operators.GaussianFilterOperator(
    proj.in_shape,
    sigma=[fwhm_mm / (2.355 * float(vs)) for vs in proj.voxel_size],
)

subset_views, subset_slices = lor_desc.get_distributed_views_and_slices(
    num_subsets, len(proj.out_shape)
)
_, subset_slices_non_tof = lor_desc.get_distributed_views_and_slices(num_subsets, 3)

# the copies of the projector should not share cached LOR endpoints
proj.clear_cached_lor_endpoints()

subset_ops = []
for k in range(num_subsets):
    subset_proj = copy(proj)
    subset_proj.views = subset_views[k]
    mult_op = parallelproj.operators.ElementwiseMultiplicationOperator(
        xp.broadcast_to(
            xp.expand_dims(mult_corrections[subset_slices_non_tof[k]], axis=-1),
            subset_proj.out_shape,
        )
    )
    subset_ops.append(
        parallelproj.operators.CompositeLinearOperator((mult_op, subset_proj, res_model))
    )

# %%
# 5. Subset sensitivity images
# ----------------------------
#
# :math:`S_k = A_k^T 1` for every subset operator
# :math:`A_k = m_k \odot P_k G`.

print("calculating the subset sensitivity images")
subset_sens = xp.zeros((num_subsets,) + img_shape, dtype=xp.float32, device=dev)
for k, op in enumerate(subset_ops):
    subset_sens[k] = op.adjoint(xp.ones(op.out_shape, dtype=xp.float32, device=dev))

# %%
# 6. OSEM
# -------
#
# With the negative Poisson log-likelihood :math:`D_k(x)` of subset
# :math:`k` (:class:`.NegPoissonLogL` of the prompts :math:`y_k`, as a
# function of the expectation :math:`A_k x + s_k`), the OSEM update is a
# preconditioned gradient step, restricted to the cylindrical field of view
# of the scanner:
#
# .. math::
#
#     x^+ = x - \frac{x}{S_k} \nabla D_k(x) .
#
# The randoms are positive in every bin, and so is the expectation: the
# exact log-likelihood can be used (``exact=True``).  The subset objectives
# are created on the fly: :class:`.NegPoissonLogL` stores its data as
# floating point numbers, which for all subsets at once would need 20 GB
# more memory than the 8-bit prompts.

fov = proj.fov_mask()
x = xp.astype(fov, xp.float32)
x_epochs = np.zeros((num_epochs,) + img_shape, dtype=np.float32)

for i in range(num_epochs):
    for k, sl in enumerate(subset_slices):
        print(f"OSEM epoch {i + 1} / {num_epochs}, subset {k + 1:02} / {num_subsets}", end="\r")
        subset_objective = parallelproj.functions.C2AffineObjective(
            parallelproj.functions.NegPoissonLogL(prompts[sl], exact=True),
            subset_ops[k],
            contamination[sl],
        )
        step = xp.where(fov & (subset_sens[k] > 0), x / subset_sens[k], 0.0)
        x = xp.clip(x - step * subset_objective.gradient(x), 0, None)
    x_epochs[i] = to_numpy_array(x)
print()

# %%
# 7. Result
# ---------
#
# Cuts through the image after every epoch (first slider: epoch).  In the
# interactive viewer, the text box "FWHM" applies an isotropic Gaussian post
# filter with the given FWHM in mm (0: no filter).  The image units are
# arbitrary: the calibration factor of the scanner is not applied.

fig, _, _ = show_vol_cuts(
    x_epochs,
    voxel_size=voxel_size,
    axis_labels=("epoch", "x0", "x1", "x2"),
    vmin=0,
    vmax=4.5,
    post_filter=True,
)

# %%
# 8. Data against model
# ---------------------
#
# Errors of the forward model (normalisation, attenuation, scatter, randoms)
# show up as structure in the difference between the prompts :math:`y` and
# the expectation :math:`\bar y = A x + s` of the reconstructed image.  A
# single TOF bin has too few counts for that, so we look at sums: over the
# views of the first subset, for the central TOF bin (top) and for the sum
# over all TOF bins (bottom, the non-TOF data).
#
# - Left: prompts and expectation of the first view of the subset, summed
#   over the planes of segment 0 (direct and adjacent cross planes), against
#   the radial bin.
# - Middle: their relative difference.
# - Right: the difference summed over the views in units of its noise,
#   :math:`(\sum y - \sum \bar y) / \sqrt{\sum \bar y}`, for every radial
#   bin and plane.  For a correct model this is noise with standard
#   deviation 1; structure and values well above 3 are not noise.
#
# See :ref:`sphx_glr_auto_examples_07_real_data_00_petric_data.py` for typical
# patterns of the residuals and their causes.

sl = subset_slices[0]
y_sub = xp.astype(prompts[sl], xp.float32)
ybar_sub = subset_ops[0](x) + contamination[sl]

i_tof = proj.tof_parameters.num_tofbins // 2
comparisons = {
    "central TOF bin": (y_sub[..., i_tof], ybar_sub[..., i_tof]),
    "sum over the TOF bins": (xp.sum(y_sub, axis=-1), xp.sum(ybar_sub, axis=-1)),
}

segment_0 = lor_desc.plane_segment == 0

fig2, ax = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
for row, (label, sinos) in enumerate(comparisons.items()):
    # sum over the views of the subset: (radial bin, plane)
    y_rp, ybar_rp = [to_numpy_array(xp.sum(s, axis=1)).astype(np.float64) for s in sinos]
    # first view, sum over the planes of segment 0: (radial bin,)
    y_r, ybar_r = [
        to_numpy_array(xp.sum(s[:, 0, :][:, segment_0], axis=1)).astype(np.float64)
        for s in sinos
    ]

    ax[row, 0].plot(y_r, label="prompts")
    ax[row, 0].plot(ybar_r, "--", label="expectation")
    ax[row, 0].set_ylabel("counts")
    ax[row, 0].set_title(f"{label}: first view, sum over segment 0")
    ax[row, 0].legend()

    ax[row, 1].plot(100 * (y_r - ybar_r) / ybar_r)
    ax[row, 1].axhline(0, color="k", lw=0.5)
    ax[row, 1].set_ylabel("(prompts - expectation) / expectation (%)")
    ax[row, 1].set_title(f"{label}: relative difference")

    im = ax[row, 2].imshow(
        ((y_rp - ybar_rp) / np.sqrt(ybar_rp)).T,
        aspect="auto",
        cmap="seismic",
        vmin=-4,
        vmax=4,
        interpolation="none",
    )
    ax[row, 2].set_ylabel("plane")
    ax[row, 2].set_title(f"{label}: difference / noise std, sum over views")
    fig2.colorbar(im, ax=ax[row, 2])
    for a in ax[row]:
        a.set_xlabel("radial bin")
        a.grid(ls=":")
    ax[row, 2].grid(False)

plt.show()
