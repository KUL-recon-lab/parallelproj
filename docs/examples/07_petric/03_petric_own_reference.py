"""
PETRIC data: our own MAP reference with portable settings
=========================================================

:bdg-primary:`real data` :bdg-secondary:`advanced` :bdg-light:`GPU recommended`

The reference images of the PETRIC challenges are the solutions of a MAP
problem whose settings were chosen per data set: the penalisation factor
(STIR units, very different between data sets) and :math:`\\kappa` (in
PETRIC 1 computed from the unsmoothed OSEM image).  This example computes
**our own reference** with settings that can be transferred between data
sets:

- :math:`\\kappa` from a heavily smoothed OSEM image (as in PETRIC 2), but
  normalised such that :math:`\\beta` is **independent of the units of the
  image and of the number of counts**,
- one :math:`\\beta` for all data sets,

and runs (preconditioned) SVRG long enough to converge.  The result is
written next to the data, with the settings needed to reproduce it.

**You will learn**

- how :math:`\\kappa` and :math:`\\beta` of the RDP interact with the units of
  the image and the count level,
- how to monitor the convergence of a long reconstruction,
- how to write a reconstruction as STIR Interfile image
  (:func:`~parallelproj.io.interfile.write_image`).

**Prerequisites:**
:ref:`sphx_glr_auto_examples_07_petric_02_petric_map_rdp_svrg.py` (the
PETRIC objective and SVRG).

.. note::

    This example needs a PETRIC data set and is **not run** when the
    documentation is built; see
    :ref:`sphx_glr_auto_examples_07_petric_00_petric_data.py` for the
    download and the helpers in `utils.py
    <https://github.com/KUL-recon-lab/parallelproj/blob/main/docs/examples/07_petric/utils.py>`_; set
    ``dataset_dir`` below to the directory of your data set.  Converging
    takes many epochs: minutes on a GPU, hours on a CPU.
"""

# %%
# 0. Setup
# --------

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from utils import (
    gaussian_smooth,
    load_petric_data,
    petric_num_subsets,
    show_images,
    subset_models,
)

from parallelproj._examples_utils import suggest_array_backend_and_device
from parallelproj.functions import (
    NegPoissonLogL,
    RelativeDifferencePrior,
    diagonal_em_preconditioner,
)
from parallelproj.io import interfile
from parallelproj.operators import NeighbourDifference

xp, dev = suggest_array_backend_and_device()

# the directory of the data set -- adapt it to your download
dataset_dir = Path("data") / "Siemens_mMR_NEMA_IQ"
# where to write the reference image and its settings
output_dir = dataset_dir / "parallelproj_reference"

# %%
# 1. Settings
# -----------
#
# :math:`\beta` (unit-free, see section 3: 0.03 corresponds to the
# settings of PETRIC 2; larger values give smoother images), the RDP parameters :math:`\gamma`
# and :math:`\varepsilon` (relative to the maximum of the smoothed OSEM
# image), the FWHM of the filter for :math:`\kappa`, and the number of SVRG
# epochs.  As in
# :ref:`sphx_glr_auto_examples_07_petric_02_petric_map_rdp_svrg.py`, the
# safe step size 1 (a faster, decreasing schedule is commented out; in our
# tests it did not converge reliably over many epochs); the objective and the
# change of the image per epoch show the convergence.

beta = 0.03
gamma = 2.0
eps_rel = 1e-3
kappa_filter_fwhm_mm = 8.0
num_epochs = 40


def step_size(t: int) -> float:
    """step size of update t"""
    return 1.0  # faster at first, but not guaranteed: 3.5 / (1 + 0.01 * t)


# %%
# 2. Data and subsets
# -------------------

data = load_petric_data(dataset_dir, xp, dev)
num_subsets = petric_num_subsets(data)
A_k, y_k, s_k = subset_models(data, num_subsets)
fov = data.fov_mask()
S = sum(Ak.adjoint(xp.ones(Ak.out_shape, dtype=xp.float32, device=dev)) for Ak in A_k)  # A^T 1
eps_d = 1e-6 * float(xp.mean(data.prompts))
f_k = [NegPoissonLogL(y, eps=eps_d) for y in y_k]
print(f"{data.name}: {num_subsets} subsets")

# %%
# 3. :math:`\kappa`: unit-free :math:`\beta`
# ------------------------------------------
#
# The RDP :math:`\beta \sum_{(j,k)} w_{jk} \kappa_j \kappa_k \phi(x_j,
# x_k)` with :math:`\kappa_j^2 \approx` the diagonal of the Fisher
# information (Hessian of the data term) :footcite:p:`Tsai2020`.  PETRIC 2
# uses
#
# .. math::
#
#     \kappa^2 = A^T \frac{A 1}{\bar y(x_s)}, \qquad \bar y(x_s) = A x_s + s,
#
# with the OSEM image smoothed with an 8 mm FWHM Gaussian, :math:`x_s`.  The
# data term is measured in counts; this :math:`\kappa^2` scales like
# counts / activity², the RDP like activity.  The prior term then scales
# with the inverse of the activity units (STIR's units differ between
# scanners and calibrations) and :math:`\beta` has to be re-tuned for
# every data set.  We keep this spatial :math:`\kappa` but multiply it by
# one number, the mean :math:`\bar x_s` of :math:`x_s` in the object
# (:math:`x_s > 10\%` of its maximum):
#
# .. math::
#
#     \kappa^2 = \bar x_s\, A^T \frac{A 1}{\bar y(x_s)} .
#
# Now the prior term is measured in counts, like the data term: the same
# :math:`\beta` gives the same balance between data and prior for any
# activity units and any number of counts (both terms scale with the
# counts).  (A voxel-wise factor :math:`x_s` instead of :math:`\bar x_s`
# would also do this, but makes the prior vanish where :math:`x_s \approx
# 0`; single voxels outside the object then ran away in our tests.)
#
# **Choice of** :math:`\beta`.  Converted to this :math:`\kappa`, the
# PETRIC settings correspond to (median over the object of the ratio of the
# PETRIC :math:`\kappa^2` to ours; this ratio varies by only a few % within
# the object, except for the DMI3):
#
# ============================  ====================  ==============
# data set                      penalisation factor   unit-free beta
# ============================  ====================  ==============
# Siemens mMR NEMA IQ (2025)    5.7e-5                0.022
# NeuroLF Hoffman (2025)        2.9e-4                0.032
# GE DMI3 torso (2024)          0.27                  0.020
# Siemens mMR NEMA IQ (2024)    1.4e-3                0.059
# Mediso NEMA IQ (2024)         1.4e-3                0.0050
# NeuroLF Hoffman (2024)        1.4e-3                0.0018
# ============================  ====================  ==============
#
# The penalisation factors span almost four orders of magnitude, but the
# settings tuned for PETRIC 2 (and the hand-tuned DMI3) agree within a
# factor 1.5 in unit-free :math:`\beta`; the default factor 1/700 of
# PETRIC 1 is too strong for the mMR and much too weak for the NeuroLF and
# Mediso data.  :math:`\beta = 0.03` (section 1) reproduces the PETRIC 2
# settings.

x_s = xp.clip(gaussian_smooth(data.osem, kappa_filter_fwhm_mm, data.voxel_size), 0, None)
fisher = sum(
    Ak.adjoint(Ak(xp.ones_like(x_s)) / xp.where((yb := Ak(x_s) + sk) > 0, yb, 1.0))
    for Ak, sk in zip(A_k, s_k)
)
x_bar = float(xp.mean(x_s[x_s > 0.1 * xp.max(x_s)]))
kappa = xp.sqrt(x_bar * fisher)
eps = eps_rel * float(xp.max(x_s))

neighbours = NeighbourDifference(
    data.image_geometry.shape, "full", voxel_size=data.voxel_size, distance_weighting="inverse"
)
prior = RelativeDifferencePrior(
    data.image_geometry.shape, eps=eps, gamma=gamma, beta=beta, diff_op=neighbours, kappa=kappa
)

# %%
# 4. SVRG
# -------
#
# As in :ref:`sphx_glr_auto_examples_07_petric_02_petric_map_rdp_svrg.py`,
# with the objective :math:`\Phi` at every anchor and the relative change of
# the image per epoch, :math:`\|x_{e} - x_{e-1}\| / \|x_e\|` (in the FOV).


def subset_data_gradient(k: int, x):
    ybar = A_k[k](x) + s_k[k]
    return A_k[k].adjoint(f_k[k].gradient(ybar)), f_k[k](ybar)


x = xp.where(fov, gaussian_smooth(data.osem, 6.0, data.voxel_size), 0.0)
x = xp.clip(x, 0, None)
rng = np.random.default_rng(1)
objective, change = [], []
update = 0
t0 = time.time()
for epoch in range(num_epochs):
    x_prev = x
    if epoch % 2 == 0:
        grad_anchor, data_terms = zip(*(subset_data_gradient(k, x) for k in range(num_subsets)))
        objective.append((epoch, sum(data_terms) + float(prior(x))))
        grad_data_anchor = sum(grad_anchor)
        p = diagonal_em_preconditioner(x, S, prior, mask=fov)
        x = xp.clip(x - step_size(update) * p * (grad_data_anchor + prior.gradient(x)), 0, None)
        update += 1
    for k in rng.permutation(num_subsets):
        grad, _ = subset_data_gradient(k, x)
        g = grad_data_anchor + num_subsets * (grad - grad_anchor[k]) + prior.gradient(x)
        x = xp.clip(x - step_size(update) * p * g, 0, None)
        update += 1
    change.append(float(xp.linalg.vector_norm(x - x_prev)) / float(xp.linalg.vector_norm(x)))
    print(f"epoch {epoch + 1}/{num_epochs} ({time.time() - t0:.0f} s): relative change {change[-1]:.2e}")

# %%
# Convergence: the objective at the anchors relative to its smallest value,
# and the relative change of the image per epoch.

obj = np.array([o for _, o in objective])
fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
ax[0].semilogy([e for e, _ in objective], np.maximum(obj - obj.min(), 1e-3 * (obj[0] - obj.min())), "o-")
ax[0].set_xlabel("epoch")
ax[0].set_title(r"$\Phi - \min \Phi$ (at the anchors)")
ax[1].semilogy(np.arange(1, num_epochs + 1), change, "o-")
ax[1].set_xlabel("epoch")
ax[1].set_title("relative change of the image per epoch")
for a in ax:
    a.grid(True, which="both", alpha=0.3)
fig.show()

# %%
# 5. Comparison with the PETRIC reference
# ---------------------------------------
#
# Our reference, the PETRIC reference (if present) and our :math:`\kappa`,
# in STIR units.

images = {"OSEM image (STIR)": data.to_stir_units(data.osem)}
if data.reference is not None:
    images["PETRIC reference"] = data.to_stir_units(data.reference)
images[f"our reference, beta {beta:g}"] = data.to_stir_units(x)
fig, _ = show_images(images, data.image_geometry)
fig.show()

# %%
# 6. Save
# -------
#
# The reference image and :math:`\kappa` as STIR Interfile images, in STIR
# units (image times :math:`\Delta x`), and the settings.  For STIR's RDP
# (neighbour weights :math:`\Delta x / d` instead of :math:`d_0 / d`, see
# :ref:`sphx_glr_auto_examples_07_petric_02_petric_map_rdp_svrg.py`), the
# same objective needs ``kappa_stir.hv`` (:math:`\kappa / \sqrt{\Delta x}`),
# the penalisation factor :math:`\beta d_0 / \Delta x` and
# :math:`\varepsilon \Delta x`.

output_dir.mkdir(parents=True, exist_ok=True)
dx, d0 = data.stir_scale, min(data.voxel_size)
interfile.write_image(output_dir / "reference_image.hv", x * dx, data.image_geometry)
interfile.write_image(output_dir / "kappa_stir.hv", kappa / dx**0.5, data.image_geometry)
settings = {
    "beta": beta,
    "gamma": gamma,
    "eps": eps,
    "kappa": f"sqrt(mean(x_s) * A^T (A 1 / (A x_s + s))), x_s = OSEM smoothed {kappa_filter_fwhm_mm} mm FWHM",
    "stir_penalisation_factor": beta * d0 / dx,
    "stir_epsilon": eps * dx,
    "num_epochs": num_epochs,
    "num_subsets": num_subsets,
    "final_relative_change": change[-1],
}
(output_dir / "settings.json").write_text(json.dumps(settings, indent=2))
print(f"wrote {output_dir}")

# %%
# References
# ----------
#
# .. footbibliography::
