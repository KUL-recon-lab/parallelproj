"""
PETRIC data: our own MAP reference with portable settings
=========================================================

:bdg-primary:`real data` :bdg-secondary:`advanced` :bdg-light:`GPU recommended`

The reference images of the PETRIC challenges are the solutions of a MAP
problem whose settings were chosen per data set: the penalisation factor
(STIR units, very different between data sets) and :math:`\\kappa`.  This
example computes **our own reference** with settings that can be transferred
between data sets:

- three choices of the spatially variant weights :math:`\\kappa` of the RDP
  (none, PETRIC's, and one for uniform resolution), all normalised such that
  :math:`\\beta` is **independent of the units of the image and of the number
  of counts**,
- :math:`\\beta` **chosen automatically** for a target resolution of the
  local impulse response of the MAP solution :footcite:p:`Fessler1996`,
- a solver that converges far: L-BFGS-B :footcite:p:`Byrd1995`,
  preconditioned with the diagonal EM preconditioner.

The result is written next to the data; the file names contain the settings.

**You will learn**

- what :math:`\\kappa` does, and how :math:`\\kappa` and :math:`\\beta` interact
  with the units of the image and the count level,
- how to predict the resolution of a MAP reconstruction before computing it,
  and how to choose :math:`\\beta` with it,
- how to run SciPy's L-BFGS-B with a diagonal preconditioner and a
  non-negativity constraint,
- how to write a reconstruction as STIR Interfile image
  (:func:`~parallelproj.io.interfile.write_image`).

**Prerequisites:**
:ref:`sphx_glr_auto_examples_07_petric_02_petric_map_rdp_svrg.py` (the
PETRIC objective) and :ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py`
(preconditioned L-BFGS-B).

.. note::

    This example needs a PETRIC data set and is **not run** when the
    documentation is built; see
    :ref:`sphx_glr_auto_examples_07_petric_00_petric_data.py` for the
    download and the helpers in `utils.py
    <https://github.com/KUL-recon-lab/parallelproj/blob/main/docs/examples/07_petric/utils.py>`_; set
    ``dataset_dir`` below to the directory of your data set (or the
    environment variable ``PARALLELPROJ_PETRIC_DATASETDIR``).  Every
    L-BFGS-B evaluation is one full forward and back projection: minutes in
    total on a GPU, hours on a CPU.
"""

# %%
# 0. Setup
# --------

import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from parallelproj import to_numpy_array
from parallelproj._examples_utils import suggest_array_backend_and_device
from parallelproj.functions import (
    NegPoissonLogL,
    RelativeDifferencePrior,
    diagonal_em_preconditioner,
)
from parallelproj.io import interfile
from parallelproj.operators import NeighbourDifference
from scipy.optimize import Bounds, minimize

from utils import (
    beta_for_lir_fwhm,
    gaussian_smooth,
    lir_fwhm,
    lir_spectra,
    load_petric_data,
    petric_num_subsets,
    representative_voxel,
    show_images,
    subset_models,
)

xp, dev = suggest_array_backend_and_device()

# the directory of the data set: the environment variable
# PARALLELPROJ_PETRIC_DATASETDIR if it is set, otherwise the default below
# (adapt it to your download)
dataset_dir = Path(os.environ.get("PARALLELPROJ_PETRIC_DATASETDIR", "data/Siemens_mMR_NEMA_IQ"))
# where to write the reference image and its settings
output_dir = dataset_dir / "parallelproj_reference"

# %%
# 1. Settings
# -----------
#
# - ``kappa_mode``: the spatially variant weights :math:`\kappa` (section 3):
#   ``"none"`` (spatially constant; not recommended, see section 3),
#   ``"fisher"`` (PETRIC's choice) or ``"uniform"`` (default: the same
#   resolution in hot regions as in the background).
# - ``beta``: ``None`` chooses :math:`\beta` such that the local impulse
#   response has the transaxial resolution ``target_fwhm_mm`` (FWHM of the
#   Gaussian with the same MTF50, section 4); or a number (unit-free, see
#   section 3).
# - the RDP parameters :math:`\gamma` and :math:`\varepsilon` (relative to the
#   maximum of the smoothed OSEM image), the FWHM of the filter of the OSEM
#   image that :math:`\kappa` is computed from,
# - the maximum number of L-BFGS-B evaluations (each one full forward and
#   back projection; the run stops earlier when it no longer makes progress)
#   and how often the preconditioner is updated.

kappa_mode = "uniform"
beta = None
target_fwhm_mm = 10.0
gamma = 2.0
eps_rel = 1e-3
kappa_filter_fwhm_mm = 8.0
num_evaluations = 300
restart_every = 20

# %%
# 2. Data and subsets
# -------------------
#
# The subsets only split the projections into manageable pieces; L-BFGS-B
# uses the full objective.

data = load_petric_data(dataset_dir, xp, dev)
num_subsets = petric_num_subsets(data)
A_k, y_k, s_k = subset_models(data, num_subsets)
fov = data.fov_mask()
S = sum(Ak.adjoint(xp.ones(Ak.out_shape, dtype=xp.float32, device=dev)) for Ak in A_k)  # A^T 1
eps_d = 1e-6 * float(xp.mean(data.prompts))
f_k = [NegPoissonLogL(y, eps=eps_d) for y in y_k]

# %%
# 3. :math:`\kappa`: what it does, and a unit-free :math:`\beta`
# ---------------------------------------------------------------
#
# The RDP :math:`\beta \sum_{(j,k)} w_{jk} \kappa_j \kappa_k \phi(x_j,
# x_k)` with :math:`\phi(x_j, x_k) = (x_j - x_k)^2 / (x_j + x_k + \gamma |x_j
# - x_k| + \varepsilon)`.  **What** :math:`\kappa` **is for.**  With a
# spatially constant :math:`\beta`, the resolution of a MAP reconstruction is
# not uniform: it depends on the balance, voxel by voxel, between the
# curvature of the prior and that of the data term (the Fisher information,
# :math:`\approx F = A^T (A 1 / \bar y)`) :footcite:p:`Fessler1996`.  Where
# the data carry little information (low sensitivity at the axial ends of the
# scanner, hot regions: Poisson noise grows with the counts) the prior wins
# and blurs more.  :math:`\kappa_j` rescales the prior locally to restore
# the balance :footcite:p:`Tsai2020`.
#
# **The RDP compensates for the activity by itself.**  Its curvature in a flat
# region is :math:`\propto 1/x` (the denominator), like the Fisher
# information of the Poisson data, :math:`F \approx \text{sensitivity} / x`.
# The prior-to-data ratio is :math:`\propto \kappa^2 / (x F)`: for
# uniform resolution :math:`\kappa^2 \propto x F`, i.e. roughly the
# sensitivity, not :math:`F`.  PETRIC's :math:`\kappa^2 = F` (at the smoothed
# OSEM image :math:`x_s`, 8 mm FWHM) **double-counts the activity**: it
# makes hot regions sharper than the background and cold regions (and the
# empty part of the FOV) much smoother.  We compare three choices, all scaled
# to agree in the object:
#
# ===========  =========================================================  =====================================
# mode         :math:`\kappa^2`                                           effect
# ===========  =========================================================  =====================================
# ``none``     :math:`\overline{x_s F}` (one number)                      hot voxels outside the object
# ``fisher``   :math:`\bar x_s\, F` (PETRIC 2's :math:`\kappa`, scaled)   hot regions sharper, cold smoother
# ``uniform``  :math:`\max(x_s, \bar x_s)\, F`                            uniform resolution in hot regions
# ===========  =========================================================  =====================================
#
# (:math:`\bar x_s`, :math:`\overline{x_s F}`: means over the object,
# :math:`x_s > 10\%` of its maximum.)  The floor of ``uniform`` keeps the
# prior as strong as with ``fisher`` in cold regions and outside the object.
# There it is needed: far from other activity, the RDP of an isolated spike
# grows only linearly with its height, and the OSEM images contain such
# spikes (noise, data outliers).  With a floor of :math:`0.1\, \bar x_s` a
# single voxel at the axial end of the mMR data grew to 60 % of the
# maximum of the image.  For the same reason :math:`\kappa^2` gets a floor of
# 10 % of its median in the object: :math:`F` vanishes with the sensitivity
# (in the corners of the first and last planes), and with it the prior --
# the PETRIC 1 reference of the GE DMI4 has about 200 isolated hot voxels
# there.
#
# **In practice** (PETRIC 1 data, :math:`\beta` = 0.020 for the mMR and
# 0.077 for the DMI4, converged): isolated hot voxels outside the object (> 20 % of the median
# of the object, no neighbour above half their value):
#
# ===========  ===================  ===================
# mode         Siemens mMR NEMA IQ  GE DMI4 NEMA IQ
# ===========  ===================  ===================
# ``none``     1875                 3714
# ``fisher``   0                    0
# ``uniform``  0                    0
# ===========  ===================  ===================
#
# (PETRIC 1 reference of the DMI4: 181.)  Outside the object the data carry
# little information, the constant :math:`\kappa` of ``none`` is far too
# small there, and the RDP of an isolated voxel grows only linearly with its
# height.  ``fisher`` and ``uniform`` differ only in regions hotter than the
# mean: ``uniform`` blurs the hot spheres as much as the background,
# ``fisher`` less.
#
# **Units.**  :math:`F` scales like counts / activity², :math:`x F` like
# counts / activity, as the curvature of the data term relative to the RDP's
# :math:`1/x`.  With the factor :math:`x_s` (or :math:`\bar x_s`) the prior
# term is measured in counts, like the data term: the same :math:`\beta`
# gives the same balance for any activity units and any number of counts.
# Converted to this scale, the PETRIC 2 settings correspond to
# :math:`\beta \approx 0.02 - 0.03` (mode ``fisher``), and the PETRIC 1
# defaults range from 0.002 to 0.06.

x_s = xp.clip(gaussian_smooth(data.osem, kappa_filter_fwhm_mm, data.voxel_size), 0, None)
fisher = sum(
    Ak.adjoint(Ak(xp.ones_like(x_s)) / xp.where((yb := Ak(x_s) + sk) > 0, yb, 1.0))
    for Ak, sk in zip(A_k, s_k)
)
obj = x_s > 0.1 * xp.max(x_s)
x_bar = float(xp.mean(x_s[obj]))
if kappa_mode == "none":
    kappa2 = xp.full(x_s.shape, float(xp.mean((x_s * fisher)[obj])), device=dev)
elif kappa_mode == "fisher":
    kappa2 = x_bar * fisher
elif kappa_mode == "uniform":
    kappa2 = xp.clip(x_s, x_bar, None) * fisher
else:
    raise ValueError(f"unknown kappa_mode {kappa_mode!r}")
# floor: no vanishing prior where the sensitivity vanishes (axial end planes)
kappa2 = xp.clip(kappa2, 0.1 * float(np.median(np.asarray(to_numpy_array(kappa2[obj])))), None)
kappa = xp.sqrt(kappa2)
eps = eps_rel * float(xp.max(x_s))

neighbours = NeighbourDifference(
    data.image_geometry.shape, "full", voxel_size=data.voxel_size, distance_weighting="inverse"
)


def rdp(beta: float) -> RelativeDifferencePrior:
    return RelativeDifferencePrior(
        data.image_geometry.shape, eps=eps, gamma=gamma, beta=beta, diff_op=neighbours, kappa=kappa
    )


# %%
# 4. :math:`\beta` for a target resolution
# ----------------------------------------
#
# The local impulse response (LIR) of the MAP solution at voxel :math:`j`
# is, for a quadratic approximation of the objective,
# :math:`(F + \beta R)^{-1} F e_j` :footcite:p:`Fessler1996`, with the
# Hessians :math:`F` of the data term (Fisher information at :math:`x_s`) and
# :math:`R` of the prior (at a flat image).  Applied to an impulse, both are
# nearly shift-invariant around :math:`j`: one forward and back projection
# and one prior gradient give their kernels, and in Fourier space the LIR is
# :math:`\hat F / (\hat F + \beta \hat R)` for **every** :math:`\beta`.  It
# is the blur that the prior adds to the resolution of the model.
#
# As resolution we use the FWHM of the Gaussian with the **same MTF50**: the
# transfer function drops to 1/2 where data and prior have the same
# curvature, :math:`\hat F = \beta \hat R`.  The FWHM of the LIR itself is
# misleading: the LIR has a sharp peak (the :math:`1/r` singularity of the
# Fisher kernel) on top of wide tails.  Its FWHM grows only slowly with
# :math:`\beta` and underestimates the blur of structures by a factor of 2
# to 3.  On the mMR, :math:`\beta` = 0.02 gives an LIR FWHM of 6.4 mm but an
# MTF50-equivalent FWHM of 14 mm.  On the Vision600 Hoffman phantom, the
# :math:`\beta` for an LIR FWHM of 6 mm gives a grey-to-white-matter ratio
# of 1.15, that of the PETRIC reference smoothed with 16 mm.
#
# The resolution increases with :math:`\beta`, so the :math:`\beta` of a
# target follows from a bisection.  We use a voxel of typical activity near
# the centre of the object (:func:`representative_voxel` in ``utils.py``)
# and the mean of the resolution along x and y (the axial resolution is
# usually much finer).
#
# **In practice** (PETRIC 1 data, ``kappa_mode = "uniform"``, converged):
# :math:`\beta`, and in brackets the isolated hot voxels outside the object
# (as in section 3):
#
# ===========  ================  ===============  ==================
# target       Siemens mMR NEMA  GE DMI4 NEMA     Siemens Vision600
#                                                 Hoffman
# ===========  ================  ===============  ==================
# 8 mm         0.0021 (129)      0.014 (77)       0.050 (0)
# 10 mm        0.0057 (0)        0.029 (8)        0.100 (0)
# 12 mm        0.012 (0)         0.051 (2)        0.175 (0)
# ===========  ================  ===============  ==================
#
# At 8 mm the prior is too weak for the count level of the mMR and DMI4
# data: the background becomes noisy, and single voxels inside and outside
# the object run away (a single high voxel costs the RDP only about linearly
# in its height).  10 mm is the default.

voxel = representative_voxel(x_s)
F_hat, R_hat = lir_spectra(A_k, s_k, x_s, rdp(1.0), voxel)
if beta is None:
    beta = beta_for_lir_fwhm(F_hat, R_hat, data.voxel_size, target_fwhm_mm)
fwhm = lir_fwhm(F_hat, R_hat, beta, data.voxel_size)
print(f"{data.name}: kappa {kappa_mode}, beta {beta:.4g}, LIR resolution (x, y, z) at {voxel}: {np.round(fwhm, 2)} mm")

betas = np.logspace(np.log10(beta) - 1.5, np.log10(beta) + 1.5, 13)
fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
ax.semilogx(betas, [lir_fwhm(F_hat, R_hat, b, data.voxel_size)[:2].mean() for b in betas], "o-")
ax.axvline(beta, color="k", ls=":")
ax.set_xlabel(r"$\beta$")
ax.set_ylabel("transaxial resolution of the LIR (mm)")
ax.grid(True, which="both", alpha=0.3)
fig.show()

prior = rdp(beta)

# %%
# 5. Preconditioned L-BFGS-B
# --------------------------
#
# As in :ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py`:
# L-BFGS-B on the scaled variables :math:`x = d \odot u` (in the FOV) with
# :math:`d = \sqrt{p}` and the diagonal EM preconditioner :math:`p` (data term
# and prior curvature), bounds :math:`u \geq 0`.  The scaling is fixed during
# a run of L-BFGS-B; it is restarted every ``restart_every`` evaluations
# with :math:`d` recomputed at the best image so far (the line search can
# take a few evaluations more than requested).  Objective values are
# summed in float64 (the line search compares small differences of large
# numbers).  The projections are computed in float32: once the remaining
# decrease of the objective is below its rounding error, the line search
# fails and nothing improves any more.  We stop when a whole restart does not
# decrease the objective.  On the PETRIC 1 mMR and GE DMI4 data this
# happened after 80 - 100 evaluations, with a relative change of the image
# per iteration of about :math:`10^{-5}` before (4 and 12 minutes on a
# GPU).


def objective_and_gradient(x):
    value = float(prior(x))
    grad = prior.gradient(x)
    for Ak, sk, fk in zip(A_k, s_k, f_k):
        ybar = Ak(x) + sk
        value += float(fk(xp.astype(ybar, xp.float64)))
        grad = grad + Ak.adjoint(fk.gradient(ybar))
    return value, grad


fov_np = np.asarray(to_numpy_array(fov), dtype=bool)
best = [np.inf, None]  # best objective and image so far
history, change = [], []  # objective per evaluation, relative change per iteration


def lbfgsb_run(x_start, num_eval: int) -> None:
    """num_eval evaluations of L-BFGS-B, scaled with the preconditioner at x_start"""
    d = np.asarray(to_numpy_array(diagonal_em_preconditioner(x_start, S, prior, mask=fov)), np.float64)
    d = np.sqrt(d[fov_np])

    def fun(u):
        z = np.zeros(fov_np.shape, dtype=np.float32)
        z[fov_np] = d * u
        x = xp.asarray(z, device=dev)
        f, g = objective_and_gradient(x)
        if f < best[0]:
            best[:] = [f, x]
        history.append(f)
        return f, d * np.asarray(to_numpy_array(g), np.float64)[fov_np]

    u_prev = [np.asarray(to_numpy_array(x_start), np.float64)[fov_np] / d]

    def callback(u):
        change.append(np.linalg.norm(d * (u - u_prev[0])) / np.linalg.norm(d * u))
        u_prev[0] = u.copy()

    options = {"maxiter": num_eval, "maxfun": num_eval, "maxcor": 10, "ftol": 0.0, "gtol": 0.0}
    minimize(fun, u_prev[0].copy(), jac=True, method="L-BFGS-B", bounds=Bounds(0, np.inf),
             callback=callback, options=options)


x0 = xp.clip(xp.where(fov, gaussian_smooth(data.osem, 6.0, data.voxel_size), 0.0), 0, None)
t0 = time.time()
while len(history) < num_evaluations:
    previous_best = best[0]
    lbfgsb_run(x0 if best[1] is None else best[1], min(restart_every, num_evaluations - len(history)))
    print(f"{len(history)}/{num_evaluations} evaluations ({time.time() - t0:.0f} s): objective {best[0]:.8e}")
    if best[0] >= previous_best:
        print("no decrease of the objective in the last restart: converged (float32 precision)")
        break
x = best[1]

# %%
# Convergence: the objective relative to its smallest value (per
# evaluation) and the relative change of the image per L-BFGS-B iteration.

h = np.array(history)
fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
ax[0].semilogy(np.maximum(np.minimum.accumulate(h) - h.min(), 1e-6 * (h[0] - h.min())), "-")
ax[0].set_xlabel("evaluation (forward + back projection)")
ax[0].set_title(r"$\Phi - \min \Phi$ (best so far)")
ax[1].semilogy(change, ".-")
ax[1].set_xlabel("L-BFGS-B iteration")
ax[1].set_title("relative change of the image")
for a in ax:
    a.grid(True, which="both", alpha=0.3)
fig.show()

# %%
# 6. Comparison with the PETRIC reference
# ---------------------------------------
#
# Our reference, the PETRIC reference (if present) and the OSEM image, in STIR
# units.

images = {"OSEM image (STIR)": data.to_stir_units(data.osem)}
if data.reference is not None:
    images["PETRIC reference"] = data.to_stir_units(data.reference)
images[f"ours: kappa {kappa_mode}, beta {beta:.3g}"] = data.to_stir_units(x)
fig, _ = show_images(images, data.image_geometry)
fig.show()

# %%
# 7. Save
# -------
#
# The reference image and :math:`\kappa` as STIR Interfile images, in STIR
# units (image times :math:`\Delta x`), and the settings; the file names
# contain the settings.  For STIR's RDP (neighbour weights :math:`\Delta x /
# d` instead of :math:`d_0 / d`, see
# :ref:`sphx_glr_auto_examples_07_petric_02_petric_map_rdp_svrg.py`), the
# same objective needs the :math:`\kappa` file (:math:`\kappa /
# \sqrt{\Delta x}`), the penalisation factor :math:`\beta d_0 / \Delta x`
# and :math:`\varepsilon \Delta x`.

stem = (
    f"kappa-{kappa_mode}_beta-{beta:.4g}_gamma-{gamma:g}_epsrel-{eps_rel:g}"
    f"_kappafwhm-{kappa_filter_fwhm_mm:g}mm_neval-{len(history)}"
)
output_dir.mkdir(parents=True, exist_ok=True)
dx, d0 = data.stir_scale, min(data.voxel_size)
interfile.write_image(output_dir / f"{stem}_image.hv", x * dx, data.image_geometry)
interfile.write_image(output_dir / f"{stem}_kappa_stir.hv", kappa / dx**0.5, data.image_geometry)
settings = {
    "kappa_mode": kappa_mode,
    "beta": beta,
    "target_fwhm_mm": target_fwhm_mm,
    "lir_fwhm_mm": fwhm.tolist(),
    "lir_voxel": list(voxel),
    "gamma": gamma,
    "eps": eps,
    "eps_rel": eps_rel,
    "kappa_filter_fwhm_mm": kappa_filter_fwhm_mm,
    "stir_penalisation_factor": beta * d0 / dx,
    "stir_epsilon": eps * dx,
    "num_evaluations": len(history),
    "restart_every": restart_every,
    "num_subsets": num_subsets,
    "objective": best[0],
    "final_relative_change": change[-1],
}
(output_dir / f"{stem}.json").write_text(json.dumps(settings, indent=2))
print(f"wrote {output_dir / stem}*")

# %%
# References
# ----------
#
# .. footbibliography::
