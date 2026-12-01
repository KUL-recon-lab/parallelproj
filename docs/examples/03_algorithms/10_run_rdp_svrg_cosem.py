"""
Subset methods that converge: SVRG vs. incremental MAP-EM (COSEM / MISO)
========================================================================

:bdg-primary:`reconstruction` :bdg-secondary:`advanced` :bdg-light:`CPU`

Ordered subsets (OSEM, OS-MAP-EM) give a large speed-up in the first epochs,
but with a fixed number of subsets they do not converge.  Two families of
methods keep the subset speed-up *and* converge to the MAP solution:

- **variance-reduced gradient methods** such as SVRG
  :footcite:p:`Johnson2013`, with the diagonal preconditioner of the other
  examples,
- **incremental majorize-minimize (MM) methods**: incremental EM
  :footcite:p:`Neal1998`, COSEM :footcite:p:`Hsiao2002`, MISO
  :footcite:p:`Mairal2015`, which keep one EM statistic per subset.  A
  variance-reduced variant of stochastic EM, closer to SVRG, is sEM-VR
  :footcite:p:`Chen2018`.

This example compares them for a 2D PET problem with the negative Poisson
log-likelihood and the relative difference prior (RDP), with all methods
starting from a quick and noisy OSEM image.

**You will learn**

- how incremental MAP-EM (COSEM / MISO) combines De Pierro's MAP-EM with
  stored per-subset EM statistics, and why it needs a curvature that
  *majorizes* the prior (:meth:`.RelativeDifferencePrior.separable_majorizer_curvature`),
- how the SVRG-type variant of stochastic EM (sEM-VR) works, and why it
  needs a clip,
- the SAGA-type variant (SAGA-EM), and why the variance reduction has to be
  applied to the back projection, not to the EM statistic,
- how they compare with SVRG and OS-MAP-EM in data passes.

**Prerequisites:**
:ref:`sphx_glr_auto_examples_03_algorithms_09_run_rdp_majorizer.py` (the RDP,
its majorizer and the preconditioner floor) and
:ref:`sphx_glr_auto_examples_03_algorithms_04_run_depierro.py` (De Pierro's
MAP-EM).
"""

# %%
# 0. Setup
# --------
#
# A small 2D problem (64 x 64 pixels, 120 views) that runs in seconds on the
# CPU with NumPy.

import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

import parallelproj.projectors
from parallelproj._examples_utils import EXAMPLE_COLORS
from parallelproj.functions import (
    C2AffineObjective,
    NegPoissonLogL,
    RelativeDifferencePrior,
    diagonal_em_preconditioner,
)
from parallelproj.operators import (
    CompositeLinearOperator,
    ElementwiseMultiplicationOperator,
)

rng = np.random.default_rng(42)

# %%
# 1. Phantom, projector and subsets
# ---------------------------------
#
# A water disk (attenuation 0.0096 / mm) with a warm background, two hot
# lesions and a cold insert (activity 0: sharp edges, with a voxel value of
# 0 on one side), in a 64 x 64 image with 2 mm pixels.  The subsets are
# interleaved views: subset :math:`k` contains the views
# :math:`k, k + m, k + 2m, \dots` (here :math:`m = 12` subsets of 10 views);
# every subset has its own :class:`.ParallelViewProjector2D`.

n, vox = 64, 2.0
num_views, num_subsets = 120, 12
coords = (np.arange(n) - (n - 1) / 2) * vox
X0, X1 = np.meshgrid(coords, coords, indexing="ij")

x_true = np.zeros((n, n), dtype=np.float32)
body = X0**2 + X1**2 <= 55.0**2
x_true[body] = 1.0
x_true[(X0 + 20) ** 2 + (X1 - 15) ** 2 <= 8.0**2] = 4.0
x_true[(X0 - 22) ** 2 + (X1 + 10) ** 2 <= 4.0**2] = 8.0
x_true[(X0 - 10) ** 2 + (X1 - 25) ** 2 <= 9.0**2] = 0.0
mu = np.where(body, 0.0096, 0.0).astype(np.float32)

phi = np.linspace(0, np.pi, num_views, endpoint=False)
radial = coords.copy()
projectors = [
    parallelproj.projectors.ParallelViewProjector2D(
        (n, n), radial, phi[k::num_subsets], 2 * float(radial.max()) + 10,
        (float(coords[0]), float(coords[0])), (vox, vox),
    )
    for k in range(num_subsets)
]

# %%
# The subset forward models include the attenuation factors
# :math:`\exp(-P_k \mu)`; the data are Poisson with a constant contamination
# (20 % of the mean trues) and about 2 x 10^6 counts in total.

count_scale = 6.0
A = []
y = []
s = []
for P in projectors:
    att = np.exp(-P(mu))
    Ak = CompositeLinearOperator((ElementwiseMultiplicationOperator(count_scale * att), P))
    A.append(Ak)
for Ak in A:
    ybar_true = Ak(x_true)
    sk = np.full(Ak.out_shape, 0.2 * float(np.mean(ybar_true)), dtype=np.float32)
    s.append(sk)
    y.append(rng.poisson(ybar_true + sk).astype(np.float32))
print(f"total counts: {sum(float(yk.sum()) for yk in y):.3g}")

data_fid = [C2AffineObjective(NegPoissonLogL(yk), Ak, sk) for yk, Ak, sk in zip(y, A, s)]
sens_subsets = [Ak.adjoint(np.ones(Ak.out_shape, dtype=np.float32)) for Ak in A]
sens = sum(sens_subsets)
fov = sens > 0

# %%
# **Starting image**: as usual in practice, a quick and very early stopped
# OSEM (one epoch with 12 subsets) from a uniform image.  It is noisy, and
# all methods start from it.


def em_statistic(k: int, x: np.ndarray) -> np.ndarray:
    """EM statistic of subset k: x * A_k^T (y_k / ybar_k(x))"""
    return x * A[k].adjoint(y[k] / (A[k](x) + s[k]))


x_uniform = np.where(fov, float(sum(float((yk - sk).sum()) for yk, sk in zip(y, s)) / float(sens.sum())), 0).astype(np.float32)
x_osem = x_uniform.copy()
for k in range(num_subsets):
    x_osem = np.where(fov, em_statistic(k, x_osem) / np.where(fov, sens_subsets[k], 1), 0)

# %%
# The prior: RDP with :math:`\gamma = 2`, :math:`\varepsilon = 10^{-3}` (of
# the background activity) and spatially variant weights
# :math:`\kappa_j \kappa_k`, with :math:`\kappa` computed from the heavily
# smoothed OSEM image (to keep the noise out of the weights).

x_smooth = gaussian_filter(x_osem, 3.0)
kappa = np.sqrt(sum(Ak.adjoint(yk / (Ak(x_smooth) + sk) ** 2 * Ak(np.ones((n, n), dtype=np.float32)))
                    for Ak, yk, sk in zip(A, y, s)))
kappa /= np.sqrt(np.mean(kappa[body] ** 2))

beta = 0.5 * count_scale
prior = RelativeDifferencePrior((n, n), gamma=2.0, eps=1e-3, beta=beta)
prior.weights = prior.kappa_weights(kappa.astype(np.float32))


def objective(x: np.ndarray) -> float:
    return sum(f(x) for f in data_fid) + prior(x)


fig, ax = plt.subplots(1, 4, figsize=(14, 3.4), layout="constrained")
for a, img, title in zip(ax, (x_true, mu, x_osem, kappa), ("true activity", "attenuation", "start: OSEM, 1 epoch", "κ")):
    im = a.imshow(img, cmap="Greys")
    a.set_title(title)
    fig.colorbar(im, ax=a)
fig.show()

# %%
# 2. Algorithms
# -------------
#
# All MM-type methods use De Pierro's separable surrogate.  For the data
# term at :math:`x`, the EM surrogate is
# :math:`\sum_j [S_j z_j - e_j \log z_j]` with the sensitivity
# :math:`S = A^T 1` and the **EM statistic**
#
# .. math::
#
#     e = \sum_k e^{(k)}, \qquad e^{(k)} = x \odot A_k^T \frac{y_k}{\bar y_k(x)},
#
# and for the prior a separable quadratic with curvature :math:`c(x)` (the
# majorizer).  The minimizer of the sum is the positive root of
# :math:`c z^2 + (S + \nabla R(x) - c\, x) z - e = 0` in every voxel:

num_epochs = 50


def map_em_update(e: np.ndarray, x: np.ndarray, S: np.ndarray = sens) -> np.ndarray:
    """De Pierro update for an EM statistic e at the expansion point x"""
    c = prior.separable_majorizer_curvature(x)
    b = S + prior.gradient(x) - c * x
    with np.errstate(divide="ignore", invalid="ignore"):
        sq = np.sqrt(b**2 + 4 * c * e)
        z = np.where(b > 0, 2 * e / (b + sq), (sq - b) / (2 * c))
    return np.where(fov, z, 0).astype(np.float32)


# %%
# - **OS-MAP-EM**: the subset statistic and sensitivity, scaled by :math:`m`,
#   one update per subset.  Fast at the start, but it does not converge.
# - **COSEM / MISO (incremental MAP-EM)**: stores :math:`e^{(k)}` of every
#   subset; one update per subset, in which only :math:`e^{(k)}` is
#   recomputed at the current image and :math:`e = \sum_k e^{(k)}` is used.
#   Every stored surrogate majorizes its subset term and is tight where it
#   was computed, the prior surrogate is rebuilt at every update.  This
#   converges to the MAP solution :footcite:p:`Mairal2015`, *provided that*
#   :math:`c` majorizes the prior.  The first epoch fills the store (one data
#   pass), each epoch costs one data pass.
# - **sEM-VR** :footcite:p:`Chen2018`: the SVRG idea applied to the EM
#   statistic.  At an anchor :math:`\tilde x` (every second epoch), all
#   :math:`e^{(k)}(\tilde x)` are computed; a subset update then uses
#   :math:`\hat e = e(\tilde x) + m\, (e^{(k)}(x) - e^{(k)}(\tilde x))`.
#   :math:`\hat e` can become negative and is clipped at 0.  An epoch with an
#   anchor costs two data passes.
# - **SAGA-EM**: the SAGA analogue -- a store as in COSEM, but the fresh
#   subset enters with the weight :math:`m`, as in sEM-VR, and no anchor
#   passes are needed (one data pass per epoch, after one pass to fill the
#   store).  The variance reduction is applied to the back projected ratio
#   :math:`r^{(k)}(x) = A_k^T (y_k / \bar y_k(x))` (note
#   :math:`\nabla D(x) = A^T 1 - r`, so this is SAGA's gradient estimate),
#   and the statistic is formed with the *current* image:
#
#   .. math::
#
#       \hat r = \sum_j r^{(j)}_{\rm stored} + m\, (r^{(k)}(x) - r^{(k)}_{\rm stored}),
#       \qquad \hat e = x \odot \hat r .
#
#   .. note::
#
#      Applied directly to :math:`e^{(k)} = x \odot r^{(k)}`, the SAGA estimate
#      diverges here: every stored statistic carries the image at which it was
#      computed, and :math:`m` times the difference of current and stored
#      images is fed back into the next update without any damping.


def os_map_em(x0):
    x, passes, obj = x0.copy(), [0], [objective(x0)]
    for _ in range(num_epochs):
        for k in rng.permutation(num_subsets):
            x = map_em_update(num_subsets * em_statistic(k, x), x, num_subsets * sens_subsets[k])
        passes.append(passes[-1] + 1)
        obj.append(objective(x))
    return x, np.array(passes), np.array(obj)


def cosem(x0):
    x, passes, obj = x0.copy(), [0], [objective(x0)]
    store = [em_statistic(k, x) for k in range(num_subsets)]  # fill the store: 1 pass
    e = sum(store)
    x = map_em_update(e, x)
    passes.append(1)
    obj.append(objective(x))
    for _ in range(num_epochs - 1):
        for k in rng.permutation(num_subsets):
            new = em_statistic(k, x)
            e = e + (new - store[k])
            store[k] = new
            x = map_em_update(e, x)
        passes.append(passes[-1] + 1)
        obj.append(objective(x))
    return x, np.array(passes), np.array(obj)


clipped = {"sEM-VR": [0, 0], "SAGA-EM": [0, 0]}  # clipped / all statistic entries


def clip(name, e_hat):
    clipped[name][0] += int(np.sum(e_hat[fov] < 0))
    clipped[name][1] += int(np.sum(fov))
    return np.maximum(e_hat, 0)


def sem_vr(x0):
    x, passes, obj = x0.copy(), [0], [objective(x0)]
    epoch = 0
    while passes[-1] < num_epochs:
        if epoch % 2 == 0:  # anchor: all subset statistics and a full MAP-EM step
            anchor = [em_statistic(k, x) for k in range(num_subsets)]
            e_anchor = sum(anchor)
            x_anchor_stats = anchor
            x = map_em_update(e_anchor, x)
            cost = 2
        else:
            cost = 1
        for k in rng.permutation(num_subsets):
            e_hat = clip("sEM-VR", e_anchor + num_subsets * (em_statistic(k, x) - x_anchor_stats[k]))
            x = map_em_update(e_hat, x)
        passes.append(passes[-1] + cost)
        obj.append(objective(x))
        epoch += 1
    return x, np.array(passes), np.array(obj)


def back_projected_ratio(k: int, x: np.ndarray) -> np.ndarray:
    """A_k^T (y_k / ybar_k(x))"""
    return A[k].adjoint(y[k] / (A[k](x) + s[k]))


def saga_em(x0):
    x, passes, obj = x0.copy(), [0], [objective(x0)]
    store = [back_projected_ratio(k, x) for k in range(num_subsets)]  # fill the store: 1 pass
    r = sum(store)
    x = map_em_update(x * r, x)
    passes.append(1)
    obj.append(objective(x))
    for _ in range(num_epochs - 1):
        for k in rng.permutation(num_subsets):
            new = back_projected_ratio(k, x)
            r_hat = clip("SAGA-EM", r + num_subsets * (new - store[k]))
            r = r + (new - store[k])
            store[k] = new
            x = map_em_update(x * r_hat, x)
        passes.append(passes[-1] + 1)
        obj.append(objective(x))
    return x, np.array(passes), np.array(obj)


# %%
# **SVRG** as in the other examples, with step size 1 and the preconditioner
# :math:`D = \tilde x / (A^T 1 + c(\tilde x)\, \tilde x)` of
# :func:`.diagonal_em_preconditioner` (majorizer curvature, floor
# :math:`\tilde x = \max(x, 10^{-3} \bar x)`).  The subset functions are
# :math:`f_k = D_k + R / m`.  At an anchor (every second epoch) all subset
# gradients are stored and a full preconditioned gradient step is taken
# (two data passes); the preconditioner is updated at the anchors.


def subset_gradient(k, x):
    return data_fid[k].gradient(x) + prior.gradient(x) / num_subsets


def svrg(x0):
    x, passes, obj = x0.copy(), [0], [objective(x0)]
    epoch = 0
    while passes[-1] < num_epochs:
        if epoch % 2 == 0:
            g_anchor = [subset_gradient(k, x) for k in range(num_subsets)]
            g_full = sum(g_anchor)
            D = diagonal_em_preconditioner(x, sens, prior, mask=fov)
            x = np.maximum(x - D * g_full, 0)
            cost = 2
        else:
            cost = 1
        for k in rng.permutation(num_subsets):
            g = g_full + num_subsets * (subset_gradient(k, x) - g_anchor[k])
            x = np.maximum(x - D * g, 0)
        passes.append(passes[-1] + cost)
        obj.append(objective(x))
        epoch += 1
    return x, np.array(passes), np.array(obj)


# %%
# 3. Reconstructions
# ------------------
#
# Every method gets a budget of 50 data passes (one pass: one forward and
# one back projection of all views).  The reference optimum :math:`\Phi^*`
# is computed with L-BFGS-B (SciPy) on the full objective.

methods = {"OS-MAP-EM": os_map_em, "COSEM / MISO": cosem, "sEM-VR": sem_vr, "SAGA-EM": saga_em, "SVRG": svrg}
colors = dict(zip(methods, (EXAMPLE_COLORS[3], EXAMPLE_COLORS[2], EXAMPLE_COLORS[4], EXAMPLE_COLORS[7],
                            EXAMPLE_COLORS[0])))
results = {}
for name, fn in methods.items():
    t0 = time.time()
    results[name] = fn(x_osem)
    print(f"{name:14s}: {time.time() - t0:5.1f} s")
for name, (nc, nt) in clipped.items():
    print(f"{name}: the statistic was clipped in {100 * nc / nt:.3f} % of the voxel updates")


def fun(v):
    xv = v.reshape(n, n).astype(np.float32)
    g = sum(f.gradient(xv) for f in data_fid) + prior.gradient(xv)
    return objective(xv), np.where(fov, g, 0).ravel().astype(np.float64)


best = min(results.values(), key=lambda r: r[2][-1])[0]
res = minimize(fun, best.ravel().astype(np.float64), jac=True, method="L-BFGS-B",
               bounds=[(0, None) if f else (0, 0) for f in fov.ravel()],
               options=dict(maxiter=5000, maxcor=30, ftol=1e-15, gtol=1e-10))
x_ref = res.x.reshape(n, n).astype(np.float32)
f_star = min(objective(x_ref), *(r[2].min() for r in results.values()))

# %%
# 4. Convergence
# --------------
#
# Relative objective gap :math:`(\Phi - \Phi^*) / |\Phi^*|` against data
# passes.

fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
for name, (_, passes, obj) in results.items():
    ax.semilogy(passes, np.maximum((obj - f_star) / abs(f_star), 1e-9), "-o", ms=3, color=colors[name], label=name)
ax.set_xlabel("data passes")
ax.set_ylabel("relative objective gap")
ax.set_ylim(1e-4, 2)
ax.legend()
fig.show()

# %%
# 5. Images
# ---------
#
# Reference and the images after the budget of 50 data passes.

fig, ax = plt.subplots(2, 6, figsize=(17, 6), layout="constrained")
vmax = 1.1 * float(x_ref.max())
ax[0, 0].imshow(x_ref, cmap="Greys", vmin=0, vmax=vmax)
ax[0, 0].set_title("reference (L-BFGS-B)", fontsize=9)
ax[1, 0].imshow(x_osem, cmap="Greys", vmin=0, vmax=vmax)
ax[1, 0].set_title("start (OSEM, 1 epoch)", fontsize=9)
for k, (name, (x, _, _)) in enumerate(results.items()):
    ax[0, k + 1].imshow(x, cmap="Greys", vmin=0, vmax=vmax)
    ax[0, k + 1].set_title(name, fontsize=9)
    im = ax[1, k + 1].imshow(x - x_ref, cmap="RdBu_r", vmin=-0.3, vmax=0.3)
    ax[1, k + 1].set_title("difference to reference", fontsize=9)
fig.colorbar(im, ax=ax[1, :], shrink=0.8)
for a in ax.ravel():
    a.set_xticks([])
    a.set_yticks([])
fig.show()

# %%
# Summary
# -------
#
# - **OS-MAP-EM** is as fast as the variance-reduced methods in the first
#   epochs, but then stalls and oscillates: with a fixed number of subsets it
#   does not converge.
# - **COSEM / MISO** (incremental MAP-EM) converges to the MAP solution, needs
#   no step size and no projection on :math:`x \geq 0` (a voxel at 0 can
#   leave 0 when the prior pulls it up), and its guarantee relies on a
#   curvature that **majorizes** the prior.  But per data pass it is only a
#   little faster than MAP-EM without subsets: its surrogate has the same total curvature as
#   the full EM surrogate, and every subset update refreshes only
#   :math:`1/m` of the statistic -- the well-known slow start of COSEM.
# - **sEM-VR** :footcite:p:`Chen2018`, the SVRG idea applied to the EM
#   statistic, gives the subset speed-up of SVRG within the MM framework
#   (positive iterates, no step size).  The variance-reduced statistic can
#   become negative and has to be clipped (here very rarely; more likely at
#   low counts), and there is no convergence proof for this combination.
# - **SAGA-EM** (variance reduction on the back projection, EM-type step)
#   needs no anchor passes and here no clip, and it is the fastest method
#   after about 15 data passes.  Applied to the EM statistic itself, the same
#   idea diverges.
# - **SVRG** with the majorizer preconditioner and the floor
#   (:func:`.diagonal_em_preconditioner`) is the fastest in the first data
#   passes and needs only gradients.
#
# .. seealso::
#
#    **Next:** :ref:`sphx_glr_auto_examples_04_listmode_algorithms_00_run_listmode_mlem_osem_svrg.py`
#    -- the same algorithms with listmode data.
#
# References
# ----------
#
# .. footbibliography::

# sphinx_gallery_thumbnail_number = 2
