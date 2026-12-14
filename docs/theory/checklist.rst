Things to remember
==================

**Problem** (:doc:`problem`)

- Minimise :math:`\Phi(x) = D(x) + \beta R(x)` over :math:`x \geq 0`, with
  :math:`D(x) = \sum_i (\bar y_i - y_i \log \bar y_i)`, :math:`\bar y = Ax +
  s`, :math:`s > 0`; :math:`\nabla D = S - A^T (y / \bar y)`.
- :math:`\Phi` is convex for the quadratic, log-cosh and relative difference
  priors (RDP for :math:`x \geq 0` only).
- Priors: :class:`.PairwisePrior` with a quadratic, log-cosh or relative
  difference potential, a :class:`.NeighbourDifference` neighbourhood
  (distance weights) and :math:`\kappa`; memory independent of the
  neighbourhood.
- RDP parameters: :math:`\gamma = 2` (larger: more edge preserving),
  :math:`\varepsilon \approx 10^{-3}` of a typical activity;
  :math:`\kappa_j \kappa_k` weights from a heavily smoothed image.
- Sum objectives in float64; compare algorithms in data passes.

**Majorize-minimize** (:doc:`mm`)

- A majorizer touches :math:`\Phi` at :math:`x` and lies above it
  everywhere; minimising it never increases :math:`\Phi`.
- MLEM = MM with the EM surrogate = gradient step with :math:`x / S`.
- MAP-EM: EM surrogate + separable quadratic majorizer of the prior,
  closed-form positive root per voxel (use the stable form for each sign of
  :math:`b`).
- An approximate curvature :math:`c'` still gives descent if
  :math:`c' \geq c / 2`.

**Curvature of the prior** (:doc:`curvature`)

- Hessian diagonal = local curvature; separable majorizer = valid for any
  step.  Steps in PET are large relative to :math:`x`.
- Priors of differences: Huber's :math:`\omega(t) = \phi'(t)/t` with De
  Pierro's decoupling, :math:`c = |G|^T (\omega(Gx) \odot |G| 1)`.
- RDP: :math:`c^*_{jk} = H(r, t; \gamma) / (x_j + x_k + \varepsilon)`,
  :math:`H` tabulated once per :math:`\gamma` (independent of
  :math:`\varepsilon`).
- :math:`2 \operatorname{diag}(\nabla^2 R)` is not a majorizer: for the
  RDP it is up to :math:`10^{13}` times too small for a hot voxel next to a
  cold one; MAP-EM with it fails from :math:`\gamma \approx 3` on.

**Preconditioner** (:doc:`preconditioners`)

- :math:`p = \underline{x} / (S + c(\underline{x})\, \underline{x})` with the majorizer
  curvature :math:`c` and the floor :math:`\underline{x} = \max(x, 10^{-3} \langle x \rangle)`
  (:func:`.diagonal_em_preconditioner`); 0 outside the field of view;
  step size 1; full sensitivity :math:`S` also for subset methods.
- Without the floor, voxels set to 0 stay at 0 forever.

**Subset algorithms** (:doc:`subset_algorithms`)

- OSEM / OS-MAP-EM / SGD: fast start, no convergence (limit cycle).
- Converge with subsets: SVRG (1.5 data passes / epoch), SAGA-EM (1 data
  pass / epoch, variance reduction on :math:`A_k^T (y_k / \bar y_k)`, not on
  the EM statistic), sEM-VR (1.5 data passes / epoch).
- Memory is dominated by the data, not by the :math:`m` stored images.
- Start from one quick OSEM epoch.
