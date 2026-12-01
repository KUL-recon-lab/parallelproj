The reconstruction problem
==========================

Forward model and data fidelity
-------------------------------

The counts in the data bins are independent Poisson random variables with
the expected values

.. math::

    \bar y_i(x) = \sum_j a_{ij} x_j + s_i, \qquad y_i \sim \mathrm{Poisson}(\bar y_i(x)).

The **negative Poisson log-likelihood** (up to a constant that does not
depend on :math:`x`) is the data fidelity

.. math::

    D(x) = \sum_i \bigl(\bar y_i(x) - y_i \log \bar y_i(x)\bigr),

implemented by :class:`.NegPoissonLogL` composed with the affine model
:math:`x \mapsto Ax + s` in :class:`.C2AffineObjective` (sinograms) or by
:class:`.NegPoissonLogLListmode` (listmode).  Its gradient and Hessian are

.. math::

    \nabla D(x) = A^T \Bigl(1 - \frac{y}{\bar y(x)}\Bigr)
                = S - A^T \frac{y}{\bar y(x)},
    \qquad
    \nabla^2 D(x) = A^T \operatorname{diag}\Bigl(\frac{y}{\bar y(x)^2}\Bigr) A .

:math:`D` is convex (the Hessian is positive semi-definite) and, for
:math:`s > 0`, finite and smooth for all :math:`x \geq 0`.  Two facts are
used over and over:

- the gradient is a back projection of the **ratio** :math:`y / \bar y`;
  :math:`r(x) = A^T (y / \bar y(x))` is the quantity that MLEM back projects,
- the curvature of :math:`D` in voxel :math:`j` scales like
  :math:`S_j / x_j` near a solution (see :doc:`preconditioners`), i.e. it is
  **large for cold voxels** and small for hot ones.

Maximum likelihood alone is ill-posed: MLEM images become noisier with
every iteration.  We therefore minimise a **penalised** objective (MAP
estimate)

.. math::

    \hat x = \operatorname*{argmin}_{x \geq 0} \; \Phi(x) = D(x) + \beta R(x).

The constraint :math:`x \geq 0` is essential: activities are non-negative,
and some priors (the relative difference prior) are only defined there.

Smooth priors
-------------

All priors here are sums over pairs of neighbouring voxels :math:`(j, k)`
(each pair counted once) with weights :math:`w_{jk} \geq 0` and a **pair
potential** :math:`\psi`,

.. math::

    R(x) = \sum_{(j, k)} w_{jk}\, \psi(x_k, x_j),

implemented by :class:`.PairwisePrior` with one of the potentials:

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - prior
     - pair term
     - in parallelproj
   * - quadratic
     - :math:`\tfrac12 (x_j - x_k)^2`
     - :class:`.QuadraticPotential`
   * - log-cosh
     - :math:`\delta \log\cosh\bigl((x_j - x_k)/\delta\bigr)`
     - :class:`.LogCoshPotential`
   * - relative difference (RDP) :footcite:p:`Nuyts2002`
     - :math:`\dfrac{(x_j - x_k)^2}{x_j + x_k + \gamma |x_j - x_k| + \varepsilon}`
     - :class:`.RelativeDifferencePotential`, or :class:`.RelativeDifferencePrior`

The pairs come from a :class:`.NeighbourDifference` operator :math:`G`,
:math:`(Gx)_{jk} = x_k - x_j` for every pair of neighbours (the nearest
neighbours along the axes, or e.g. the full 3 x 3 x 3 neighbourhood), passed
as ``neighbourhood``::

    D = NeighbourDifference(shape, "full", voxel_size=vs, distance_weighting="inverse")
    prior = PairwisePrior(LogCoshPotential(delta), neighbourhood=D, kappa=kappa, beta=beta)

:class:`.PairwisePrior` loops over the neighbour offsets, so its memory does
not grow with the size of the neighbourhood.  The quadratic and log-cosh
priors are functions of :math:`Gx` only and can equivalently be built as
``C2AffineObjective(potential, G)`` with :class:`.HalfSquaredL2Deviation` or
:class:`.LogCosh` (with ``weights=G.pair_weights(x)``), which needs one image
per offset.

**Neighbourhood and distance weights.**  The nearest neighbours along the
axes are the simplest choice; the full neighbourhood (8 neighbours in 2D, 26
in 3D) is more isotropic.  Neighbours further away should count less:
:class:`.NeighbourDifference` with ``distance_weighting="inverse"`` gives every
pair the weight :math:`d_0 / d_{jk}`, where :math:`d_{jk}` is the distance of
the voxel centres (non-isotropic voxels included) and :math:`d_0` the smallest
voxel size.  These weights multiply the pair terms (they are *pair weights*
:math:`w_{jk}`, not a scaling of the differences, which would change the
shape of non-quadratic potentials); :class:`.PairwisePrior` uses them
automatically.

- The **quadratic** prior smooths everything, including edges.
- **Log-cosh** behaves quadratically for differences much smaller than
  :math:`\delta` and like :math:`|x_j - x_k|` (edge preserving) for larger
  ones.  :math:`\delta` sets the transition, in units of the image.
- The **RDP** penalises *relative* differences: the same absolute difference
  costs less between hot voxels than between cold ones, which makes the
  smoothing roughly adapted to the local activity level (as the Poisson noise
  is).  :math:`\gamma \geq 0` controls the edge preservation (:math:`\gamma =
  2` is the clinical default, larger :math:`\gamma` is more edge preserving),
  :math:`\varepsilon > 0` keeps it twice differentiable where both voxels are
  0 (choose it as a small fraction, e.g. :math:`10^{-3}`, of a typical
  activity).  The RDP depends on :math:`x_j + x_k` as well, so it is *not* a
  function of :math:`Gx` alone.

All three are convex; quadratic and log-cosh for all :math:`x`, the RDP for
:math:`x \geq 0`.  Hence :math:`\Phi` is convex on :math:`x \geq 0` and every
local minimum is global: algorithms can be compared by how fast they reduce
:math:`\Phi`.

Prior weights and parameters
----------------------------

- :math:`\beta` sets the overall strength.  Since :math:`D` scales with the
  number of counts, a fixed :math:`\beta` regularises low-count data more
  strongly; for a comparable effect across count levels scale :math:`\beta`
  with the counts (the examples use :math:`\beta \propto` counts).
- **Spatially variant weights** :math:`w_{jk} = \kappa_j \kappa_k` with
  :math:`\kappa_j = \sqrt{[A^T (y / \bar y^2 \odot A 1)]_j}`, i.e. the square
  root of a row-sum approximation of the diagonal of :math:`\nabla^2 D`,
  balance prior and data locally and give a more uniform resolution
  :footcite:p:`Tsai2020`.  Compute :math:`\bar y` from a **heavily smoothed**
  image (e.g. an early OSEM image smoothed by a few voxels) so that the noise
  of the image does not enter the weights.  Pass :math:`\kappa` as a voxel
  map, ``PairwisePrior(..., kappa=kappa)``; :math:`\kappa_j \kappa_k` is
  formed on the fly.
- Other weights: the distance weights of the neighbourhood (see above), or
  anatomical (Bowsher-type) weights that only keep the most similar
  neighbours in an MR or CT image.  All weights multiply.

The objective in practice
-------------------------

- Evaluate :math:`\Phi` with **float64 accumulation**: for :math:`10^7 -
  10^9` terms, a float32 sum is less accurate than the change of
  :math:`\Phi` between late iterations (parallelproj accumulates in float64).
- Compare algorithms by the **relative objective gap**
  :math:`(\Phi(x^n) - \Phi^*) / |\Phi^*|` against the **number of data
  passes** (one forward plus one back projection of all data), the dominant
  cost.  :math:`\Phi^*` comes from a long run of a convergent algorithm.

References
----------

.. footbibliography::
