The curvature of the prior
==========================

MAP-EM (:doc:`mm`) and the diagonal preconditioners of gradient methods
(:doc:`preconditioners`) need a **separable curvature** :math:`c(x) \geq 0`
of the prior, one number per voxel.  There are two candidates:

- the **Hessian diagonal** :math:`\operatorname{diag}(\nabla^2 R(x))`
  (:meth:`.C2Function.hessian_diag`): the *local* curvature at :math:`x`,
- the curvature of a **separable quadratic majorizer**
  (:meth:`.C2Function.separable_majorizer_curvature`): :math:`c(x)` such that
  for *all* :math:`z`

  .. math::

      R(z) \leq R(x) + \nabla R(x)^T (z - x) + \tfrac12 \sum_j c_j(x) (z_j - x_j)^2 .

The Hessian diagonal describes :math:`R` only near :math:`x`; the majorizer
holds for steps of any size.  This matters because the steps of
reconstruction algorithms are **large relative to** :math:`x` (noisy starting
images, cold voxels, early iterations).  A popular compromise is
:math:`2 \operatorname{diag}(\nabla^2 R)`: for a sum of pair terms whose
Hessians have rank 1 (all priors here) one can show :math:`2
\operatorname{diag}(\nabla^2 R) \succeq \nabla^2 R`, so it is a *local*
majorizer -- but not a global one.

Priors of differences: Huber's curvature
----------------------------------------

For :math:`R(x) = \sum_{(j,k)} w_{jk}\, \phi(x_k - x_j)` with an even, convex
:math:`\phi` whose :math:`\phi'(t)/t` does not increase for :math:`t > 0`,
the 1D quadratic

.. math::

    \phi(u) \leq \phi(t) + \phi'(t) (u - t) + \tfrac12\, \omega(t)\, (u - t)^2,
    \qquad \omega(t) = \frac{\phi'(t)}{t},

majorizes :math:`\phi` (it touches :math:`\phi` at :math:`u = t` and, by
symmetry, at :math:`u = -t`) :footcite:p:`Huber1981`.  Since
:math:`\omega \geq \phi''`, it is never smaller than the second derivative.

.. list-table::
   :header-rows: 1
   :widths: 18 34 24 24

   * - prior
     - :math:`\phi(t)`
     - :math:`\phi''(t)`
     - :math:`\omega(t) = \phi'(t)/t`
   * - quadratic
     - :math:`\tfrac12 t^2`
     - :math:`1`
     - :math:`1`
   * - log-cosh
     - :math:`\delta \log\cosh(t/\delta)`
     - :math:`\tfrac{1}{\delta} \operatorname{sech}^2(t/\delta)`
     - :math:`\tanh(t/\delta)/t`

The difference :math:`t = x_k - x_j` involves two voxels; De Pierro's
decoupling :footcite:p:`DePierro1995` makes the bound separable,

.. math::

    (d_k - d_j)^2 \leq 2 d_k^2 + 2 d_j^2,
    \qquad\text{in general}\qquad
    (g^T d)^2 \leq \Bigl(\sum_l |g_l|\Bigr) \sum_l |g_l|\, d_l^2,

so that

.. math::

    c_j(x) = \sum_{k \in N(j)} 2\, w_{jk}\, \omega(x_k - x_j),
    \qquad\text{in general}\qquad
    c = |G|^T \bigl(\omega(Gx) \odot |G|\, 1\bigr)

for a prior :math:`\phi(Gx)` with any linear :math:`G`
(:class:`.C2AffineObjective` implements this with
:meth:`.LinearOperator.abs_apply` / :meth:`.LinearOperator.abs_adjoint`).
The Hessian diagonal is :math:`\sum_k w_{jk} \phi''(x_k - x_j)`.

For log-cosh, :math:`\phi''(t)` decays like :math:`e^{-2|t|/\delta}` across
an edge, while :math:`\omega(t)` decays only like :math:`1/|t|`: for an
edge-preserving setting (small :math:`\delta`) the Hessian diagonal, and
:math:`2 \operatorname{diag}(\nabla^2 R)`, can be orders of magnitude too
small at edges.  See
:ref:`sphx_glr_auto_examples_03_algorithms_03_run_majorizer_curvature.py`.

The relative difference prior
-----------------------------

The RDP pair term

.. math::

    f(a, b) = \frac{(a - b)^2}{a + b + \gamma |a - b| + \varepsilon},
    \qquad a, b \geq 0,

depends on :math:`a + b` as well, so Huber's construction does not apply.

**Hessian.**  With :math:`D = a + b + \gamma |a - b| + \varepsilon`,

.. math::

    \nabla^2 f = \frac{2}{D^3}
    \begin{pmatrix} 2b + \varepsilon \\ -(2a + \varepsilon) \end{pmatrix}
    \begin{pmatrix} 2b + \varepsilon & -(2a + \varepsilon) \end{pmatrix},
    \qquad
    \frac{\partial^2 f}{\partial a^2} = \frac{2 (2b + \varepsilon)^2}{D^3}.

For the **hotter** voxel :math:`a` next to a cold neighbour
(:math:`b \to 0`), :math:`\partial^2 f / \partial a^2 \propto
\varepsilon^2 / D^3 \to 0`: the Hessian diagonal says "this voxel is
flat", although moving it towards :math:`b` crosses the region of the
largest curvature.

**Optimal majorizer.**  The smallest :math:`c` of an isotropic quadratic
majorizer of the pair term at :math:`(\bar a, \bar b)` is

.. math::

    c^* = \sup_{z \geq 0}
    \frac{2\,[f(z) - f(\bar x) - \nabla f(\bar x)^T (z - \bar x)]}{\|z - \bar x\|^2}.

Because :math:`f` is 1-homogeneous in :math:`(a, b, \varepsilon)`,

.. math::

    c^* = \frac{H(r, t; \gamma)}{\bar a + \bar b + \varepsilon},
    \qquad r = \frac{\min(\bar a, \bar b)}{\max(\bar a, \bar b)} \in [0, 1],
    \qquad t = \frac{\varepsilon}{\bar a + \bar b},

with a dimensionless function :math:`H` of two variables (for every
:math:`\gamma`), **independent of** :math:`\varepsilon`.  :math:`H` has no
closed form; it is computed numerically once per :math:`\gamma`, tabulated on
33 x 33 nodes in (:math:`r`, :math:`\log_{10} t`) and interpolated with a
small safety margin (:class:`.RelativeDifferencePrior`).  Some values:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - setting
     - :math:`H`
   * - equal neighbours, :math:`\gamma = 0`, :math:`t \to 0`
     - :math:`2(1 + \sqrt{2}) \approx 4.83`
   * - equal neighbours, :math:`\gamma > 0`
     - :math:`4`
   * - one voxel 0, :math:`t \to 0`
     - :math:`8` (:math:`\gamma = 0`), :math:`8/9` (:math:`\gamma = 2`),
       :math:`\approx 0.1` (:math:`\gamma = 20`)
   * - :math:`t \to \infty` (:math:`\varepsilon` dominates)
     - :math:`4`

The voxel curvature is the sum over its pairs,
:math:`c_j = \beta \sum_{k \in N(j)} w_{jk}\, c^*_{jk}`.

**How wrong is** :math:`2 \operatorname{diag}(\nabla^2 R)` **for the RDP?**
The worst case over :math:`(r, t)` of the ratio
:math:`2\, \partial^2 f / \partial x^2 \,/\, c^*` for one pair:

.. list-table::
   :header-rows: 1
   :widths: 40 12 12 12 12 12

   * - :math:`\gamma`
     - 0
     - 2
     - 3
     - 5
     - 20
   * - hot voxel (pushed down by the prior)
     - 5e-13
     - 2e-13
     - 1e-13
     - 5e-14
     - 4e-15
   * - cold voxel (pulled up by the prior)
     - 0.83
     - 0.67
     - 0.40
     - 0.19
     - 0.017

With the criterion :math:`c' \geq c / 2` of :doc:`mm`: for the cold voxel
:math:`2 \operatorname{diag}(\nabla^2 R)` is safe up to :math:`\gamma
\approx 2` and fails beyond; for the hot voxel it is never safe, but there
the EM part of MAP-EM keeps the update positive and bounded.  Hence MAP-EM
with :math:`2 \operatorname{diag}(\nabla^2 R)` typically works for
:math:`\gamma = 2` and becomes non-monotone or diverges for :math:`\gamma
\gtrsim 3`, while preconditioned gradient methods can fail already for
:math:`\gamma = 2` (:doc:`preconditioners`).  See
:ref:`sphx_glr_auto_examples_03_algorithms_03_run_majorizer_curvature.py`.

Summary
-------

.. list-table::
   :header-rows: 1
   :widths: 18 30 30 22

   * - prior
     - Hessian diagonal
     - separable majorizer
     - :math:`2\operatorname{diag}(\nabla^2 R)` safe?
   * - quadratic
     - :math:`\sum_k w_{jk}`
     - :math:`2 \sum_k w_{jk}`
     - yes (equal)
   * - log-cosh
     - :math:`\sum_k w_{jk} \phi''(x_k - x_j)`
     - :math:`2 \sum_k w_{jk} \omega(x_k - x_j)`
     - no, for small :math:`\delta` / strong :math:`\beta`
   * - RDP
     - :math:`\sum_k w_{jk} \partial^2 f/\partial x_j^2`
     - :math:`\sum_k w_{jk} H(r, t; \gamma) / (x_j + x_k + \varepsilon)`
     - no, at hot/cold edges; MAP-EM ok for :math:`\gamma \lesssim 2`

All three are :class:`.PairwisePrior` potentials, and
:meth:`.PairwisePrior.separable_majorizer_curvature` returns the majorizer
curvature of the column "separable majorizer" (times :math:`\beta`), for any
neighbourhood and weights.

Use the majorizer: it costs about the same and it is never too small.  Where
:math:`2 \operatorname{diag}(\nabla^2 R)` happens to work, the majorizer is
more conservative, which in the examples cost at most a factor of about 2 in
convergence speed.

References
----------

.. footbibliography::
