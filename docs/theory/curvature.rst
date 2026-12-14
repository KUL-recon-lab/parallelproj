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

**Hessian.**  With :math:`q = a + b + \gamma |a - b| + \varepsilon`,

.. math::

    \nabla^2 f = \frac{2}{q^3}
    \begin{pmatrix} 2b + \varepsilon \\ -(2a + \varepsilon) \end{pmatrix}
    \begin{pmatrix} 2b + \varepsilon & -(2a + \varepsilon) \end{pmatrix},
    \qquad
    \frac{\partial^2 f}{\partial a^2} = \frac{2 (2b + \varepsilon)^2}{q^3}.

For the **hotter** voxel :math:`a` next to a cold neighbour
(:math:`b \to 0`), :math:`\partial^2 f / \partial a^2 \propto
\varepsilon^2 / q^3 \to 0`: the Hessian diagonal says "this voxel is
flat", although moving it towards :math:`b` crosses the region of the
largest curvature.

**What we need.**  For every pair of neighbours with current values
:math:`(\bar a, \bar b)` we want a parabola that lies **above** the pair
term for *all* new values :math:`z = (a, b) \geq 0` and touches it at
:math:`\bar x = (\bar a, \bar b)`:

.. math::

    f(z) \leq f(\bar x) + \nabla f(\bar x)^T (z - \bar x)
    + \tfrac{c}{2}\, \|z - \bar x\|^2 .

The same :math:`c` multiplies both coordinates, so the bound is already
separable: voxel :math:`a` gets :math:`c` from this pair, voxel :math:`b`
too, and the voxel curvature is the sum over all pairs of the voxel (no
De Pierro decoupling needed).  Any large enough :math:`c` is valid, but a
too large :math:`c` means too small steps.  The **smallest** valid
:math:`c` is the largest ratio of "how far :math:`f` rises above its
tangent plane" to "half the squared distance":

.. math::

    c^* = \sup_{z \geq 0}
    \frac{2\,[f(z) - f(\bar x) - \nabla f(\bar x)^T (z - \bar x)]}{\|z - \bar x\|^2}.

For the quadratic and log-cosh priors this supremum has a closed form
(Huber's :math:`\omega` above), because they depend only on the difference
:math:`a - b`.  The RDP also depends on :math:`a + b`, and :math:`c^*` has
no closed form: it is the maximum of a function of two variables, found
numerically.

**The problem: far too expensive to compute on the fly.**  An image of
:math:`256 \times 256 \times 89` voxels with 13 pairs per voxel has about
:math:`7.6 \cdot 10^7` pairs, and :math:`c^*` is needed for all of them in
every iteration.  A numerical 2D maximisation per pair is out of the
question.  The way out is a **lookup table**: compute :math:`c^*` once, on a
grid, and interpolate.  But :math:`c^*` depends on four numbers
(:math:`\bar a`, :math:`\bar b`, :math:`\varepsilon`, :math:`\gamma`), and a
4D table that covers activities, :math:`\varepsilon` and contrasts of all
scanners and tracers would be huge.  Two observations reduce it to a 2D table
per :math:`\gamma`.

**Observation 1 -- only the shape matters, not the scale.**  Multiply both
voxel values *and* :math:`\varepsilon` by the same factor :math:`\lambda > 0`
(e.g. twice the injected dose).  The numerator of :math:`f` grows by
:math:`\lambda^2`, the denominator by :math:`\lambda`, so
:math:`f \to \lambda f`: :math:`f` is **1-homogeneous** in
:math:`(a, b, \varepsilon)`.  In the ratio defining :math:`c^*`, the
numerator then grows by :math:`\lambda` and the squared distance by
:math:`\lambda^2`, so

.. math::

    c^*(\lambda \bar a, \lambda \bar b; \lambda \varepsilon)
    = \frac{1}{\lambda}\, c^*(\bar a, \bar b; \varepsilon).

Choosing :math:`\lambda = 1 / (\bar a + \bar b + \varepsilon)` moves every
pair to a standard size, and the scale comes back as a simple factor:

.. math::

    c^* = \frac{H}{\bar a + \bar b + \varepsilon},
    \qquad H = c^* \text{ of the rescaled pair}.

The factor :math:`1 / (\bar a + \bar b + \varepsilon)` is easy to compute
for every pair; all the difficult work is in the dimensionless number
:math:`H`.

**Observation 2 -- the rescaled pair is described by two ratios.**  After
rescaling, a pair is characterised by quantities that do not change with
:math:`\lambda`, i.e. by ratios:

- the **contrast** :math:`r = \min(\bar a, \bar b) / \max(\bar a, \bar b)
  \in [0, 1]`: :math:`r = 1` for equal neighbours, :math:`r \to 0` for a
  hot voxel next to an (almost) empty one.  Because :math:`f(a, b) = f(b,
  a)`, it does not matter which of the two voxels is the hotter one, so
  :math:`r \leq 1` is enough;
- the **relative smoothing** :math:`t = \varepsilon / (\bar a + \bar b)`:
  :math:`t \ll 1` where the activity is much larger than :math:`\varepsilon`
  (the usual case: the RDP is fully edge-preserving there), :math:`t \gg 1`
  in nearly empty regions (where :math:`\varepsilon` dominates and the RDP
  becomes quadratic).

Hence :math:`H = H(r, t; \gamma)`: for a given :math:`\gamma`, a function of
**two** variables, the same for all images, activity levels and
:math:`\varepsilon` (it is "independent of :math:`\varepsilon`" in the
sense that :math:`\varepsilon` enters only through :math:`t`).  Two pairs
with the same contrast and relative smoothing -- e.g. (10, 5) with
:math:`\varepsilon = 0.01` and (1, 0.5) with :math:`\varepsilon = 0.001` --
have the same :math:`H`, and their :math:`c^*` differ only by the factor
:math:`1 / (\bar a + \bar b + \varepsilon)`.

**Why this is useful.**

- :math:`H` is computed **once per** :math:`\gamma`, on 33 x 33 nodes: :math:`r` linear in :math:`[0, 1]` and
  :math:`\log_{10} t` linear in :math:`[-6, 6]` (:math:`t` spans many orders
  of magnitude, hence a logarithmic grid).  During reconstruction, every
  pair needs only :math:`r`, :math:`t`, a bilinear interpolation in the table
  and a division -- about as cheap as the gradient.  The tables for
  :math:`\gamma \in \{0, 1, 2, 4, 8, 16, 32\}` ship with parallelproj as a
  JSON file (``parallelproj/_rdp_tables.json``, with metadata and the index
  layout, readable from any language); other values of :math:`\gamma` are
  computed on first use (about 20 s) and then cached on disk.
- :math:`H` is a tame function: for :math:`\gamma \leq 32` it stays
  between about 0.06 and 8 (table below) and varies smoothly, so a small
  table interpolates it accurately.
  The table values are raised by a small safety margin (at least 1.5 %,
  more where the interpolation error is larger) so that the interpolated
  :math:`c` is never below :math:`c^*` (:class:`.RelativeDifferencePotential`).

.. dropdown:: How :math:`H` is computed

    For fixed :math:`(r, t)`, the rescaled pair with :math:`\bar a + \bar b +
    \varepsilon = 1` is

    .. math::

        \bar a = \frac{1}{(1 + r)(1 + t)}, \qquad
        \bar b = \frac{r}{(1 + r)(1 + t)}, \qquad
        \varepsilon = \frac{t}{1 + t},

    and :math:`H` is the supremum above for this pair.  Writing :math:`z =
    \bar x + \rho\, u` with a direction :math:`u` (unit vector) and a step
    length :math:`\rho > 0`, the ratio is a function of the angle of
    :math:`u` and of :math:`\rho`.  It is maximised by a vectorised search
    over directions and (logarithmic) step lengths with zoom refinement, the
    limit :math:`\rho \to 0` (where the ratio becomes the curvature of
    :math:`f` along :math:`u`), and a separate search along the two edges of
    the quadrant :math:`z \geq 0`, where the supremum is often attained.  The
    numerator is evaluated in a form without cancellation, which matters for
    tiny :math:`\rho`.  The solver was checked against brute-force
    maximisation in high-precision arithmetic.  To set the safety margin,
    :math:`H` is also evaluated on a twice finer grid, and the margin is 1.25
    times the largest relative underestimate of the bilinear interpolant
    there.  Outside :math:`10^{-6} \leq t \leq 10^{6}`, :math:`t` is clamped
    (:math:`H` is flat there).

Some values of :math:`H`:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - setting
     - :math:`H`
   * - equal neighbours, :math:`\gamma = 0`, :math:`t \to 0`
     - :math:`2(1 + \sqrt{2}) \approx 4.83`
   * - equal neighbours, :math:`\gamma \ge 1/4`
     - :math:`4` (slightly larger for smaller :math:`\gamma` and small
       :math:`t`, e.g. 4.4 for :math:`\gamma = 0.1`)
   * - one voxel 0, :math:`t \to 0`
     - :math:`8` (:math:`\gamma = 0`), :math:`8/9` (:math:`\gamma = 2`),
       :math:`\approx 0.062` (:math:`\gamma = 32`)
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
     - 32
   * - hot voxel (pushed down by the prior)
     - 5e-13
     - 2e-13
     - 1e-13
     - 5e-14
     - 2e-15
   * - cold voxel (pulled up by the prior)
     - 0.83
     - 0.67
     - 0.40
     - 0.19
     - 0.007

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
