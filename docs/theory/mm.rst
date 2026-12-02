Majorize-minimize: MLEM and MAP-EM
==================================

The MM principle
----------------

A function :math:`Q(\cdot\,; x)` is a **majorizer** (surrogate) of
:math:`\Phi` at :math:`x` if

.. math::

    Q(z; x) \geq \Phi(z) \quad \text{for all } z \geq 0,
    \qquad Q(x; x) = \Phi(x).

Minimising the majorizer instead of :math:`\Phi`,
:math:`x^{+} = \operatorname{argmin}_z Q(z; x)`, can never increase the
objective :footcite:p:`Hunter2004`:

.. math::

    \Phi(x^{+}) \leq Q(x^{+}; x) \leq Q(x; x) = \Phi(x).

MM algorithms are **monotone**, need **no step size**, and are attractive
when :math:`Q` can be minimised in closed form -- typically when it is
*separable*, :math:`Q(z; x) = \sum_j q_j(z_j)`, so that every voxel is
updated independently.

MLEM is MM
----------

The negative Poisson log-likelihood has a separable majorizer.  We derive it
step by step, at the current image :math:`x > 0`, for any other image
:math:`z > 0`.

**1. Which part couples the voxels?**  Write

.. math::

    D(z) = \sum_i \bar y_i(z) - \sum_i y_i \log \bar y_i(z),
    \qquad \bar y_i(z) = \sum_j a_{ij} z_j + s_i .

The first sum is linear, :math:`\sum_i \bar y_i(z) = \sum_j S_j z_j +
\sum_i s_i`, and already separable (a sum of terms that each depend on one
voxel).  The difficulty is :math:`\log \bar y_i(z)`: the logarithm of a *sum
over all voxels* along the line of response :math:`i`.

**2. Write the sum as a weighted average.**  Define, for bin :math:`i`, the
weights

.. math::

    \alpha_{ij} = \frac{a_{ij} x_j}{\bar y_i(x)} \;(j = 1, \dots, J),
    \qquad \alpha_{i0} = \frac{s_i}{\bar y_i(x)} .

They are :math:`\geq 0` and sum to 1, because :math:`\sum_j a_{ij} x_j + s_i
= \bar y_i(x)`: :math:`\alpha_{ij}` is the *fraction of the expected counts
in bin* :math:`i` *that comes from voxel* :math:`j` (and :math:`\alpha_{i0}`
the fraction from contamination), for the current image :math:`x`.  With
them, the expected counts for :math:`z` are a weighted average:

.. math::

    \bar y_i(z) = \sum_j a_{ij} z_j + s_i
    = \sum_j \alpha_{ij} \underbrace{\Bigl(\bar y_i(x)\, \frac{z_j}{x_j}\Bigr)}_{t_{ij}}
    + \alpha_{i0} \underbrace{\bar y_i(x)}_{t_{i0}}

(check: :math:`\alpha_{ij}\, \bar y_i(x)\, z_j / x_j = a_{ij} z_j` and
:math:`\alpha_{i0}\, \bar y_i(x) = s_i`).

**3. Jensen's inequality.**  The logarithm is concave: for weights
:math:`\alpha_k \geq 0` with :math:`\sum_k \alpha_k = 1` and :math:`t_k > 0`,

.. math::

    \log\Bigl(\sum_k \alpha_k t_k\Bigr) \geq \sum_k \alpha_k \log t_k

("the log of an average is at least the average of the logs"; for two points
this says that the chord of a concave function lies below the function).
Applied to step 2,

.. math::

    \log \bar y_i(z) \geq \sum_j \alpha_{ij} \log\Bigl(\bar y_i(x)\, \frac{z_j}{x_j}\Bigr)
    + \alpha_{i0} \log \bar y_i(x)
    = \sum_j \alpha_{ij} \log z_j + c_i ,

where :math:`c_i` collects everything that does not depend on :math:`z`.  The
logarithm of a sum has become a **sum of logarithms of single voxels**.

**4. Multiply by** :math:`-y_i` **and sum over the bins.**  Since
:math:`y_i \geq 0`, multiplying by :math:`-y_i` turns ":math:`\geq`" into
":math:`\leq`":

.. math::

    -y_i \log \bar y_i(z) \leq -\sum_j y_i\, \alpha_{ij} \log z_j - y_i c_i .

Summing over :math:`i` and adding the linear part of step 1,

.. math::

    D(z) \leq \sum_j \bigl(S_j z_j - e_j(x) \log z_j\bigr) + \text{const},
    \qquad
    e_j(x) = \sum_i y_i\, \alpha_{ij} = x_j \sum_i a_{ij} \frac{y_i}{\bar y_i(x)},

i.e. :math:`e(x) = x \odot A^T (y / \bar y(x)) = x \odot r(x)`.

**5. Equality at** :math:`z = x`.  For :math:`z = x` all :math:`t_{ij}` and
:math:`t_{i0}` equal :math:`\bar y_i(x)`; Jensen's inequality is then an
equality (the average of equal numbers), so the bound touches :math:`D` at
:math:`x` (with the constant chosen accordingly): it is a majorizer in the
sense above.

Intuitively, the surrogate pretends that the counts of every bin are split
among the voxels (and the contamination) in the proportions
:math:`\alpha_{ij}` of the current image -- the "complete data" of the EM
algorithm :footcite:p:`Dempster1977` -- and every voxel then gets its own
independent Poisson problem with :math:`e_j(x)` counts and sensitivity
:math:`S_j`.  Voxels with :math:`x_j = 0` have :math:`\alpha_{ij} = 0` and
:math:`e_j = 0`.

We call :math:`e(x)` the **EM statistic**.  Setting the derivative of every
term to 0 gives :math:`z_j = e_j / S_j`, the MLEM update
:footcite:p:`Shepp1982,Lange1984`

.. math::

    x^{+} = \frac{x}{S} \odot A^T \frac{y}{\bar y(x)}.

Equivalently, MLEM is a gradient step with the diagonal preconditioner
:math:`x / S` and step size 1:

.. math::

    x^{+} = x - \frac{x}{S} \odot \nabla D(x),

which is the starting point of the preconditioners in
:doc:`preconditioners`.  The EM surrogate has the curvature
:math:`e_j / z_j^2`; at :math:`z = x` this is :math:`r_j(x) / x_j`, and near
a fixed point of MLEM (where :math:`r \approx S`) it is :math:`\approx S_j / x_j`.

De Pierro's MAP-EM
------------------

For :math:`\Phi = D + \beta R`, De Pierro :footcite:p:`DePierro1995` combines
the EM surrogate of :math:`D` with a **separable quadratic majorizer** of the
prior,

.. math::

    \beta R(z) \leq \beta R(x) + \beta \nabla R(x)^T (z - x)
    + \tfrac12 \sum_j c_j(x) (z_j - x_j)^2,

with a curvature :math:`c(x) \geq 0` (including :math:`\beta`) that has to be
found for every prior (:doc:`curvature`).  The sum of the two surrogates is
separable, and its minimiser in voxel :math:`j` is the positive root of

.. math::

    c_j z_j^2 + b_j z_j - e_j = 0, \qquad b = S + \beta \nabla R(x) - c \odot x,

.. math::

    z_j = \begin{cases}
      \dfrac{2 e_j}{b_j + \sqrt{b_j^2 + 4 c_j e_j}} & b_j > 0, \\[2ex]
      \dfrac{-b_j + \sqrt{b_j^2 + 4 c_j e_j}}{2 c_j} & b_j \leq 0 .
    \end{cases}

The two forms are the same root; each is the numerically stable one for its
sign of :math:`b_j` (the first form gives :math:`0/0` for :math:`e_j = 0`,
:math:`b_j < 0`).  The update is always :math:`\geq 0`, and a voxel at 0 can
become positive again when the prior pulls it up (:math:`b_j < 0`).

MAP-EM is a true MM algorithm -- guaranteed monotone, no step size -- **if**
:math:`c` majorizes the prior.

When is an approximate curvature good enough?
---------------------------------------------

Suppose :math:`c` is a valid majorizer curvature, but the algorithm uses
another curvature :math:`c'` (e.g. :math:`2 \operatorname{diag}(\nabla^2 R)`).
Let :math:`\Delta = x^{+} - x` be the MAP-EM step computed with :math:`c'`.
From the optimality condition of the voxel update and the convexity of the
EM surrogate,

.. math::

    \Phi(x^{+}) - \Phi(x) \leq \sum_j \bigl(\tfrac12 c_j - c'_j\bigr) \Delta_j^2 .

Hence the step **still decreases** :math:`\Phi` whenever
:math:`c'_j \geq \tfrac12 c_j` in every voxel that moves: a curvature that is
at most a factor 2 too small is harmless, a curvature that is much too small
is not.  This criterion explains when :math:`2 \operatorname{diag}(\nabla^2
R)` works and when it fails (:doc:`curvature`).

Examples
--------

- :ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem.py` --
  MLEM and OSEM.
- :ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py` --
  MAP-EM and preconditioned gradient descent with log-cosh and relative
  difference priors (:class:`.PairwisePrior`).
- :ref:`sphx_glr_auto_examples_03_algorithms_03_run_majorizer_curvature.py` --
  MAP-EM with the RDP: majorizer versus :math:`2 \operatorname{diag}(H)`.
- :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py` --
  OS-MAP-EM and SAGA-EM with subsets.

References
----------

.. footbibliography::
