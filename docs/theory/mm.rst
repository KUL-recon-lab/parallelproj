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

By the concavity of the logarithm (Jensen's inequality with the weights
:math:`a_{ij} x_j / \bar y_i(x)`; the contamination enters with the weight
:math:`s_i / \bar y_i(x)`), the negative Poisson log-likelihood has the
separable majorizer

.. math::

    D(z) \leq \sum_j \bigl(S_j z_j - e_j(x) \log z_j\bigr) + \text{const},
    \qquad e(x) = x \odot A^T \frac{y}{\bar y(x)} = x \odot r(x).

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

- :ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem_svrg.py` --
  MLEM, OSEM and SVRG.
- :ref:`sphx_glr_auto_examples_03_algorithms_04_run_depierro.py` --
  De Pierro's MAP-EM with a quadratic prior.
- :ref:`sphx_glr_auto_examples_03_algorithms_09_run_rdp_majorizer.py` --
  MAP-EM with the RDP: majorizer versus :math:`2 \operatorname{diag}(H)`.

References
----------

.. footbibliography::
