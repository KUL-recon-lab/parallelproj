Diagonal preconditioners
========================

Why precondition
----------------

A projected gradient step :math:`x^{+} = [x - \alpha \nabla \Phi(x)]_+`
with one scalar step size :math:`\alpha` is hopeless for PET: the curvature of
:math:`\Phi` varies by orders of magnitude between voxels (cold versus hot,
low versus high sensitivity, strongly versus weakly regularised).  A
**diagonal preconditioner** :math:`P = \operatorname{diag}(p)`, one step size
per voxel,

.. math::

    x^{+} = \bigl[x - p \odot \nabla \Phi(x)\bigr]_+ ,

works well if :math:`1/p_j` approximates the curvature of :math:`\Phi` in
voxel :math:`j`.  With a good :math:`p` the step size is simply 1, as in MLEM.
The same :math:`p` is used by SVRG with subsets (:doc:`subset_algorithms`).

The EM preconditioner and its extension
---------------------------------------

The preconditioner used throughout parallelproj is

.. math::

    \boxed{\; p = \frac{\underline{x}}{S + c(\underline{x}) \odot \underline{x}}
    = \frac{1}{S / \underline{x} + c(\underline{x})} \;}

with the sensitivity image :math:`S = A^T 1`, the curvature :math:`c` of the
prior (:doc:`curvature`, including :math:`\beta`) and :math:`\underline{x}`, the
image with a small floor (below).  It follows in four steps.

**1. A diagonal preconditioner is an inverse curvature.**  Approximate
:math:`\Phi` around :math:`x` by a *separable* quadratic model, one
curvature :math:`h_j > 0` per voxel:

.. math::

    \Phi(z) \approx \Phi(x) + \nabla \Phi(x)^T (z - x)
    + \tfrac12 \sum_j h_j (z_j - x_j)^2 .

Every voxel is a 1D parabola; its minimum is at
:math:`z_j = x_j - \nabla_j \Phi(x) / h_j`.  This *is* the preconditioned
step with step size 1 and :math:`p_j = 1 / h_j`.  So the question "which
:math:`p`?" is the question "which curvature :math:`h_j` does :math:`\Phi`
have in voxel :math:`j`?".  If :math:`h` is too small, the step overshoots;
if it is too large, the step is too short.

**2. Curvatures of a sum add.**  :math:`\Phi = D + \beta R`, and the second
derivative of a sum is the sum of the second derivatives, so

.. math::

    h_j = h^D_j + c_j ,

a curvature for the data term plus one for the prior.  (The same holds for
upper bounds: the sum of a quadratic upper bound of :math:`D` and one of
:math:`\beta R` is an upper bound of :math:`\Phi`, with the summed
curvature.)  The two can be chosen separately.

**3. The curvature of the data term: S / x.**  The exact diagonal of the
Hessian, :math:`\partial^2 D / \partial x_j^2 = \sum_i a_{ij}^2 y_i / \bar
y_i^2`, needs an extra projection with the squared system matrix (not
available for all projectors) and, like every Hessian, it describes
:math:`D` only locally.  MLEM gives a cheaper and more robust choice
(:doc:`mm`): the EM surrogate of :math:`D` in voxel :math:`j`,
:math:`q_j(z) = S_j z - e_j \log z` with :math:`e = x \odot A^T(y / \bar y)`,
has the curvature :math:`e_j / z^2`.  At its own minimum
:math:`z_j = e_j / S_j` this is :math:`S_j / z_j`, and near a fixed point of
MLEM (:math:`z \approx x`) it is :math:`S_j / x_j`.  With
:math:`h^D_j = S_j / x_j` and no prior, the step is

.. math::

    x - \frac{x}{S} \odot \Bigl(S - A^T \frac{y}{\bar y}\Bigr)
    = \frac{x}{S} \odot A^T \frac{y}{\bar y},

**exactly the MLEM update**.  This is why :math:`x / S` is called the EM
preconditioner: it inherits the behaviour of MLEM -- large steps in hot
voxels, small steps in cold ones, no overshoot for the data term.

**4. Add the curvature of the prior.**  With
:math:`h_j = S_j / x_j + c_j(x)`,

.. math::

    p_j = \frac{1}{S_j / x_j + c_j} = \frac{x_j}{S_j + c_j x_j} .

The larger of the two curvatures dominates, like two springs pulling on the
same voxel: for a **weak prior** (:math:`c_j x_j \ll S_j`) this is the EM
preconditioner :math:`x_j / S_j`; for a **strong prior**
(:math:`c_j x_j \gg S_j`) it becomes :math:`1 / c_j`, the step that
minimises the quadratic majorizer of the prior alone.  In between, the
step length is shortened just enough where the prior is strongly curved
(e.g. across an edge of an edge-preserving prior), and left at the EM step
length where it is not.

**Relation to MAP-EM.**  De Pierro's MAP-EM (:doc:`mm`) minimises, per voxel,
the surrogate

.. math::

    Q_j(z) = S_j z - e_j \log z + \beta \nabla_j R(x)\, (z - x_j)
    + \tfrac12 c_j (z - x_j)^2

exactly.  At :math:`z = x_j` its slope is :math:`\nabla_j \Phi(x)` and its
curvature is :math:`e_j / x_j^2 + c_j = r_j / x_j + c_j` with
:math:`r = A^T (y / \bar y)`, so **one Newton step** on :math:`Q_j` is
:math:`x_j - x_j \nabla_j\Phi(x) / (r_j + c_j x_j)`.  The preconditioned
gradient step is this Newton step with :math:`r_j` replaced by :math:`S_j`
(equal at an MLEM fixed point; :math:`S` makes the step exactly MLEM for
:math:`\beta = 0`).  The two algorithms therefore behave almost identically
(:ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py`):
MAP-EM solves the 1D problems exactly and is guaranteed to decrease
:math:`\Phi`; the gradient step only needs :math:`\nabla \Phi`, which makes
it the building block of SVRG with subsets (:doc:`subset_algorithms`).

Practical points:

- :math:`c` should be the **separable majorizer** of the prior (step 1: a
  curvature that is too small makes the step too long).  With the
  Hessian diagonal or :math:`2 \operatorname{diag}(\nabla^2 R)`, :math:`p`
  can be orders of magnitude too large in exactly the voxels where the prior
  is strongly curved (edges of an edge-preserving prior), and steps of size 1
  overshoot (:ref:`sphx_glr_auto_examples_03_algorithms_03_run_majorizer_curvature.py`).
- :math:`\underline{x}` is :math:`x` with a floor, see below.
- :math:`p` is recomputed only occasionally (e.g. at the anchor points of
  SVRG), since it changes slowly.

:func:`.diagonal_em_preconditioner` sets up :math:`p` (with the floor and a
mask); its ``curvature`` argument takes a prior (its majorizer is used) or any
callable.

The floor
---------

Without a floor, :math:`p_j \propto x_j`: a voxel that a projected step sets
to exactly 0 has :math:`p_j = 0` and **can never leave 0 again**, even if the
solution is positive there.  Overshooting steps that are clipped to 0 happen
in practice -- in low-sensitivity regions (the axial ends of the scanner),
at low counts, at sharp edges -- and with
:math:`2 \operatorname{diag}(\nabla^2 R)` already for the RDP with
:math:`\gamma = 2`.  The floor

.. math::

    \underline{x} = \max(x, \eta\, \langle x \rangle), \qquad \eta = 10^{-3},

with :math:`\langle x \rangle` the mean of :math:`x` over the field of view, keeps every
voxel movable.  It changes practically nothing where things already worked (MLEM-type
updates with :math:`s > 0` rarely produce exact zeros either), and it is
used in the numerator *and* in the evaluation of the curvature.  Smoothing the
image before computing :math:`p` (a common heuristic) also removes the zeros,
but does not fix a curvature that is too small and does not make the steps
monotone (:ref:`sphx_glr_auto_examples_03_algorithms_03_run_majorizer_curvature.py`).

The mask
--------

Voxels that no line of response intersects have :math:`S_j = 0`; their value
is not determined by the data.  Set :math:`p_j = 0` there (and start with
:math:`x_j = 0`), e.g. with the field-of-view mask of the projector
(:meth:`.RegularPolygonPETProjector.fov_mask`), or by default
:math:`S_j > 0`.

Variants
--------

- **Transmission** (attenuation) reconstruction uses the same idea with the
  curvature of the transmission log-likelihood: :math:`p = 1 / (c_{\rm data}
  + c)`, without the factor :math:`x` (see the transmission examples, e.g.
  :ref:`sphx_glr_auto_examples_05_transmission_02_run_maptr.py`).
- **Subsets**: use the full sensitivity :math:`S` (not :math:`S_k`) in
  :math:`p`, since the variance-reduced subset gradients estimate the
  gradient of the *full* objective.

Examples
--------

- :ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py`
- :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`
- :ref:`sphx_glr_auto_examples_03_algorithms_03_run_majorizer_curvature.py`
- :ref:`sphx_glr_auto_examples_04_listmode_algorithms_00_run_listmode_svrg_saga_em.py`
