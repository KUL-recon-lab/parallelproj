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
The same :math:`p` is used by SGD and SVRG (:doc:`subset_algorithms`).

The EM preconditioner and its extension
---------------------------------------

MLEM is the gradient step with :math:`p = x / S` (:doc:`mm`): the curvature
of the data term in voxel :math:`j` is approximated by :math:`S_j / x_j`
(the curvature of the EM surrogate near a solution).  Adding the curvature
:math:`c(x)` of the prior (:doc:`curvature`) gives

.. math::

    \boxed{\; p = \frac{\tilde x}{S + c(\tilde x) \odot \tilde x}
    = \frac{1}{S / \tilde x + c(\tilde x)} \;}

- For a weak prior (:math:`c\, x \ll S`) this is the EM preconditioner, for a
  strong prior it becomes :math:`1 / c`.
- :math:`c` should be the **separable majorizer** of the prior.  With the
  Hessian diagonal or :math:`2 \operatorname{diag}(\nabla^2 R)`, :math:`p`
  can be orders of magnitude too large in exactly the voxels where the prior
  is strongly curved (edges of an edge-preserving prior), and steps of size 1
  overshoot (:ref:`sphx_glr_auto_examples_03_algorithms_08_run_svrg_preconditioners.py`).
- :math:`\tilde x` is :math:`x` with a floor, see below.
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

    \tilde x = \max(x, \delta\, \bar x), \qquad \delta = 10^{-3},

with :math:`\bar x` the mean image value in the field of view, keeps every
voxel movable.  It changes practically nothing where things already worked (MLEM-type
updates with :math:`s > 0` rarely produce exact zeros either), and it is
used in the numerator *and* in the evaluation of the curvature.  Smoothing the
image before computing :math:`p` (a common heuristic) also removes the zeros,
but does not fix a curvature that is too small and does not make the steps
monotone (:ref:`sphx_glr_auto_examples_03_algorithms_09_run_rdp_majorizer.py`).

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

- :ref:`sphx_glr_auto_examples_03_algorithms_01_run_sgd_svrg.py`
- :ref:`sphx_glr_auto_examples_03_algorithms_08_run_svrg_preconditioners.py`
- :ref:`sphx_glr_auto_examples_03_algorithms_09_run_rdp_majorizer.py`
- :ref:`sphx_glr_auto_examples_04_listmode_algorithms_01_run_listmode_sgd_svrg.py`
