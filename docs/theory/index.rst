Theory
======

This section is a compact knowledge base for **model-based PET image
reconstruction with smooth priors**: what we optimise, why the algorithms
work, and the practical rules that make them work.  It is written for a new
PhD student and assumes only linear algebra and basic calculus.  Every page
points to the examples (where everything is implemented and visualised) and
to the API.

.. rubric:: Reading order

1. :doc:`problem` -- the forward model, the negative Poisson log-likelihood
   and smooth priors (quadratic, log-cosh, relative difference).
2. :doc:`mm` -- the majorize-minimize (MM) principle: MLEM, De Pierro's
   MAP-EM, and the condition under which an approximate curvature still gives
   descent.
3. :doc:`curvature` -- how to obtain the curvature of the prior: Hessian
   diagonal versus separable majorizer, for all three priors.
4. :doc:`preconditioners` -- diagonal preconditioners for gradient methods,
   the floor, the field-of-view mask.
5. :doc:`subset_algorithms` -- subsets, why OSEM does not converge, and the
   convergent variance-reduced methods (SVRG, SAGA-EM, sEM-VR), with their
   costs and memory.
6. :doc:`checklist` -- the things to remember, on one page.

Non-smooth priors (total variation and its variants) need different
algorithms (PDHG / SPDHG) and are not covered here; see
:ref:`sphx_glr_auto_examples_03_algorithms_02_run_pdhg_spdhg_dtv.py`.

.. rubric:: Notation

.. list-table::
   :widths: 25 75

   * - :math:`x \in \mathbb{R}^J_{\geq 0}`
     - image (activity), voxels :math:`j = 1, \dots, J`
   * - :math:`y \in \mathbb{N}^I`
     - measured data (counts), bins :math:`i = 1, \dots, I` (sinogram bins,
       incl. TOF bins, or listmode events)
   * - :math:`A \in \mathbb{R}^{I \times J}_{\geq 0}`
     - system matrix (projector incl. attenuation, normalisation, resolution
       model), elements :math:`a_{ij} \geq 0`
   * - :math:`s \in \mathbb{R}^I_{> 0}`
     - expected contamination (scatter and randoms)
   * - :math:`\bar y(x) = A x + s`
     - expected data
   * - :math:`S = A^T 1`
     - sensitivity image, :math:`S_j = \sum_i a_{ij}`
   * - :math:`D(x)`
     - data fidelity (negative Poisson log-likelihood)
   * - :math:`R(x)`, :math:`\beta`
     - prior and its weight
   * - :math:`\Phi(x) = D(x) + \beta R(x)`
     - objective function, minimised over :math:`x \geq 0`
   * - :math:`m`, :math:`A_k`, :math:`y_k`, :math:`s_k`, :math:`S_k`
     - number of subsets; the rows of subset :math:`k` and its sensitivity
       :math:`S_k = A_k^T 1`
   * - :math:`\odot`, fractions of vectors
     - element-wise product and division
   * - :math:`c(x) \in \mathbb{R}^J_{\geq 0}`
     - (separable) curvature of the prior, i.e. a diagonal matrix
       :math:`\operatorname{diag}(c)`

.. toctree::
   :maxdepth: 1
   :hidden:

   problem
   mm
   curvature
   preconditioners
   subset_algorithms
   checklist
