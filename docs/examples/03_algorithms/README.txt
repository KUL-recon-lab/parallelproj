Reconstruction: sinogram data
-----------------------------

A tour of reconstruction algorithms for the (regularised) Poisson problem,
all built on the data-fidelity and prior objects in ``parallelproj.functions``.
Start with MLEM and OSEM and filtered back projection, continue with MAP-EM
with smooth priors (:class:`.PairwisePrior`), the curvature of the prior,
and subset methods that converge (SVRG, SAGA-EM); then PDHG / SPDHG with a
non-smooth prior, the effect of TOF on variance, memory-mapped OSEM, the
modes of the Poisson log-likelihood, and resolution models in image and
sinogram space.  The background is in the
:doc:`Theory </theory/index>` section.
