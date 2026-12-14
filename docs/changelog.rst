Changelog
=========

3.x
---

3.0.0 (unreleased)
^^^^^^^^^^^^^^^^^^

Breaking changes
~~~~~~~~~~~~~~~~

No public functions, classes or methods were removed or renamed, and all
signature changes are new optional arguments.  The following changes of
**behaviour** can break code written for 2.x:

- **Objective values of the Poisson log-likelihoods.**
  :class:`.NegPoissonLogL` returns the Poisson deviance: its value differs
  from 2.x by the constant :math:`\sum_i y_i \log y_i - y_i`;
  :class:`.NegPoissonLogLListmode` differs by :math:`-N_\text{ev}` (the number
  of events).  Gradients, Hessians, proximal operators and minimisers are
  unchanged; stored or compared *absolute* objective values (reference values,
  logged curves, stopping rules) change.  Both are summed in float64.
- **parallelproj-core >= 3.0 is required, and TOF projections change
  slightly**: the Gaussian TOF kernel is truncated inside a TOF bin and
  normalised to unit weight (single bin weights change by up to ~1e-3 near the
  window edges, the sum over the TOF bins equals the non-TOF projection), a
  listmode event gets exactly the value of its TOF sinogram bin, and all TOF
  projectors use tabulated kernels (a Gaussian ``sigma_tof`` differs from the
  closed form by < 1e-6).  Tight comparisons with 2.x TOF results break.
- **GPU projections are asynchronous** on the current CUDA stream of their
  arrays.  Results are unchanged and reading a result waits for it, but
  hand-written timing code must synchronise (``torch.cuda.synchronize()``,
  ``cupy.cuda.Device().synchronize()``) before reading the clock.
- The TOF unlisting helpers and ``show_tof_bins`` accept only a scalar
  ``tofcenter_offset`` (``NotImplementedError`` for the new per-LOR offsets).
- ``RegularPolygonPETLORDescriptor`` rejects an odd number of LOR endpoints
  per ring and a negative ``radial_trim`` (``ValueError``), and the mashing
  and axial compression operators give different (corrected) results, see
  *Bug fixes*.
- :class:`.TOFParameters` is immutable (frozen dataclass; use
  :func:`dataclasses.replace`), compares array fields element-wise and is no
  longer hashable; ``num_tofbins`` is stored as ``int`` and non-integer,
  infinite or NaN values of ``num_tofbins``, ``tofbin_width`` and
  ``num_sigmas`` raise ``ValueError``.  Projector inputs of the wrong shape
  raise ``ValueError`` (see *Bug fixes*).
- ``GaussianFilterOperator`` rejects keyword arguments for which it is not a
  self-adjoint linear operator (``mode="nearest"`` / ``"mirror"``,
  ``order != 0``, ``cval != 0``, ``output``), and
  ``C2AffineObjective.hessian_diag`` raises ``NotImplementedError`` for a
  non-separable inner function.  Custom separable :class:`.C2Function`
  subclasses used inside a :class:`.C2AffineObjective` must set
  :attr:`.C2Function.is_separable` for ``hessian_diag``.
- **Deprecated** (still working, with a ``DeprecationWarning``):
  ``C2Function.hessian_diag_vec_prod`` (use
  :meth:`.C2Function.hessian_vec_prod`) and subclasses implementing
  ``_hessian_diag_vec_prod`` (implement ``_hessian_vec_prod`` and
  ``_hessian_diag``).
- **Removed from the private, examples-only** ``parallelproj._examples_utils``:
  ``neighbor_offsets``, ``neighbor_difference_and_sum``, ``neighbor_product``,
  ``SmoothFunction``, ``SmoothFunctionWithDiagonalHessian`` and ``RDP`` (use
  :class:`.NeighbourDifference` and :class:`.RelativeDifferencePrior` /
  :class:`.PairwisePrior`).

New features
~~~~~~~~~~~~

- **pip install** (`#218 <https://github.com/KUL-recon-lab/parallelproj/issues/218>`_,
  `#219 <https://github.com/KUL-recon-lab/parallelproj/issues/219>`_):
  parallelproj is published on PyPI.  The extras ``[cpu]``, ``[cuda12]`` and
  ``[cuda13]`` install the compiled backend (the ``parallelproj-core*`` wheels
  of libparallelproj) and the runtime dependencies, see
  :ref:`installation-pip`.  conda-forge stays the recommended route.  Without
  a backend (or without NumPy), ``import parallelproj`` raises an
  ``ImportError`` that lists the install commands; with more than one backend
  wheel installed it warns.  Releases are uploaded to PyPI automatically by
  ``.github/workflows/pypi.yml`` (trusted publishing).
- **Sinogram-based, shift-variant resolution models:** new
  :class:`.SinogramResolutionOperator` (`#220
  <https://github.com/KUL-recon-lab/parallelproj/issues/220>`_), the
  :math:`R_{\mathrm{sino}}` in :math:`A = M R_{\mathrm{sino}} P R_{\mathrm{img}}`.
  It applies a dense radial kernel matrix (the same for all views; one for
  all planes or one per plane group, e.g. for the polar-angle dependence in
  long axial FOV scanners) and axial kernel matrices per plane group
  (segment; planes of different segments are never mixed), works for non-TOF and TOF sinograms (the same
  spatial kernel for every TOF bin), for all sinogram axis orders, view
  subsets, and both sinogram LOR descriptors, and has an exact adjoint.
  New example
  :ref:`sphx_glr_auto_examples_03_algorithms_09_run_resolution_models.py`:
  reconstruction of noise-free 200 ps TOF data of an 80 cm scanner with a
  small and a wider image-based Gaussian, and with image + sinogram
  resolution models (point sources at increasing distance from the centre).
- **Resolution of MAP reconstruction:** new module
  :mod:`parallelproj.resolution` (part of `#208
  <https://github.com/KUL-recon-lab/parallelproj/issues/208>`_).
  :func:`.lir_spectra` and :func:`.predicted_resolution` predict the
  resolution of a MAP reconstruction from a local Fourier analysis of the
  Fisher information and the prior Hessian (one forward and one back
  projection per voxel); :func:`.beta_for_target_resolution` chooses
  :math:`\beta` for a target resolution; :func:`.measured_resolution`
  measures the resolution of a probe response; :func:`.approximate_fisher_diagonal`
  and :func:`.kappa_for_uniform_resolution` give spatially variant prior
  weights :math:`\kappa` for uniform resolution with a quadratic prior or
  the relative difference prior (then :math:`\beta` is unit-free).
  Resolution is quoted as the FWHM of the Gaussian with the same MTF50
  (:func:`.mtf50_fwhm`).  :func:`.gaussian_filter_transfer` is the
  transfer function of the (sampled) filter of
  :class:`.GaussianFilterOperator`, for the ``post_filter`` of
  :func:`.predicted_resolution`, and :func:`.post_filter_for_target_resolution`
  chooses the FWHM of a Gaussian post-filter for a target resolution.
  ``measure="halfmax"`` (:func:`.halfmax_fwhm`) quotes the resolution as the
  full width at half maximum of the response profiles instead, and
  :func:`.axial_weight_for_isotropic_resolution` chooses the weight of the
  axial prior pairs for the same resolution along z as transaxially.
  Resolution models of the scanner: :func:`.doi_radial_kernel` (radial
  kernel matrix of the depth-of-interaction (parallax) blurring of crystals
  without DOI measurement, plus an optional Gaussian, for
  :class:`.SinogramResolutionOperator`), :func:`.mean_interaction_depth`
  and :func:`.sinogram_radial_positions`.

- **Tabulated TOF kernels and per-LOR TOF parameters.** (`#166
  <https://github.com/KUL-recon-lab/parallelproj/issues/166>`_)

  - new :class:`.TOFKernel`: a TOF kernel given as a table of its cumulative
    distribution, built with ``TOFKernel.gaussian``, ``TOFKernel.from_pdf`` or
    ``TOFKernel.from_cdf``. Non-Gaussian (measured, asymmetric, with tails)
    kernels are passed as ``TOFParameters(..., kernel=k, kernel_scale=s)``
    instead of ``sigma_tof``;
  - ``sigma_tof`` / ``kernel_scale`` and ``tofcenter_offset`` can be given per
    LOR (sinogram projectors: one value per LOR of the LOR descriptor;
    listmode: per event). Scalars cost nothing extra;
  - the sinogram and listmode projectors **always use the tabulated TOF
    projectors** of parallelproj-core. A Gaussian ``sigma_tof`` becomes a
    2001-point table of the normal CDF; projections differ from the closed-form
    Gaussian by < 1e-6 (relative to the maximum). The listmode forward
    projection uses 256 CUDA threads per block (faster with the table, #165).

- **STIR Interfile projection data:** :func:`.read_projdata`. (part of `#208
  <https://github.com/KUL-recon-lab/parallelproj/issues/208>`_) Reads STIR
  projection data (``.hs``) of cylindrical scanners -- non-arc-corrected,
  non-TOF or TOF, mashed views, any ring-difference range per segment (span,
  GE layout) -- into a :class:`.TabulatedSinogramLORDescriptor` (LORs in mm,
  computed with STIR's formulas from the header values only), the
  :class:`.TOFParameters` (mashed bin width, :math:`\sigma` from the timing
  resolution, truncation at :math:`4\sigma` as STIR) and the data, reordered
  from STIR's ``[TOF][segment][view][axial][tangential]`` to the fast ``VRP``
  layout with the TOF axis last.  Optionally a view subset only (``views``)
  or a ``.npy`` memmap cache (``cache_dir``) for large data sets.
  :attr:`.ImageGeometry.gantry_origin` gives the image origin in the frame of
  these LORs.  ``scripts/check_stir_projdata.py`` checks the geometry against
  real data (forward projection of the reference image vs. the prompts, and a
  perturbation scan) and, optionally, bin by bin against a STIR forward
  projection.

- **STIR projection data of BlocksOnCylindrical scanners:** :func:`.read_projdata`.
  (part of `#208 <https://github.com/KUL-recon-lab/parallelproj/issues/208>`_)
  Also reads non-TOF, span-1, unmashed projection data of STIR's
  ``BlocksOnCylindrical`` geometry (e.g. the NeuroLF): crystal positions on
  flat blocks computed with STIR's ``GeometryBlocksOnCylindrical`` formulas
  from the header, the LOR of a bin connecting the centres of its two
  crystals.  Identical to STIR 6.3's LORs (to 0.003 mm) and forward
  projections.

- **Examples with real data: PETRIC.** (part of `#208
  <https://github.com/KUL-recon-lab/parallelproj/issues/208>`_) A new
  gallery section reconstructs the data sets of the PETRIC challenges (1 and
  2, non-TOF and TOF) without STIR: reading the data and checking the
  forward model; early-stopped post-smoothed OSEM and PETRIC's MAP problem
  (Poisson + relative difference prior with STIR's parameters converted to
  parallelproj units), solved with a few epochs of SVRG with the diagonal EM
  preconditioner plus the majorizer curvature of the prior (without it, SVRG
  diverges on the mMR data) and the decaying step size of the winning PETRIC
  2 submission, started from the OSEM image: below PETRIC's thresholds after
  5 epochs (28 subsets) on the default data set.  Gallery section ``08_petric``, after ``07_resolution``.
  Default data set: the Siemens mMR NEMA IQ phantom of PETRIC 1 (non-TOF,
  :math:`3.2 \cdot 10^7` prompts, no visible errors of the detector
  normalisation).  The data example also shows the residuals between the
  data and the model of the reference image, summed over planes and views:
  they reveal systematic errors of the PETRIC correction factors
  (normalisation, attenuation of the PET/MR bed).  The examples need a downloaded data set
  (``scripts/download_petric_data.py``) and are not run when the
  documentation is built.  ``scripts/compare_stir_forward_projection.py``
  compares STIR's (>= 6.3) forward projection of a data set's image with
  parallelproj's, bin by bin and segment by segment.

- **STIR Interfile images: new module ``parallelproj.io.interfile``.** (part of
  `#208 <https://github.com/KUL-recon-lab/parallelproj/issues/208>`_)
  :func:`.read_image` reads 3D single-frame STIR Interfile images (``.hv``
  header + raw data; float or integer, either byte order, data offset, image
  scaling factor) and returns them in parallelproj's axis order ``(x, y, z)``
  (STIR stores ``[z][y][x]``; the scanner axis last is also the fastest layout
  for projections), with an :class:`.ImageGeometry` (shape, voxel size, first
  pixel offset).  :func:`.write_image` writes images back in STIR's format,
  :func:`.read_header` parses any Interfile header.  Unsupported keys raise an
  error instead of being guessed.  Projection data (``.hs``) follow.

- **Tabulated sinogram LOR descriptor.** (part of `#208
  <https://github.com/KUL-recon-lab/parallelproj/issues/208>`_) New
  :class:`.TabulatedSinogramLORDescriptor`: a sinogram described by tables of
  its LOR endpoints in mm -- transaxial endpoints per (view, radial bin), axial
  endpoints per plane (the LORs of a sinogram are separable).  It describes
  sinograms of any scanner whose LORs can be tabulated (e.g. data preprocessed
  by STIR, with mashed views, arbitrary axial compression or detectors in
  blocks) and works with :class:`.RegularPolygonPETProjector` (non-TOF, TOF,
  view subsets, ``fov_mask``).  :meth:`.TabulatedSinogramLORDescriptor.from_lor_descriptor`
  tabulates a :class:`.RegularPolygonPETLORDescriptor` (identical LORs and
  projections).  Its default sinogram order is ``VRP``: in the new benchmark
  ``benchmarks/05_sinogram_order_petric_scanners.py`` (mMR- and Vision-600-like
  geometries, GPU), orders with the planes innermost and the scanner axis as
  the last image axis were up to 21x faster than the others.  The sinogram
  axis logic of :class:`.RegularPolygonPETLORDescriptor` moved into a shared
  private mixin (no change in behaviour); it has a new ``symmetry_axis``
  property.

- **MAP-EM and preconditioned gradient descent example; preconditioner
  theory.** The sinogram example 02 (now
  :ref:`sphx_glr_auto_examples_03_algorithms_02_run_map_em_pgd.py`) compares
  De Pierro's MAP-EM with preconditioned gradient descent (preconditioner
  :func:`.diagonal_em_preconditioner`, step size 1) for the log-cosh and the
  relative difference prior; the quadratic prior was dropped to shorten the
  example.  The reference optimum comes from an independent solver,
  L-BFGS-B on variables scaled with the square root of the same
  preconditioner (restarted with a fresh scaling every 50 evaluations).  The theory page :doc:`/theory/preconditioners` derives the
  preconditioner :math:`\tilde x / (S + c(\tilde x)\, \tilde x)` step by
  step (inverse curvature of a separable model, curvatures add, the EM
  curvature :math:`S/x`, adding the prior) and shows that the preconditioned
  gradient step is one Newton step on De Pierro's MAP-EM surrogate.

- **Precomputed RDP majorizer tables ship with parallelproj.** (`#205
  <https://github.com/KUL-recon-lab/parallelproj/issues/205>`_) The tables of
  :math:`H(r, t; \gamma)` used by :class:`.RelativeDifferencePotential` /
  :class:`.RelativeDifferencePrior` for
  :math:`\gamma \in \{0, 1, 2, 4, 8, 16, 32\}` (default 33 x 33 nodes) are
  included as ``parallelproj/_rdp_tables.json`` (150 KB; metadata, index
  layout and one table per :math:`\gamma`, readable from any language).
  These values no longer need the ~20 s computation on first use; other
  values of :math:`\gamma` are computed and cached on disk as before.  The
  file is only used if its metadata (table version, grid, margin rule, solver
  settings) match the code; ``scripts/build_rdp_tables.py`` regenerates it.
  The documentation build no longer prebuilds RDP tables, and the curvature
  example uses :math:`\gamma = 32` instead of 20, so that no example computes
  a table.

- **Reconstruction examples restructured.** (`#195
  <https://github.com/KUL-recon-lab/parallelproj/issues/195>`_) The sinogram
  reconstruction gallery has 9 instead of 11 examples, in a learning order,
  and all MAP examples use :class:`.PairwisePrior`:

  - 00 MLEM and OSEM (short; why OSEM does not converge), 01 FBP, 02 MAP-EM
    with a smooth prior (quadratic, log-cosh, RDP), 03 why the curvature of
    the prior must be a majorizer (RDP with :math:`\gamma` = 4 versus 20,
    :math:`\kappa`, preconditioner floor, log-cosh), 04 subset methods that
    converge (SVRG and SAGA-EM against OS-MAP-EM, RDP with
    :math:`\gamma` = 4, 3D TOF), 05 PDHG / SPDHG with DTV, 06 TOF variance,
    07 memory-mapped OSEM, 08 NegPoissonLogL modes;
  - listmode: 00 listmode SVRG and SAGA-EM with the RDP, compared with
    sinogram SVRG, with a check that the listmode and sinogram
    log-likelihoods differ by a constant and have the same gradient (replaces
    the listmode MLEM / OSEM / SVRG and the listmode SGD / SVRG examples);
    01 listmode SPDHG (renamed);
  - transmission (MAPTR, MLAA): log-cosh via
    ``PairwisePrior(LogCoshPotential(delta), ...)``;
  - shorter documentation build: the RDP majorizer tables are built once
    before the examples run, and the CPU budgets of the reconstruction
    examples are smaller;
  - removed: the SVRG preconditioner comparison (its core, the majorizer
    and the floor, is in example 03) and the 2D RDP subset example (replaced
    by example 04); example files were renamed, so links to the old example
    pages change;
  - Theory: the EM surrogate is derived step by step with Jensen's
    inequality; SAGA-EM fills its store at the start image (filling it during
    the OSEM warm start was slower and erratic in 3D).

- **PairwisePrior: one class for the quadratic, log-cosh and relative
  difference priors.** (`#198
  <https://github.com/KUL-recon-lab/parallelproj/issues/198>`_, `#196
  <https://github.com/KUL-recon-lab/parallelproj/issues/196>`_)

  - new :class:`.PairwisePrior`: :math:`\sum_{(j,k)} w_{jk} \psi(x_k,
    x_j)` over the pairs of a :class:`.NeighbourDifference`, with the pair
    potentials :class:`.QuadraticPotential`, :class:`.LogCoshPotential` and
    :class:`.RelativeDifferencePotential` (or any :class:`.PairPotential`:
    value, derivatives and the curvature of an isotropic quadratic majorizer);
    value, gradient, Hessian-vector product, Hessian diagonal and separable
    majorizer are implemented once;
  - pair weights: distance weights of the neighbourhood x
    :math:`\kappa_j \kappa_k` (new ``kappa`` voxel map, formed on the fly)
    x optional per-pair ``weights``;
  - all methods loop over the neighbour offsets: the **peak memory is a few
    images, independent of the neighbourhood** (RDP, 3D, full 3 x 3 x 3
    neighbourhood: majorizer 273 -> 12 images, gradient 119 -> 10 images,
    also about 2x faster); benchmark ``benchmarks/04_pairwise_prior_memory.py``;
  - :class:`.RelativeDifferencePrior` is a :class:`.PairwisePrior` with the
    :class:`.RelativeDifferencePotential` (same constructor, new ``kappa``
    argument); its ``diff_op`` must be a :class:`.NeighbourDifference` or a
    :class:`.FiniteForwardDifference`;
  - new :meth:`.NeighbourDifference.pair_slices`.

- **Neighbourhoods with distance weighting for the priors.** (`#194
  <https://github.com/KUL-recon-lab/parallelproj/issues/194>`_)

  - new :class:`.NeighbourDifference` operator: differences
    :math:`x_{j + o_k} - x_j` for a configurable set of neighbour offsets
    (``"axis"``, ``"full"`` 3^d - 1 neighbourhood, ``"radius"``, explicit
    offsets, optionally restricted to some axes), every pair once (as in
    STIR), with ``adjoint`` and the ``abs_*`` methods; ``"axis"`` equals
    :class:`.FiniteForwardDifference`;
  - optional distance weighting (``"inverse"``, ``"inverse_squared"``) with
    the neighbour distances for non-isotropic voxels, available as
    ``offset_weights`` / ``pair_weights(x)``;
  - :class:`.RelativeDifferencePrior` uses the distance weights of its
    ``diff_op`` automatically (the value with the full 3 x 3 x 3 neighbourhood
    and inverse-distance weights equals STIR's RDP);
  - :class:`.LogCosh` has element-wise ``weights`` (value, derivatives and
    majorizer), so that weighted log-cosh priors of neighbour differences are
    ``C2AffineObjective(LogCosh(..., weights=D.pair_weights(x)), D)``
    (:class:`.HalfSquaredL2Deviation` already had weights);
  - the RDP example with angular subsets uses the full neighbourhood with
    inverse-distance weights;
  - removed the examples-only helpers ``neighbor_offsets``,
    ``neighbor_difference_and_sum``, ``neighbor_product``, ``SmoothFunction``
    and ``RDP`` from ``parallelproj._examples_utils``.

- **Relative difference prior with a separable majorizer.** (`#192
  <https://github.com/KUL-recon-lab/parallelproj/issues/192>`_)

  - new :class:`.RelativeDifferencePrior` (:math:`\sum_{(j,k)} w_{jk}
    (x_j - x_k)^2 / (x_j + x_k + \gamma |x_j - x_k| + \varepsilon)`, every
    pair counted once as in STIR, for :math:`x \geq 0`), a
    :class:`.C2Function` with value, gradient, Hessian-vector product and
    Hessian diagonal. The neighbour pairs come from a difference operator
    (default :class:`.FiniteForwardDifference`, i.e. the axis neighbours);
    per-pair weights :math:`w_{jk}` allow e.g. the :math:`\kappa_j \kappa_k`
    weights of Tsai et al. (:meth:`.RelativeDifferencePrior.kappa_weights`) or
    anatomical weights;
  - :meth:`.RelativeDifferencePrior.separable_majorizer_curvature`: the
    optimal curvature of the isotropic quadratic majorizer of every pair,
    :math:`H(r, t; \gamma) / (x_j + x_k + \varepsilon)` with
    :math:`r = \min/\max` and :math:`t = \varepsilon / (x_j + x_k)`. The
    function :math:`H` does not depend on :math:`\varepsilon`; it is computed
    numerically, tabulated once per :math:`\gamma` (33 x 33 nodes in
    :math:`r` and :math:`\log_{10} t`, about 15 s, cached on disk in
    ``~/.cache/parallelproj`` or ``$PARALLELPROJ_CACHE_DIR``) and includes a
    safety margin (at least 1.5 %) measured on a 2x refined grid. Unlike
    :math:`2\,\operatorname{diag}(H)`, which can be many orders of
    magnitude too small next to a much colder voxel, it majorizes the prior
    everywhere;
  - new :func:`.diagonal_em_preconditioner`: the preconditioner
    :math:`\tilde x / (A^T 1 + c(\tilde x)\, \tilde x)` of the SGD / SVRG
    examples with a **floor** :math:`\tilde x = \max(x, 10^{-3} \bar x)`,
    so that voxels set to 0 by a step are not stuck at 0. The SGD / SVRG
    examples (sinogram and listmode) and the preconditioner comparison use it;
  - new example :ref:`sphx_glr_auto_examples_03_algorithms_03_run_majorizer_curvature.py`;
  - new example (2D projector, angular subsets; replaced in 3.0 by the 3D
    TOF example :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`):
    subset methods that converge (SVRG, and MAP-EM with variance-reduced
    statistics: sEM-VR of Chen et al. 2018 and a SAGA-type MAP-EM) with the
    RDP;

- **New "Theory" section in the documentation**: the reconstruction problem
  (Poisson log-likelihood and smooth priors), majorize-minimize (MLEM,
  MAP-EM), the curvature of the prior (Hessian diagonal versus separable
  majorizer), diagonal preconditioners (floor, mask) and convergent subset
  algorithms (SVRG, SAGA-EM, sEM-VR) with their costs, plus a one-page
  checklist.

Bug fixes
~~~~~~~~~

- **``SinogramMashingOperator`` put oblique planes into the mirror segment**
  (`#227 <https://github.com/KUL-recon-lab/parallelproj/issues/227>`_): the
  fine ring pair ``(s, e)`` went to the coarse plane ``(e // M, s // M)``, so
  even ``transaxial_factor = axial_factor = 1`` was not the identity.  The
  coarse plane now follows the orientation of the coarse LOR (``(s // M,
  e // M)``, or ``(e // M, s // M)`` for the few transaxial bins whose coarse
  LOR runs the other way), and for those bins the TOF axis is reversed.
  Mashed sinograms of axially non-uniform objects change; in the
  detector-mashing example the difference between the exact mashed model and
  the coarse projector drops from about 10 % to about 4 %.
- **Companion descriptors keep the sinogram layout** (#227):
  ``SinogramAxialCompressionOperator.out_lor_descriptor`` and
  ``SinogramMashingOperator.coarse_lor_descriptor`` dropped
  ``lor_endpoint_order`` and ``view0_shift``, so projectors built on them did
  not match the compressed / mashed data (rotated views, reversed TOF bins).
- **Axial compression of a segment-restricted span-1 sinogram** (#227) gave
  NaN in ``mode="average"`` and an infinite ``norm()``.  The output now keeps
  only the target segments that the input fills; partially filled target
  segments raise a ``ValueError`` that names the span-1 segments to select.
- **Unlisting with ``LOREndpointOrder.END_START``**
  (`#228 <https://github.com/KUL-recon-lab/parallelproj/issues/228>`_):
  ``regular_polygon_events_to_sinogram`` looked up the Michelogram plane with
  the descriptor's swapped start/end rings, so every oblique event landed in
  the mirror segment.  The ``plane_segment`` docstring now states that the
  segment sign follows the Michelogram's ring order.
- **Sinogram to listmode with a views subset** (#228):
  ``convert_sinogram_to_crystal_index_events`` / ``convert_sinogram_to_listmode``
  ignored the projector's ``views``; with ``views=[5]`` one count became one
  event per view of the descriptor.  They now use the crystal pairs of the
  projected views and require a sinogram of the projector's ``out_shape``
  (``ValueError`` otherwise).
- **TOF windows of more than 64 bins were truncated silently**
  (`#229 <https://github.com/KUL-recon-lab/parallelproj/issues/229>`_): the
  backend evaluates at most 64 TOF bins per image plane and truncates and
  renormalizes wider kernels, warning only for CPU arrays.
  :class:`.TOFParameters` now warns on creation on every device; the new
  :attr:`.TOFParameters.tof_window_bins` gives the window size and
  :func:`parallelproj.tof.tof_max_window_bins` the limit.
- **Toggling ``RegularPolygonPETProjector.tof``** (#229) did not update
  ``out_shape``, so the next projection failed.
- **Projector inputs** (#229): the projectors passed their inputs unchanged
  to the backend, which accepts only C-contiguous float32 arrays, so float64
  or non-contiguous (e.g. transposed) arrays failed with an opaque backend
  error, and with them ``LinearOperator.norm()`` and the default
  ``adjointness_test()`` (float64) of every projector.  Inputs are now cast
  to float32 and made contiguous (outputs stay float32), a wrong shape raises
  ``ValueError`` and complex input ``TypeError``.  ``ListmodePETProjector``
  casts the event coordinates to float32 and ``event_tofbins`` to ``int16``
  (integer dtypes only, values in the ``int16`` range).  ``norm()`` has a new
  ``dtype`` argument.
- **``TOFParameters`` validation** (#229): ``num_tofbins=27.0`` was stored as
  a float and infinite ``tofbin_width`` / ``num_sigmas`` were accepted;
  ``==`` failed for per-LOR array fields; ``get_tof_parameters_G1/G2(kernel=...)``
  raised because they always set the default ``sigma_tof``.
- **``EqualBlockPETProjector(num_chunks=...)``** (#229): ``0`` raised
  ``ZeroDivisionError`` and negative values returned zeros; ``num_chunks``
  must now be an integer ``>= 1`` (``ValueError``).
- **``build_bin_to_class``** (#227) returned uninitialised memory for bins in
  no class; it now raises ``ValueError`` unless the classes partition the
  bins.
- **``RegularPolygonPETLORDescriptor`` validation** (#227): an odd number of
  LOR endpoints per ring (which produced zero-length LORs and left others
  out) and a negative ``radial_trim`` now raise ``ValueError``; an odd number
  of polygon sides warns (the central radial bin does not pass through the
  centre and the radial sinogram symmetries do not hold).
- **``GaussianFilterOperator`` was not self-adjoint for some keyword
  arguments** (`#230 <https://github.com/KUL-recon-lab/parallelproj/issues/230>`_):
  all keywords were forwarded to ``gaussian_filter`` with the adjoint equal to
  the forward application, which is wrong for ``mode="nearest"`` /
  ``"mirror"`` (adjointness errors of up to 3 %), derivative filters
  (``order != 0``, also not non-negative) and ``cval != 0`` (affine).  These
  now raise ``ValueError`` (unknown keywords ``TypeError``).
- **``C2AffineObjective.hessian_diag`` with a non-separable inner function**
  (#230), e.g. a :class:`.PairwisePrior` of :math:`Ax`, returned
  :math:`|A|^{2T} \operatorname{diag}(H_g)`, which is only the diagonal for a
  separable :math:`g`.  It now raises ``NotImplementedError``; the new
  :attr:`.C2Function.is_separable` marks separable functions.
- **``NeighbourDifference`` with offsets longer than the image** (#230),
  e.g. ``"radius"`` neighbourhoods of images with few slices, failed with a
  broadcasting error; such offsets now have no pairs (zero output channel).
- **``NegPoissonLogL`` with integer counts** (#230) failed on PyTorch and
  array-api-strict; integer data are now cast to the namespace's default
  floating dtype.  With ``enable_extra_checks``, exact mode now also warns
  for negative ``x`` at bins with zero counts.
- **Log-cosh values in float32** (#230): ``LogCosh`` and
  ``LogCoshPotential.phi`` lost all accuracy for small arguments
  (cancellation, 14 % error for :math:`10^6` elements of size
  :math:`10^{-3}`); they now use :math:`\log(1 + 2\sinh^2(z/2))` there.  The
  log-cosh Hessians (``LogCosh.hessian_diag`` / ``hessian_vec_prod``,
  ``LogCoshPotential.d2phi``) used :math:`1 - \tanh^2(z)`, which loses its
  relative accuracy for :math:`|z| \gtrsim 3` and is exactly 0 from
  :math:`|z| \approx 9` in float32; they now use
  :math:`4 e^{-2|z|} / (1 + e^{-2|z|})^2`.  The values of ``LogCosh``,
  ``HalfSquaredL2Deviation`` and ``MixedL21Norm`` are summed in float64.
- **``write_image`` with array-scalar geometry**
  (`#231 <https://github.com/KUL-recon-lab/parallelproj/issues/231>`_): a
  voxel size or offset given as NumPy / torch / CuPy scalars was written as
  e.g. ``np.float64(2.0)``, which neither ``read_image`` nor STIR can read.
  ``ImageGeometry`` now stores plain ``int`` / ``float`` values and checks
  them (3 values each, positive integer shape, positive voxel size, finite
  offset; ``ValueError`` otherwise).
- **``write_image("x.v", ...)``** (#231) wrote the header over the data
  file; a ``.v`` header path now raises ``ValueError``.
- **``to_subset_mmap`` with subsets of different shapes** (#231), e.g. when
  the number of views is not divisible by the number of subsets, silently
  broadcast the smaller subsets or failed with a confusing error.  It now
  raises a ``ValueError`` (no file is left behind), also for an empty list
  of subsets.
- **``get_distributed_views_and_slices(1, ...)``** (#231) returned no
  subsets; ``num_subsets`` must now be an integer in ``[1, num_views]``.

Changes
~~~~~~~

- **Separable quadratic majorizers.** (`#187
  <https://github.com/KUL-recon-lab/parallelproj/issues/187>`_)

  - new :meth:`.C2Function.separable_majorizer_curvature`: a curvature
    :math:`c(x) \geq 0` with :math:`f(z) \leq f(x) + \nabla f(x)^T (z - x)
    + \tfrac{1}{2} \sum_j c_j (z_j - x_j)^2` -- Huber's optimal curvature
    :math:`\psi'(t)/t` for :class:`.LogCosh`, the exact curvature for
    :class:`.HalfSquaredL2Deviation`, De Pierro's separable surrogate
    :math:`|A|^T (c_g \odot |A| 1)` for :class:`.C2AffineObjective`, and the
    sum for :class:`.SumC2Function`.  Unlike the Hessian diagonal, it gives
    guaranteed-descent (majorize-minimize) steps and safe preconditioners;
  - new :meth:`.LinearOperator.abs_apply` / :meth:`.LinearOperator.abs_adjoint`
    (:math:`|A| x`, :math:`|A|^T y`) and :attr:`.LinearOperator.nonnegative`;
    the PET projectors, :class:`.GaussianFilterOperator` and composites of
    non-negative operators are non-negative (:math:`|A| = A`).

- **Hessian-vector products and Hessian diagonals of C2 functions.** (`#185
  <https://github.com/KUL-recon-lab/parallelproj/issues/185>`_)
  ``C2Function.hessian_diag_vec_prod`` was documented as
  :math:`\operatorname{diag}(H_f(x)) \odot v`, but composite functions
  (:class:`.C2AffineObjective`, :class:`.NegPoissonLogLListmode`) return the
  full Hessian-vector product :math:`H_f(x)\, v`.

  - new :meth:`.C2Function.hessian_vec_prod`: the Hessian-vector product
    (same values as the old method for all classes);
    ``hessian_diag_vec_prod`` is a deprecated alias (``DeprecationWarning``),
    and subclasses that implement the old ``_hessian_diag_vec_prod`` keep
    working (with a ``DeprecationWarning``);
  - new :meth:`.C2Function.hessian_diag`: the Hessian diagonal
    :math:`\operatorname{diag}(H_f(x))`, for composite functions
    :math:`|A|^{2\,T} \operatorname{diag}(H_g)`;
  - new :meth:`.LinearOperator.abs_sq_adjoint`: :math:`(|A|^2)^T y`,
    implemented for :class:`.MatrixOperator`,
    :class:`.ElementwiseMultiplicationOperator`,
    :class:`.FiniteForwardDifference` and :class:`.VstackOperator`; other
    operators (e.g. the PET projectors) raise ``NotImplementedError``;
  - the SGD / SVRG examples (sinogram and listmode) use the non-negative
    Hessian diagonal of the prior in their preconditioner,
    :math:`x / (A^T 1 + \operatorname{diag}(H_R(x))\, x)`, instead of
    :math:`2 H_R(x)\, x`, which is negative in voxels colder than their
    neighbours.

- **GPU projections run on the current CUDA stream (asynchronous).** (`#176
  <https://github.com/KUL-recon-lab/parallelproj/issues/176>`_) All projectors
  pass the current stream of the GPU of their arrays to parallelproj-core
  (PyTorch: ``torch.cuda.current_stream(device)``, CuPy:
  ``cupy.cuda.get_current_stream()``). A GPU projection now behaves like any
  other PyTorch / CuPy operation: it is queued on that stream and returns
  without waiting for the GPU, it is correctly ordered with the other work on
  that stream (also inside ``with torch.cuda.stream(s):``, where the previous
  projections on the legacy default stream did not wait for the work queued on
  ``s``), and projections on several GPUs run at the same time even when
  called one after another from one Python thread. Results are unchanged, and
  everything that reads a result (``.cpu()``, ``.item()``, ``print``,
  ``to_numpy_array``, ...) waits for it automatically; only hand-written timing
  code has to synchronize (``torch.cuda.synchronize()``) before reading the
  clock. CPU arrays are not affected.
- **TOFParameters**: ``sigma_tof`` is optional (but required unless ``kernel``
  is given), and the class has the new fields ``kernel`` and ``kernel_scale``
  and properties ``tof_kernel``, ``scale`` and ``is_lor_dependent``. Existing
  code that constructs ``TOFParameters(num_tofbins, tofbin_width, sigma_tof,
  ...)`` works unchanged. The TOF unlisting helpers and ``show_tof_bins``
  support only a scalar ``tofcenter_offset`` (``NotImplementedError``
  otherwise).

- **Requires parallelproj-core >= 3.0.** (`#164
  <https://github.com/KUL-recon-lab/parallelproj/issues/164>`_) Numerical
  results of the TOF projectors change slightly, through the libparallelproj
  3.0 TOF kernel:

  - the Gaussian TOF kernel is truncated at ``num_sigmas`` sigma **inside** a
    TOF bin (only the part of a bin within the window counts) and normalised to
    unit total weight. Bins entirely outside the window get exactly zero weight,
    and the TOF projections summed over the TOF bins equal the non-TOF
    projection. Previously the full Gaussian integrals of the bins overlapping
    the window were used, and listmode weights were normalised differently, so
    single bin weights change by up to ~1e-3 (of a total of 1) near the window
    edges;
  - a listmode event now gets exactly the value of its TOF sinogram bin.

  See the libparallelproj 3.0 changelog for all changes of the backend
  (CUDA streams, tabulated TOF kernels, event sorting, ...).

- **``NegPoissonLogL`` returns the Poisson deviance, summed in float64.** The
  function value is now :math:`\sum_i \bar{y}_i - y_i - y_i \log(\bar{y}_i /
  y_i)` (terms with :math:`y_i = 0`: :math:`\bar{y}_i`), i.e. the textbook
  form :math:`\sum_i \bar{y}_i - y_i \log \bar{y}_i` plus the constant
  :math:`\sum_i y_i \log y_i - y_i`. Gradient, Hessian, proximal operators and
  minimisers are unchanged; **function values differ from 2.0 by that
  constant.** Every term is :math:`\geq 0` and :math:`0` at the fit, and the
  sum is accumulated in float64 (where the backend supports it), so the value
  is now usable for convergence monitoring and line searches with float32 data
  and :math:`10^7`--:math:`10^9` bins. Previously, the float32 sum lost all
  significant digits of the change between late iterations. (`#167
  <https://github.com/KUL-recon-lab/parallelproj/issues/167>`_)
- **``NegPoissonLogLListmode``: consistent constant and float64 sums.** The
  value now subtracts the number of events :math:`N_\text{ev}`, so it equals the
  sinogram deviance of ``NegPoissonLogL`` minus :math:`\sum_i y_i \log y_i`
  (:math:`0` if no sinogram bin contains more than one event), and all sums are
  accumulated in float64. Gradient and Hessian are unchanged; function values
  differ from 2.0 by :math:`-N_\text{ev}`.

Documentation
~~~~~~~~~~~~~

- **Open in Colab:** every example page has an *Open in Colab* button.  The
  notebooks (branch ``colab-notebooks``, built by
  ``.github/workflows/colab_notebooks.yml``) start with a setup cell that
  installs ``parallelproj[cuda12]`` on a GPU runtime (``[cpu]`` otherwise) in
  the version of the docs and downloads the files the example needs; the
  downloadable notebooks have the same setup cell.
- **New example: MAP reconstruction at a uniform, isotropic target
  resolution** (new gallery section ``07_resolution``,
  ``00_map_target_resolution.py``, part of `#208
  <https://github.com/KUL-recon-lab/parallelproj/issues/208>`_, `#215
  <https://github.com/KUL-recon-lab/parallelproj/issues/215>`_).  A 3D TOF
  scanner (by default 600 mm diameter, 24 rings, 11.5 cm axial FOV, 10
  degrees axial acceptance; diameter, axial length, acceptance angle,
  resolution model, crystal pitch, ring spacing and TOF can be changed to
  simulate other scanners, and the scanner is shown in 3D) and a torso
  phantom with arms, spine, lungs, liver and a hot heart that varies along
  z; or (``scanner = "brain"``) a 300 mm diameter scanner with a 30 cm axial
  FOV and no ring-difference limit (LORs up to 45 degrees) and a head
  phantom: a quadratic prior with :math:`\kappa` for uniform resolution,
  direction-dependent in-plane pair weights from the Fisher information of
  groups of views and an axial weight, plus a Gaussian post-filter,
  calibrated with :mod:`parallelproj.resolution` for the same target
  resolution in x, y and z.  The resolution is predicted and measured with
  probes at twelve positions, also with :math:`\kappa` and the direction
  factors from noisy data (the same resolution as with noise-free data), and
  the approach is discussed, with a rule of thumb for which targets are
  reachable relative to the worst scanner resolution in the object.  The
  scanner has a shift-variant resolution model (an 800 mm ring with 12 mm
  deep crystals: an image-based Gaussian and a sinogram-based parallax
  kernel, about 2 mm at the centre and 4 mm radially at the edge of the
  torso) and the target is 6 mm.  The MAP design is compared with the
  clinical approach, OSEM (20 subsets, 10 epochs) and a single Gaussian
  filter matched at the centre, in resolution and noise: with these TOF data
  OSEM is nearly converged, and both give about the same uniformity and
  noise.  The scanner, phantom, OSEM, the preconditioned SVRG MAP solver,
  the probes and the figures are in ``07_resolution/resolution_utils.py``.  Not
  executed on Read the Docs (on a GPU a few minutes; hours on a CPU).

- **Unique names for the helper modules of the gallery sections**
  (``07_resolution/resolution_utils.py``, ``08_petric/petric_utils.py``
  instead of two ``utils.py``): examples of different sections run in one
  process (e.g. ``SPHINX_GALLERY_PARALLEL=1 pixi run docs-gpu``) no longer
  import each other's cached helpers.  The Colab setup cell downloads the
  ``*_utils.py`` of a section.

- **Shorter documentation build.** (`#169
  <https://github.com/KUL-recon-lab/parallelproj/issues/169>`_) The six slowest
  iterative examples run fewer iterations on the CPU (as on Read the Docs) and
  print a note that the shown results are less converged. GPU builds keep the
  full numbers; ``PARALLELPROJ_EXAMPLES_FULL_ITERATIONS=1`` runs them on the
  CPU as well.
- **MAP examples use the separable majorizer of the prior in their
  preconditioners.** (`#187
  <https://github.com/KUL-recon-lab/parallelproj/issues/187>`_) The SGD /
  SVRG examples (sinogram and listmode) use
  :math:`x / (A^T 1 + \beta c_R(x)\, x)`, the transmission examples (MAPTR,
  MLAA) :math:`1 / (c_\text{data} + \beta c_R)` (activity in MLAA:
  :math:`\lambda / (\text{sens} + \beta c_R \lambda)`), with
  :math:`\beta c_R` = ``reg.separable_majorizer_curvature(x)``.  The
  transmission examples previously used the constant
  :math:`\beta \operatorname{diag}(G^TG) / \delta`, the maximal Hessian
  diagonal, which is not a separable majorizer (it lacks the factor 2 of De
  Pierro's surrogate).  Results are practically unchanged.
- **Example gallery look (part 5): listmode, transmission and PyTorch
  galleries.** (`#178
  <https://github.com/KUL-recon-lab/parallelproj/issues/178>`_) All remaining
  examples follow the example template.  Static figures that showed only one
  volume of a stacked 4D ``show_vol_cuts`` (MLTR/SPS, OS-MLTR/SVRG, MAPTR) are
  side-by-side image panels on a common scale, the listmode MLEM reference
  runs whenever the full number of iterations is used, and text that
  contradicted the code or the results was corrected (e.g. the sinogram and
  listmode objectives differ by a constant, the listmode examples use TOF,
  the data passes of an SVRG epoch, the convergence of the transmission
  algorithms).
- **New example: preconditioners for SVRG with an edge-preserving prior.**
  (`#187 <https://github.com/KUL-recon-lab/parallelproj/issues/187>`_)
  Compares the Hessian diagonal, twice the Hessian diagonal and the
  separable majorizer of a logcosh prior as curvature in the SVRG
  preconditioner, for high / low counts and weak / medium / strong
  regularisation and a strongly edge-preserving prior (small :math:`\delta`),
  with a monotone MAP-EM algorithm (De Pierro with the separable majorizer)
  as reference.  With the Hessian diagonal, SVRG does not converge for strong
  priors, with twice the Hessian diagonal not for the edge-preserving one;
  the separable majorizer converges in all scenarios.
- **New example: projection layers on multiple GPUs with CUDA streams.**
  (`#177 <https://github.com/KUL-recon-lab/parallelproj/issues/177>`_) One
  projector per GPU, a layer that splits a mini batch across all GPUs and
  gathers the results (with gradients), and how to time GPU code correctly.
- **Example gallery look (part 1).** (`#178
  <https://github.com/KUL-recon-lab/parallelproj/issues/178>`_) Shared figure
  style for all examples (colour-vision-deficiency-safe colour cycle, font
  sizes, high-resolution images), ``show_vol_cuts`` draws a static figure
  (three cuts and a colorbar, no widgets) with non-interactive matplotlib
  backends (documentation, Jupyter inline), shorter gallery section titles, a
  "New here?" start row, and the first example rewritten with the new
  example template (learning goals, numbered sections, summary and next steps).
- **Example gallery look (part 2): scanner geometry gallery.** (`#178
  <https://github.com/KUL-recon-lab/parallelproj/issues/178>`_) All examples
  of the geometry gallery follow the example template, with figures of at most
  10 inches width, an interpretation after every figure, and fixes of text
  that did not match the code (e.g. the detector pairs and the endpoint
  numbering in the zig-zag example, the number of rings and the class sizes in
  the symmetry and mashing examples).  The examples that are not executed on
  Read the Docs get static thumbnails, and configuration comments
  (``# sphinx_gallery_thumbnail_number``) are no longer shown.
- **Example gallery look (part 3): projector gallery.** (`#178
  <https://github.com/KUL-recon-lab/parallelproj/issues/178>`_) All projector
  examples follow the example template.  Figures that showed empty central
  cuts (sinograms, back projections of a few LORs) now show the informative
  planes, the TOF axis of TOF sinograms is shown, and text that did not match
  the code is fixed (e.g. image size and TOF field of view in the TOF
  projector example, the tail onset of the TOF kernel example).  The TOF
  kernel example demonstrates ``kernel_scale``, and all examples convert FWHM
  to sigma with the same factor :math:`2\sqrt{2 \ln 2} \approx 2.3548`.
- **Example gallery look (part 4): reconstruction of sinogram data.** (`#178
  <https://github.com/KUL-recon-lab/parallelproj/issues/178>`_) All
  reconstruction examples follow the example template.  Fixes found on the
  way: the FBP example's image was about 9 times too large (missing
  :math:`\Delta\phi / \Delta s^2` scaling); the De Pierro example's Powell
  reference now runs with every array backend; the full (GPU) number of PDHG
  iterations of the PDHG / SPDHG example is 560 (it was derived from the
  reduced CPU number of SPDHG epochs); the MLEM reference of the
  MLEM / OSEM / SVRG example runs whenever the full number of iterations is
  used; and text that contradicted the results was corrected (e.g. the noise
  curves of the TOF variance example, the cost of an SVRG epoch, the memory
  numbers of the memory-mapped OSEM example).  The examples' matplotlib style
  no longer crops figures with ``savefig.bbox = "tight"``, which removed whole
  panels of figures with shared y axes.
- **Axis labels ``x0``, ``x1``, ``x2``** (the world axes of parallelproj) in
  ``show_tof_bins`` (previously x / y / z) and as the default labels of the
  examples' ``show_vol_cuts``.

2.x
---

2.0.2 (Jul 29, 2026)
^^^^^^^^^^^^^^^^^^^^

Bug fixes
~~~~~~~~~

- **``GaussianFilterOperator``: fully fix tensor-valued ``sigma``.** The 2.0.1
  fix converted the input array to NumPy, but the actual trigger is a *tensor*
  ``sigma``: ``scipy.ndimage`` builds the Gaussian kernel in ``sigma``'s array
  namespace, so a torch / CuPy tensor ``sigma`` yields a tensor kernel that
  ``gaussian_filter1d`` reverses with a negative-step slice (``weights[::-1]``),
  which PyTorch does not support — failing even for a plain NumPy input array.
  ``GaussianFilterOperator`` now coerces ``sigma`` (and other array-valued
  kwargs) to native Python values (the input NumPy-view safeguard from 2.0.1 is
  retained). This fully fixes downstream use via e.g. DeepInv.

2.0.1 (Jul 24, 2026)
^^^^^^^^^^^^^^^^^^^^

Bug fixes
~~~~~~~~~

- **``GaussianFilterOperator`` now works with PyTorch (and array-api-strict) CPU
  arrays under modern scipy.** The CPU path previously passed the input array
  straight to ``scipy.ndimage.gaussian_filter``; with array-API-aware scipy
  (``SCIPY_ARRAY_API`` / scipy ≥ 1.16) this made scipy compute natively in the
  input's namespace, where ``gaussian_filter1d`` reverses the kernel with a
  negative-step slice (``weights[::-1]``) that PyTorch does not support. The
  operator now filters on a NumPy view (zero-copy on CPU) and converts back, so
  it is robust regardless of the scipy version or ``SCIPY_ARRAY_API``. This
  fixes downstream use via e.g. DeepInv.

2.0.0 (Jul 17, 2026)
^^^^^^^^^^^^^^^^^^^^

New Features
~~~~~~~~~~~~

Major new capabilities
""""""""""""""""""""""

- **``parallelproj.functions`` submodule**: new module providing abstract base classes
  (``C1Function``, ``C2Function``, ``FunctionWithProx``, ``FunctionWithConjProx``) and
  concrete loss/regularisation implementations for optimisation:

  - ``NegPoissonLogL`` — Poisson log-likelihood with two evaluation modes.  The
    default ("safe epsilon") mode evaluates a shifted-Poisson surrogate with
    ``eps = rel_eps * mean(y)`` added to data and expectation: finite for any
    non-negative expectation, per-bin minimiser unchanged, gradient bias
    proportional to the residual; the dual prox is shifted consistently.
    ``exact=True`` evaluates the unmodified log-likelihood (bins with ``y == 0``,
    e.g. virtual bins, are handled exactly) and requires a positive expectation in
    all bins with counts.  An optional absolute ``eps`` allows sharing one epsilon
    across subset objectives, and ``enable_extra_checks=True`` warns on inputs
    producing ``nan`` / ``inf``
  - ``NegPoissonLogLListmode`` — listmode Poisson log-likelihood with built-in forward
    model; optional ``eps`` kwarg (default ``0.0``) smooths the per-event log /
    division terms (expectation-only shift — the symmetric shifted-Poisson surrogate
    of ``NegPoissonLogL`` would require full-sinogram projections and is not
    listmode-compatible)
  - ``LogCosh`` — edge-preserving log-cosh prior (smooth, with bounded curvature);
    used by the penalised reconstruction examples (MAPTR, MLAA)
  - ``HalfSquaredL2Deviation`` — weighted least-squares deviation
  - ``SumC1Function`` / ``SumC2Function`` — also created via ``f1 + f2`` operator
    overloading
  - ``C1AffineObjective`` / ``C2AffineObjective`` — compose a loss with an affine
    forward model
  - ``NonNegativeIndicator`` — non-negativity constraint with proximal operator
  - ``MixedL21Norm`` — mixed L2,1 norm for group sparsity / TV-type regularisation

- **``Michelogram`` class** (``parallelproj.pet_lors``): encapsulates the full axial
  plane layout for cylindrical PET scanners under odd-span compression, including
  ring-pair-to-plane tables and visualisation methods.
- **GE-style axial sinogram plane layout** for ``Michelogram``: new
  ``MichelogramLayout`` enum and ``layout=`` argument, plus a
  ``Michelogram.ge(num_rings, max_ring_difference)`` convenience constructor.
  The GE-style layout uses segment 0 = ring differences {−1, 0, +1} (cross
  planes merged into virtual direct planes) and oblique segments = ring-
  difference pairs {±2k, ±(2k+1)}, ordered 0, +1, −1, +2, −2, … (the segment /
  ring-difference plane ordering used by GE-style sinograms; also known as
  "span 2" in STIR).  ``span`` is ignored for this layout and
  :attr:`Michelogram.span` returns ``None``.  Combine it with a matching
  ``RegularPolygonPETLORDescriptor`` for the GE scanner of interest.
- **Selectable segment ordering** for ``Michelogram``: new ``SegmentOrder`` enum and
  ``segment_order=`` argument (also on ``Michelogram.ge`` and, as
  ``target_segment_order=``, on ``SinogramAxialCompressionOperator``).
  ``SegmentOrder.POSITIVE_FIRST`` (default) keeps the existing
  ``0, +1, -1, +2, -2, …`` layout; ``SegmentOrder.NEGATIVE_FIRST`` gives
  ``0, -1, +1, -2, +2, …`` (negative segment before the positive one of each
  ``±k`` pair).  This is a pure permutation of the sinogram planes -- segment
  numbering, plane counts and multiplicities are unchanged -- and works for both
  the ``STANDARD`` and ``GE`` layouts.
- **``SinogramAxialCompressionOperator``** (``parallelproj.pet_lors``): ``LinearOperator``
  that axially compresses a span-1 sinogram to a higher odd span (``mode="sum"`` or
  ``mode="average"``).  A ``target_layout=MichelogramLayout.GE`` option compresses a
  span-1 sinogram to the **GE layout**; its ``mode="average"`` adjoint distributes a
  GE sinogram back onto the span-1 grid while preserving counts (e.g. to convert GE
  data to span-1 before detector mashing).
- **Segment selection**: new ``Michelogram.select_segments([...])`` returns a
  restricted ``Michelogram`` keeping only the requested signed segments (the
  order-preserving subsequence, with plane indices renumbered but segment labels
  unchanged), exposing ``parent_plane_indices`` for gather/scatter against the
  full sinogram.  The companion ``SinogramSegmentSelectionOperator``
  (``parallelproj.pet_lors``) is a ``LinearOperator`` built from a full LOR
  descriptor and a list of ``segments``: it provides a
  ``restricted_lor_descriptor`` (for building the matching projector), gathers
  the selected planes out of a full sinogram (forward) and scatters them back
  into a zero-filled full sinogram (adjoint).  It is a pure plane selection, so
  it supports non-TOF and TOF sinograms and has operator 2-norm 1.
- **``SinogramMashingOperator``** (``parallelproj.pet_lors``): detector mashing for a
  span-1 regular-polygon sinogram.  Groups ``transaxial_factor`` within-side crystals
  and ``axial_factor`` rings into larger virtual detectors at the averaged endpoint
  position, mapping the fine sinogram to a much smaller mashed one (``mode="sum"`` for
  counts, ``mode="average"`` for multiplicative factors) with a genuine transpose and
  closed-form norm.  The mashed geometry is exposed as ``coarse_scanner`` /
  ``coarse_lor_descriptor`` (a regular-polygon descriptor), so a standard
  ``RegularPolygonPETProjector`` projects directly along the mashed LORs.  By default
  the coarse radial trim is derived automatically from the fine->coarse mapping so
  that no fine LOR is lost to trimming and no empty peripheral coarse radial bins
  remain (only the geometrically unavoidable degenerate self-pairs are dropped); pass
  ``coarse_radial_trim`` to override.  The operator is span-1 only; **GE-layout**
  sinograms are mashed by composition -- convert GE -> span-1 with the
  ``mode="average"`` adjoint of a span-1 <-> GE ``SinogramAxialCompressionOperator``,
  then mash, giving a pure span-1 coarse sinogram (see the
  ``01_pet_geometry/07_run_detector_mashing.py`` example).
- **``TOFBinMashingOperator``** (``parallelproj.pet_lors``): mashes (groups) every
  ``mashing_factor`` neighbouring TOF bins along the trailing TOF axis into fewer,
  wider bins (``mode="sum"`` for counts, ``mode="average"`` for multiplicative
  factors), with a genuine transpose and closed-form norm (``sqrt(G)`` / ``1/sqrt(G)``).
  Geometry-agnostic (takes ``tof_parameters`` and the leading ``non_tof_data_shape``),
  it exposes the matching ``coarse_tof_parameters`` so a projector can target the
  mashed TOF grid, and composes with ``SinogramMashingOperator`` via
  ``CompositeLinearOperator``.  For ``mode="sum"`` the mashed forward projection equals
  a direct coarse-TOF projection (erf additivity over adjacent bins).  See the
  ``01_pet_geometry/08_run_tof_bin_mashing.py`` example.
- **``parallelproj.sinogram_symmetries`` submodule**: new module for exploiting
  the cylindrical symmetry of regular-polygon PET scanners to speed up geometric
  sensitivity calculations. Provides:

  - ``compute_sinogram_plane_symmetries`` — partition all axial ring pairs into
    equivalence classes under axial block-shift, midplane reflection, and endpoint-swap
    symmetries (with optional edge-ring correction)
  - ``build_plane_class_indices``, ``build_view_class_indices``,
    ``build_radial_class_indices`` — per-class index arrays for the three sinogram axes
  - ``reduce_sinogram_by_symmetry_class`` / ``expand_sinogram_by_symmetry_class`` —
    array-API-compatible reduce/expand operations for the typical
    reduce -> compute -> expand sensitivity workflow

- **``parallelproj.data`` submodule**: new module for memory-mapped, ordered-subset
  access to sinogram data, enabling out-of-core OSEM on datasets larger than RAM.
  Provides ``SubsetArrayMmap`` (a lazily-loaded per-subset view of an on-disk array)
  and ``to_subset_mmap`` (write a sinogram to disk as subset-ordered memory maps).
  ``count_event_multiplicity`` now also lives here (see the breaking change below —
  it is no longer exported at the top level).
- **``parallelproj.unlist`` submodule**: new module for histogramming listmode PET
  data into sinograms for ``RegularPolygonPETScannerGeometry``-based scanners.
  Provides:

  - ``regular_polygon_events_to_sinogram`` — histogram per-event crystal and ring
    indices into a non-TOF or TOF sinogram array; supports numpy, cupy, and torch
  - ``detection_times_to_tof_bin`` — convert raw detection-time differences
    (nanoseconds) to projector-convention unsigned TOF bin indices ready for
    histogramming

Smaller additions and improvements
""""""""""""""""""""""""""""""""""

- **New sinogram / scanner ordering options**: ``SinogramZigZagOrder`` (a
  ``zig_zag_order`` argument on ``RegularPolygonPETLORDescriptor``) and
  ``RingEndpointOrdering`` (with new ``phis``, ``phi0``, ``ring_endpoint_ordering``
  and ``lor_endpoint_positions`` arguments on ``RegularPolygonPETScannerGeometry``)
  make the crystal / LOR endpoint ordering explicit and configurable.
- **Selectable LOR start/end (TOF-bin) convention**: new ``LOREndpointOrder`` enum
  and ``lor_endpoint_order`` argument on ``RegularPolygonPETLORDescriptor``.
  ``START_END`` (default) keeps the current behaviour; ``END_START`` swaps
  ``xstart``/``xend`` for every LOR.  Non-TOF projections are unchanged; for TOF
  this reverses the TOF-bin axis, letting users match a given vendor's start/end
  (and hence first-TOF-bin) convention.  See the "PET TOF sinogram projector"
  example.
- **Ready-made demo scanners**: ``get_lor_descriptor_G1`` /
  ``get_lor_descriptor_G2`` (in ``parallelproj.pet_lors``) return fully
  configured ``RegularPolygonPETLORDescriptor`` objects for two built-in
  cylindrical TOF scanner geometries, and the matching ``get_tof_parameters_G1``
  / ``get_tof_parameters_G2`` (in ``parallelproj.tof``) return their
  ``TOFParameters``.  Users can start projecting without assembling the scanner,
  Michelogram, sinogram conventions and TOF model themselves.  All geometry /
  convention / timing parameters are exposed as keyword overrides (e.g.
  ``num_units``, ``radial_trim``, ``max_ring_difference``, ``num_tofbins``,
  ``sigma_tof``).
- **``ParallelViewProjector3D`` now supports any odd span**: the projector
  accepts a :class:`~parallelproj.pet_lors.Michelogram` and uses the
  averaged-LOR z-position per plane (exact for span=1, standard approximation
  for span>1), with no loop over ring-pair multiplicities.
- **``LinearOperator.H`` property** and **``AdjointLinearOperator``** class: obtain the
  adjoint of any operator via ``A.H``.
- **``LinearOperator.adjointness_test`` and ``LinearOperator.norm`` infer ``xp`` /
  ``dev``**: when omitted, the array namespace and device are taken from the operator
  (``self.xp`` / ``self.dev``) so both can be called without arguments; backend-agnostic
  operators (e.g. ``FiniteForwardDifference``, ``CompositeLinearOperator``) still require
  ``xp`` explicitly.
- **``EqualBlockPETProjector`` ``num_chunks`` parameter**: split block-pair projections
  into chunks to reduce peak GPU memory usage.
- **``RegularPolygonPETProjector.convert_sinogram_to_listmode``** gained a ``shuffle``
  parameter to randomly permute the returned event list.
- **``VstackOperator``** now raises ``ValueError`` on inconsistent ``in_shape`` across
  stacked operators (previously silent).
- **``TOFParameters`` validates its arguments**: ``num_tofbins`` must be a positive
  integer and ``tofbin_width`` / ``sigma_tof`` / ``num_sigmas`` strictly positive and
  finite (and ``tofcenter_offset`` finite), raising a clear ``ValueError`` otherwise (a
  common cause is passing timing quantities in seconds/ps instead of the expected
  spatial mm).
- **Clearer fail-fast errors**: ``SumC1Function`` / ``SumC2Function`` raise ``ValueError``
  on an empty function sequence, and the ``start_plane_index`` / ``end_plane_index``
  accessors raise ``ValueError`` (instead of ``AttributeError``) for descriptors with
  more than one ring pair per plane (span>1 or GE), where a single ring pair per plane
  is undefined.
- **``parallelproj.__version__``** is now exposed at the top level.
- **Citation metadata**: ``import parallelproj`` is silent, but the reference to cite
  is available on demand as ``parallelproj.__citation__`` (plain text) and
  ``parallelproj.__bibtex__`` (BibTeX); a ``CITATION.cff`` file is also provided
  (GitHub "Cite this repository").

New examples and documentation
""""""""""""""""""""""""""""""

- **Example gallery substantially reorganised and expanded**, now grouped into PET
  scanner / sinogram geometry, projectors, iterative algorithms, listmode algorithms,
  transmission / joint estimation, and PyTorch integration. Highlights below.
- **New example: Michelograms and axial sinogram compression** — how the
  ``Michelogram`` maps ring pairs to sinogram planes/segments, using
  ``SinogramAxialCompressionOperator`` to compress a span-1 sinogram to a higher odd
  span (and to/from the GE layout), a ``SegmentOrder`` comparison
  (positive-first vs negative-first) for both the STANDARD and GE layouts, and a
  ``SinogramSegmentSelectionOperator`` section that projects/back-projects only a
  chosen subset of segments.
- **New example: zig-zag LOR sampling in a sinogram view** — visualises the
  ``SinogramZigZagOrder`` crystal/LOR endpoint pairing within a view.
- **New example: sinogram symmetries** — partitioning ring pairs into symmetry
  classes and the reduce -> compute -> expand workflow for geometric sensitivity
  (``parallelproj.sinogram_symmetries``).
- **New example: detector mashing** — ``SinogramMashingOperator`` groups within-side
  crystals and rings into larger virtual detectors (exact vs fast coarse projector,
  multiplicity, count-preserving up/downsampling), including mashing GE sinograms by
  composition.
- **New example: TOF-bin mashing** — ``TOFBinMashingOperator`` groups neighbouring TOF
  bins, the matching ``coarse_tof_parameters``, and composition with detector mashing.
- **New example: histogramming listmode data into sinograms** — using
  ``parallelproj.unlist`` to bin per-event crystal/ring (and TOF) indices into a
  sinogram.
- **New example: transmission reconstruction (MLTR / SPS / L-BFGS-B)** — exact Poisson
  transmission model with strictly positive scatter background, presenting MLTR
  (Nuyts et al.) and monotone SPS with optimal curvature (Erdoğan & Fessler) as one
  preconditioned gradient ascent differing only in the diagonal preconditioner, and
  L-BFGS-B on the same smooth objective with a non-negativity box constraint.
- **New example: accelerating MLTR with ordered subsets and SVRG** — OS-MLTR and a
  preconditioned SVRG variant compared against full MLTR and a converged L-BFGS-B
  reference, showing the per-epoch speed-up of subset-based transmission reconstruction.
- **New example: penalised transmission reconstruction (MAPTR)** — MLTR / OS-MLTR / SVRG
  on the penalised objective with an edge-preserving log-cosh prior, using the
  transmission "harmonic-mean" preconditioner (inverse of data plus prior curvature).
- **New example: joint activity/attenuation reconstruction (MLAA) for TOF PET** —
  interleaved penalised OS-MLEM (activity) and OS-MLTR (attenuation, with the activity
  forward projection as the transmission blank scan), NAC warm-start, support-constrained
  attenuation update, and a known-water region to fix the TOF scale ambiguity.
- **Example helpers now ship inside the package** as the private
  ``parallelproj._examples_utils`` module (interactive slice viewer
  ``show_vol_cuts``, ``suggest_array_backend_and_device``, analytic phantoms and
  demo priors). Examples and downloaded scripts/notebooks now import them
  straight from ``parallelproj`` — no ``PYTHONPATH`` setup and no separate
  ``example_utils.py`` download are required. The module is private and
  examples-only (not part of the public API) and may change without notice.

Breaking Changes
~~~~~~~~~~~~~~~~

- **Python ≥ 3.12 required** (dropped support for 3.9, 3.10, 3.11)
- **New required dependency:** ``parallelproj-core >= 2.0.5`` — the compiled C/CUDA
  projection kernels have been extracted into a separate conda-forge package
  (``parallelproj-core``). The old shared-library loading via ctypes is gone.
- **Low-level projection functions moved to** ``parallelproj_core``: ``joseph3d_fwd``,
  ``joseph3d_back``, and all TOF variants (e.g. ``joseph3d_fwd_tof_sino``) are no longer
  in the ``parallelproj`` namespace. Import them from ``parallelproj_core`` instead. Note
  that the TOF function names were also reordered
  (e.g. ``joseph3d_fwd_tof_sino`` → ``joseph3d_tof_sino_fwd``).
- **Top-level namespace reduced**: only ``Array``, ``empty_cuda_cache``, and
  ``to_numpy_array`` (plus the ``__version__``, ``__citation__`` and ``__bibtex__``
  dunders) are exported from ``parallelproj`` directly. Everything else
  must be imported from the relevant submodule:

  .. code-block:: python

     from parallelproj.pet_scanners import RegularPolygonPETScannerGeometry
     from parallelproj.pet_lors import RegularPolygonPETLORDescriptor
     from parallelproj.projectors import RegularPolygonPETProjector

- **``count_event_multiplicity`` moved** to the new ``parallelproj.data`` submodule
  and is **no longer exported at the top level**. Replace
  ``parallelproj.count_event_multiplicity`` / ``from parallelproj import
  count_event_multiplicity`` with ``from parallelproj.data import
  count_event_multiplicity``.

- **Runtime-detection variables removed** from the ``parallelproj`` namespace:
  ``cuda_present``, ``cupy_enabled``, ``torch_enabled``, ``num_visible_cuda_devices``,
  ``lib_parallelproj_c_fname``, ``lib_parallelproj_cuda_fname``, ``cuda_kernel_file``,
  ``is_cuda_array``. Use ``parallelproj_core.cuda_enabled`` for CUDA detection.
- **``RegularPolygonPETScannerGeometry`` signature changed**: ``ring_positions``
  and ``symmetry_axis`` are now **required** (and no longer accept ``None``); all
  remaining arguments after them (``num_lor_endpoints_per_side``, ``lor_spacing``,
  ``phis``, ``ring_endpoint_ordering``, ``phi0``, ``lor_endpoint_positions``) are
  **keyword-only**. Omitting a required argument now raises a clear ``TypeError``
  instead of failing later. Calls that already pass these by keyword
  (the documented style) are unaffected; calls that passed them positionally
  must switch to keywords.
- **``RegularPolygonPETLORDescriptor`` signature changed**: ``max_ring_difference``
  parameter replaced by a ``michelogram`` parameter that accepts a ``Michelogram``
  object. See new ``Michelogram`` class below. It now also raises a ``ValueError``
  if ``radial_trim`` is so large that no radial bins remain (``num_rad < 1``).
- **Sinogram transaxial convention changed (breaking)**: view 0's *central* radial
  bin now connects detector 0 and detector ``N/2`` (diametrically opposing),
  matching STIR and the PET vendors.  Previously view 0 was anchored a
  quarter-ring away, so **the bin <-> detector-pair mapping of existing
  regular-polygon sinograms differs** from v1.x / earlier v2.0 pre-releases.  Two
  new descriptor kwargs make the convention fully configurable:
  ``view_direction`` (:class:`~parallelproj.pet_lors.ViewDirection`) and
  ``radial_direction`` (:class:`~parallelproj.pet_lors.RadialDirection`), which
  flip the view / radial index directions.  Together with the scanner's
  ``ring_endpoint_ordering`` (crystal numbering), ``phi0`` (module-0 azimuth;
  ``phi0=0`` puts module 0 at the top -- ``-y`` for ``symmetry_axis=2`` -- see
  the coordinate-convention change below) and ``zig_zag_order`` they reproduce
  any vendor's ``(view, radial) <-> detector-pair`` convention.  See the
  ``01_pet_geometry/02_run_regular_polygon_pet_sino.py`` example.
- **World coordinate / detector-orientation convention changed (breaking)**:
  for ``symmetry_axis=2`` the transaxial detector layout is now defined for the
  standard viewpoint -- standing in front of the scanner, looking along the bore from
  ``-z`` toward ``+z``, with ``x0`` running left->right and ``x1`` top->bottom
  (``+x1`` points down), aligned with the DICOM/LPS axes of a head-first-supine
  patient.  Concretely, relative to earlier v2.0 pre-releases:

  - module/side 0 (``phi0=0``) now sits at the **top** (``-x1``) instead of
    ``+x1``;
  - ``phi0`` is now a **right-hand rotation about the symmetry axis** -- a
    positive ``phi0`` moves module 0 toward ``+x0`` (previously ``-x0``);
  - ``RingEndpointOrdering.CLOCKWISE`` / ``COUNTERCLOCKWISE`` are defined as
    clockwise / counterclockwise **as seen in that ``-z`` view** (the physical
    numbering for each enum value therefore swapped).

  These follow from reflecting the transaxial ``ax0`` coordinate of every
  ``RegularPolygonPETScannerGeometry`` endpoint (for ``symmetry_axis=2`` this is
  the ``x1``/``y`` axis), so **absolute endpoint coordinates and the module-0 /
  crystal-0 anchor of existing scanners differ**.  Segment numbering, plane
  counts and sinogram shapes are unaffected.  The 3-D example plots now render
  this viewpoint via ``ax.view_init(elev=..., azim=..., roll=180,
  vertical_axis="y")``.
- **``TOFNonTOFElementwiseMultiplicationOperator`` removed**.
- **``ParallelViewProjector3D`` signature changed**: the ``span`` and
  ``max_ring_diff`` keyword arguments have been replaced by a single
  ``michelogram`` parameter (a :class:`~parallelproj.pet_lors.Michelogram`
  object).  This enables support for any odd span and makes the axial plane
  layout explicit.  Replace::

     ParallelViewProjector3D(..., span=1, max_ring_diff=d)

  with::

     from parallelproj.pet_lors import Michelogram
     ParallelViewProjector3D(..., michelogram=Michelogram(num_rings, d, span=1))

- **``TOFParameters`` defaults removed**: ``num_tofbins``, ``tofbin_width``,
  and ``sigma_tof`` are now required arguments (no defaults).  ``num_sigmas``
  defaults to ``3.0`` and ``tofcenter_offset`` defaults to ``0``.
- **``MatrixOperator.iscomplex`` and ``ElementwiseMultiplicationOperator.iscomplex``
  changed from method to property**: replace ``op.iscomplex()`` calls with
  ``op.iscomplex``.
- **``GradientFieldProjectionOperator`` numeric change**: the ``eta`` normalisation
  formula was corrected (``sqrt(sum(g²) + η²)`` instead of ``sqrt(sum(g² + η²))``).
  Results will differ from v1.x.
- **License changed** from MIT to Apache-2.0.
- ``scipy >= 1.15`` now required (was ``~=1.0``).
- ``array-api-compat >= 1.7`` now required.
- Import-time banner and ``PARALLELPROJ_SILENT_IMPORT`` environment variable removed;
  ``import parallelproj`` is now silent.

1.x
---

1.10.2 (Aug 20, 2025)
^^^^^^^^^^^^^^^^^^^^^

- add compatibility for latest cupy version (>= 13.5) which require ``from_dlpack`` to
  convert from torch tensors
- fix minor issues to be compatible with ``array-api-strict~=2.0``

1.10.1 (Jan 15, 2025)
^^^^^^^^^^^^^^^^^^^^^

- add a check whether sum of tof bins along LOR is non-zero before running
  TOF sinogram back projector
- update installation instructions after conda-forge recipe was updated
- clean up RTD docs build

1.10.0 (July 29, 2024)
^^^^^^^^^^^^^^^^^^^^^^

- add support for numpy>=2.0
- add tests with numpy 2.0 on python 3.9 and 3.12
- remove tox.ini

1.9.1 (June 19, 2024)
^^^^^^^^^^^^^^^^^^^^^

- BUGFIX: add missing device in BlockPET LOR descriptor (needed for pytorch + cuda backend)

1.9 (June 18, 2024)
^^^^^^^^^^^^^^^^^^^

- add functionality to create scanners, LOR descriptors and projectors for scanners
  consisting of equal "block" modules
- **BUGFIX:** correct behavior of TOF kernel truncation which was wrong in the case that
  the tof bin width was >> tof resolution

1.8 (March 20, 2024)
^^^^^^^^^^^^^^^^^^^^

- add function to count event multiplicity
- add more examples (e.g. DePierro and LM SPDHG)
- re-organize folder structure and pyproject.toml
- force array-api-compat<1.5 (bug in 1.5.0)
- use array-api-strict instead of numpy.array_api

1.7.3 (January 26, 2024)
^^^^^^^^^^^^^^^^^^^^^^^^

- print banner
- test also on Windows

1.7.2 (January 26, 2024)
^^^^^^^^^^^^^^^^^^^^^^^^

- require python>=3.9
- replace ``distuils.spawn`` by ``shutil.which``

1.7.1 (January 19, 2024)
^^^^^^^^^^^^^^^^^^^^^^^^

- BUGFIX: correct bug in the "chunking" of TOF sinogram projections in the python
  interface

1.7.0 (January 15, 2024)
^^^^^^^^^^^^^^^^^^^^^^^^

- update of documentation
- addition of more examples
- addition of high-level classes for RegularPolygonPETScanner and LOR descriptors

1.6.2 (December 01, 2023)
^^^^^^^^^^^^^^^^^^^^^^^^^

- BUGFIX: correct use of ``conj()`` of scalar value to be array api compatible
- BUGFIX: divided by ``float()`` to be array api compatible
- add scipy dependency

1.6.1 (October 18, 2023)
^^^^^^^^^^^^^^^^^^^^^^^^

- BUGFIX: add sigma as explicit argument in ``GaussianFilterOperator`` and convert
  correctly to numpy/cupy arrays

1.6.0 (October 16, 2023)
^^^^^^^^^^^^^^^^^^^^^^^^

- rewrite ``LinearOperator`` base class to support python array api including devices
- add missing type hints
- add finite difference operator
- remove obsolete functions

1.5.0 (July 29, 2023)
^^^^^^^^^^^^^^^^^^^^^

- add compatibility of python wrapper to python array api (via array-api-compat)
  such that numpy, cupy, pytorch arrays can be directly projected
- no changes to the C/CUDA libs

1.4.0 (June 11, 2023)
^^^^^^^^^^^^^^^^^^^^^

- add Linear Operators

1.3.7 (April 27, 2023)
^^^^^^^^^^^^^^^^^^^^^^

- update documentation

1.3.6 (April 25, 2023)
^^^^^^^^^^^^^^^^^^^^^^

- enable readthedocs

1.3.5 (April 23, 2023)
^^^^^^^^^^^^^^^^^^^^^^

- add py.typed for mypy type checker

1.3.4 (April 21, 2023)
^^^^^^^^^^^^^^^^^^^^^^

- rename python binding back to parallelproj

1.3.3 (April 20, 2023)
^^^^^^^^^^^^^^^^^^^^^^

- import annotations from ``__future__`` to be compatible with older versions

1.3.2 (April 18, 2023)
^^^^^^^^^^^^^^^^^^^^^^

- rename test folder
- lower absolute tolerance for forward TOF tests (otherwise windows builds might fail)

1.3.1 (April 17, 2023)
^^^^^^^^^^^^^^^^^^^^^^

- add ``num_visible_devices`` definition when cuda is not present

1.3.0 (April 17, 2023)
^^^^^^^^^^^^^^^^^^^^^^

- clean up pyproject.toml
- move tests and rename imports in tests
- rename python package to parallelprojpy and adapt setup.cfg
- add first version of pyproject.toml

1.2.16 (April 16, 2023)
^^^^^^^^^^^^^^^^^^^^^^^

- improve way to detect whether visible GPUs are present in the python API
- remove AS approximation of ``erff`` in openMP lib (too large inaccuracies)
- add TOF LM tests
- add listmode wrappers
- add TOF sino fwd test

1.2.15 (April 15, 2023)
^^^^^^^^^^^^^^^^^^^^^^^

- add TOF sino projector wrappers and first test
- BUGFIX: correct start and stop of loop over planes in cuda TOF sino projector when
  direction=2
- add adjointness test (indirect test for back projection)
- add first python unit test for non-tof fwd projection
- add first python wrappers for non-tof Joseph projectors

1.2.14 (February 15, 2023)
^^^^^^^^^^^^^^^^^^^^^^^^^^

- make target link libraries (m and OpenMP) private

1.2.13 (January 13, 2023)
^^^^^^^^^^^^^^^^^^^^^^^^^

- fix variable expansion in Config.cmake.in
- update README
- add link to arxiv preprint

1.2.12 (January 08, 2023)
^^^^^^^^^^^^^^^^^^^^^^^^^

- set CUDA_HOST_COMPILER only when using clang
- skip build of cuda lib if cuda is not present

1.2.11 (January 05, 2023)
^^^^^^^^^^^^^^^^^^^^^^^^^

- set default ``CMAKE_CUDA_HOST_COMPILER`` to ``CMAKE_CXX_COMPILER``

1.2.10 (December 30, 2022)
^^^^^^^^^^^^^^^^^^^^^^^^^^

- link parallelproj_c against libm (using PUBLIC link interface)
- use better way to test whether we have to link against libm
- add adjoint back projection test
- add more generic non-tof test that tests rays in all 3 directions

1.2.9 (December 09, 2022)
^^^^^^^^^^^^^^^^^^^^^^^^^

- BUGFIX: correct calculation of ``x_pr2`` when principal direction is 0

1.2.8 (December 02, 2022)
^^^^^^^^^^^^^^^^^^^^^^^^^

- do not install test binaries
- require CXX compiler only for CUDA

1.2.6 (November 18, 2022)
^^^^^^^^^^^^^^^^^^^^^^^^^

- clean up CMake logic

1.2.5 (November 11, 2022)
^^^^^^^^^^^^^^^^^^^^^^^^^^

- add conditions to nested if-else when adding cuda subdir

1.2.4 (November 10, 2022)
^^^^^^^^^^^^^^^^^^^^^^^^^

- add fatal error if cuda lib is to be built but no cuda compiler is found

1.2.3 (November 04, 2022)
^^^^^^^^^^^^^^^^^^^^^^^^^

- add skip option for cmake

1.2.2 (November 03, 2022)
^^^^^^^^^^^^^^^^^^^^^^^^^

- read version from package.json
- add conda build
