Changelog
=========

3.x
---

3.0.0 (Dec 15, 2026)
^^^^^^^^^^^^^^^^^^^^

Highlights: ``pip install "parallelproj[cpu|cuda12|cuda13]"``; tabulated
(non-Gaussian) and per-LOR TOF kernels; STIR Interfile images and projection
data; sinogram-based, shift-variant resolution models; one
:class:`.PairwisePrior` class for quadratic, log-cosh and relative difference
priors with configurable neighbourhoods and a separable majorizer; asynchronous
GPU projections on the current CUDA stream; a restructured example gallery with
real data (PETRIC, GE Discovery MI), Colab notebooks and a new *Theory* section.

Breaking changes
~~~~~~~~~~~~~~~~

No public functions or classes were removed or renamed.  The following
changes can break code written for 2.x:

- **parallelproj-core 3.x is required** (`#164
  <https://github.com/KUL-recon-lab/parallelproj/issues/164>`_).
  ``import parallelproj`` imports the backend and raises an ``ImportError``
  with the install commands if it is missing or not version 3.x.
- **TOF projections change slightly** (backend 3.0): the Gaussian TOF kernel
  is truncated at ``num_sigmas`` sigma *inside* a TOF bin and normalised to
  unit weight (single bin weights change by up to ~1e-3 near the window
  edges; the sum over the TOF bins equals the non-TOF projection), a listmode
  event gets exactly the value of its TOF sinogram bin, and all TOF projectors
  use tabulated kernels (a Gaussian ``sigma_tof`` differs from the closed form
  by < 1e-6).  Tight comparisons with 2.x TOF results break.
- **Objective values of the Poisson log-likelihoods** (`#167
  <https://github.com/KUL-recon-lab/parallelproj/issues/167>`_).
  :class:`.NegPoissonLogL` returns the Poisson deviance
  :math:`\sum_i \bar{y}_i - y_i - y_i \log(\bar{y}_i / y_i)`, which differs
  from 2.x by the constant :math:`\sum_i y_i \log y_i - y_i` (in the default
  "safe epsilon" mode: the same with the shifted data :math:`y_i + \varepsilon`);
  :class:`.NegPoissonLogLListmode` differs by :math:`-N_\text{ev}` (the number
  of events), so that it equals the sinogram deviance minus
  :math:`\sum_i y_i \log y_i`.  Gradients, Hessians, proximal operators and
  minimisers are unchanged; stored or compared *absolute* values (reference
  values, logged curves, stopping rules) change.
- **GPU projections are asynchronous** (`#176
  <https://github.com/KUL-recon-lab/parallelproj/issues/176>`_): they are
  queued on the current CUDA stream of their arrays.  Results are unchanged and
  reading a result waits for it, but hand-written timing code must synchronise
  (``torch.cuda.synchronize()``, ``cupy.cuda.Device().synchronize()``) before
  reading the clock.
- **``dev``** is the device object of the arrays (``array_api_compat.device``,
  e.g. ``torch.device("cuda:0")``) for every object that has one: scanner
  modules and geometries, LOR descriptors (incl.
  :class:`.TabulatedSinogramLORDescriptor`), projectors, sinogram operators
  (axial compression, segment selection, mashing, resolution) and
  ``MatrixOperator`` / ``ElementwiseMultiplicationOperator``.  Scanners, LOR
  descriptors and the operators built from them returned the device as passed
  by the user (e.g. the string ``"cuda"``, or ``None`` for array-api-strict);
  ``ParallelViewProjector3D``, ``RegularPolygonPETProjector``,
  ``ListmodePETProjector``, the matrix /
  elementwise operators and the axial compression / segment selection /
  mashing operators (which now also have ``xp``) had no ``dev``.  The value
  works as ``device=`` argument as before; compare devices with
  ``array_api_compat.device`` instead of strings.
- **Immutable** :class:`.TOFParameters`: a frozen dataclass (use
  :func:`dataclasses.replace` to change a field) with the new fields
  ``kernel`` and ``kernel_scale``.  ``num_tofbins`` is stored as ``int``,
  ``tofbin_width`` and ``num_sigmas`` as ``float``; an infinite
  ``tofbin_width`` or ``num_sigmas`` raises ``ValueError``.
- **Sinogram to listmode conversion needs a sinogram of the projector's
  shape**: ``RegularPolygonPETProjector.convert_sinogram_to_crystal_index_events``
  and ``convert_sinogram_to_listmode`` raise ``ValueError`` unless
  ``sinogram.shape == projector.out_shape``.  In 2.x a TOF sinogram was
  accepted by a non-TOF projector (TOF was taken from the sinogram
  dimensions) and a full sinogram by a projector with a ``views`` subset
  (which was ignored, see *Bug fixes*).
- **Mashing and axial compression keep the segment order of the input**
  (`#243 <https://github.com/KUL-recon-lab/parallelproj/issues/243>`_).
  ``SinogramAxialCompressionOperator(target_segment_order=None)`` (new
  default) and ``SinogramMashingOperator`` give an output with the
  :class:`.SegmentOrder` of the input Michelogram; before, the output was
  always ``POSITIVE_FIRST``.  Only ``NEGATIVE_FIRST`` inputs are affected:
  pass ``target_segment_order=SegmentOrder.POSITIVE_FIRST`` for the previous
  behaviour of the compression operator.  ``SinogramMashingOperator`` raises
  ``ValueError`` for a segment-restricted input
  (:meth:`.Michelogram.select_segments`), which gave an output with planes
  that could not receive data or failed with an internal error: mash first,
  then select segments.
- **``GaussianFilterOperator(in_shape, sigma, *, truncate=4.0,
  mode="reflect")``** has explicit arguments instead of forwarding
  ``**kwargs`` to ``gaussian_filter``: ``mode`` must be ``"reflect"``,
  ``"constant"`` or ``"wrap"`` (``ValueError`` otherwise), other scipy
  keywords (``order``, ``cval``, ``radius``, ``axes``, ``output``, ...) raise
  ``TypeError``.
- **Stricter input checks** (``ValueError`` unless noted), see *Bug fixes*:
  projector inputs of the wrong shape (they were projected silently);
  ``ListmodePETProjector`` event coordinates that are not of shape
  ``(num_events, 3)`` and ``event_tofbins`` that are not integers
  (``TypeError``), not of shape ``(num_events,)`` or outside the int16 range;
  an odd number of LOR endpoints per ring or a negative ``radial_trim`` of
  :class:`.RegularPolygonPETLORDescriptor`; ``EqualBlockPETProjector``
  ``num_chunks < 1``; ``build_bin_to_class`` with classes that do not
  partition the bins; ``get_distributed_views_and_slices`` with
  ``num_subsets`` outside ``[1, num_views]``; ``to_subset_mmap`` with subsets
  of different shapes.
- **Corrected results** of :class:`.SinogramMashingOperator` and
  :class:`.SinogramAxialCompressionOperator` for oblique planes and
  segment-restricted sinograms, see *Bug fixes*.
- **Hessians of** :class:`.C2Function`
  (`#185 <https://github.com/KUL-recon-lab/parallelproj/issues/185>`_,
  `#230 <https://github.com/KUL-recon-lab/parallelproj/issues/230>`_):
  :meth:`.C2Function.hessian_diag` is new and computed from ``_hessian_diag``.
  Custom subclasses that only implement the 2.x method ``_hessian_diag_vec_prod``
  keep working for :meth:`.C2Function.hessian_vec_prod` (with a
  ``DeprecationWarning``), but ``hessian_diag`` raises
  ``NotImplementedError`` for them: implement ``_hessian_vec_prod`` and
  ``_hessian_diag``.  ``C2AffineObjective.hessian_diag`` raises
  ``NotImplementedError`` for a non-separable inner function; custom separable
  subclasses used inside a :class:`.C2AffineObjective` must set
  :attr:`.C2Function.is_separable`.
- **NumPy >= 1.26** is required (2.x: 1.23).
- **Removed from the private, examples-only** ``parallelproj._examples_utils``:
  ``neighbor_offsets``, ``neighbor_difference_and_sum``, ``neighbor_product``,
  ``SmoothFunction``, ``SmoothFunctionWithDiagonalHessian`` and ``RDP`` (use
  :class:`.NeighbourDifference` and :class:`.PairwisePrior` /
  :class:`.RelativeDifferencePrior`).
- **Example pages were renamed and reorganised** (see *Examples and
  documentation*); links to 2.x example pages change.

Deprecations
~~~~~~~~~~~~

Still working, with a ``DeprecationWarning``:

- ``C2Function.hessian_diag_vec_prod``: its name suggested
  :math:`\operatorname{diag}(H_f(x)) \odot v`, but composite functions
  (:class:`.C2AffineObjective`, :class:`.NegPoissonLogLListmode`) returned the
  full Hessian-vector product.  Use :meth:`.C2Function.hessian_vec_prod`, or
  ``hessian_diag(x) * v`` for the diagonal product.
- Subclasses implementing ``_hessian_diag_vec_prod`` (see *Breaking changes*).

New features
~~~~~~~~~~~~

Installation
""""""""""""

- **pip install** (`#218 <https://github.com/KUL-recon-lab/parallelproj/issues/218>`_,
  `#219 <https://github.com/KUL-recon-lab/parallelproj/issues/219>`_):
  parallelproj is on PyPI.  The extras ``[cpu]``, ``[cuda12]`` and
  ``[cuda13]`` install the compiled backend (the ``parallelproj-core*`` wheels
  of libparallelproj) and the runtime dependencies, see
  :ref:`installation-pip`; conda-forge stays the recommended route.
  ``import parallelproj`` explains what to install if the backend or NumPy is
  missing, and warns if more than one backend wheel is installed.  Releases
  are uploaded automatically (``.github/workflows/pypi.yml``, trusted
  publishing).

PET geometry, TOF and data
""""""""""""""""""""""""""

- **Tabulated TOF kernels and per-LOR TOF parameters** (`#166
  <https://github.com/KUL-recon-lab/parallelproj/issues/166>`_): new
  :class:`.TOFKernel`, a TOF kernel given as a table of its cumulative
  distribution (``TOFKernel.gaussian``, ``TOFKernel.from_pdf``,
  ``TOFKernel.from_cdf``), for measured, asymmetric or tailed kernels:
  ``TOFParameters(..., kernel=k, kernel_scale=s)`` instead of ``sigma_tof``.
  ``sigma_tof`` / ``kernel_scale`` and ``tofcenter_offset`` can be given per
  LOR (sinogram projectors: one value per LOR of the descriptor; listmode: per
  event); scalars cost nothing extra.  New properties ``tof_kernel``,
  ``scale``, ``is_lor_dependent`` and :attr:`.TOFParameters.tof_window_bins`;
  :func:`parallelproj.tof.tof_max_window_bins` gives the largest TOF window
  of the backend (64 bins), and :class:`.TOFParameters` warns when it is
  exceeded.  The TOF unlisting helpers and ``show_tof_bins`` support only a
  scalar ``tofcenter_offset`` (``NotImplementedError`` for per-LOR offsets).
  New example ``02_pet_sinogram_projections/06_run_tof_kernels``.
- **Tabulated sinogram LOR descriptor** (part of `#208
  <https://github.com/KUL-recon-lab/parallelproj/issues/208>`_):
  :class:`.TabulatedSinogramLORDescriptor` describes a sinogram by tables of
  its LOR endpoints in mm (transaxial per view and radial bin, axial per
  plane), e.g. for data preprocessed by STIR with mashed views, any axial
  compression or detectors in blocks.  It works with
  :class:`.RegularPolygonPETProjector` (non-TOF, TOF, view subsets,
  ``fov_mask``);
  :meth:`.TabulatedSinogramLORDescriptor.from_lor_descriptor` tabulates a
  :class:`.RegularPolygonPETLORDescriptor` (identical LORs).  Its default
  sinogram order is ``VRP``: in ``benchmarks/05_sinogram_order_petric_scanners.py``
  (mMR- and Vision-600-like geometries, GPU), orders with the planes innermost
  and the scanner axis as the last image axis were up to 21x faster.
  :class:`.RegularPolygonPETLORDescriptor` has a new ``symmetry_axis``
  property.
- **STIR Interfile I/O: new module** ``parallelproj.io.interfile`` (part of
  #208).

  - :func:`.read_image` / :func:`.write_image`: 3D single-frame STIR images
    (``.hv`` + raw data; float or integer, either byte order, data offset,
    scale factor) in parallelproj's axis order ``(x, y, z)``, with an
    :class:`.ImageGeometry` (shape, voxel size, first pixel offset; stored
    as plain ``int`` / ``float`` and checked); :func:`.read_header` parses
    any Interfile header.  The keys parallelproj
    needs are checked (unsupported values raise ``ValueError``); other keys
    are ignored.  ``write_image`` takes the path of the header (``.hv``); the
    path of a data file (``.v``) raises ``ValueError``.
  - :func:`.read_projdata`: STIR projection data (``.hs``) of cylindrical
    scanners (non-arc-corrected, non-TOF or TOF, mashed views, any
    ring-difference range per segment, span or GE layout) and of
    ``BlocksOnCylindrical`` scanners (non-TOF, span 1, unmashed; identical to
    STIR 6.3's LORs to 0.003 mm) into a :class:`.ProjData` with a
    :class:`.TabulatedSinogramLORDescriptor`,
    the :class:`.TOFParameters` and the data in the fast ``VRP`` layout with
    the TOF axis last; optionally a view subset or a ``.npy`` memmap cache.
    :attr:`.ImageGeometry.gantry_origin` gives the image origin in the frame
    of these LORs.
  - ``scripts/check_stir_projdata.py`` checks the geometry against real data,
    ``scripts/compare_stir_forward_projection.py`` compares STIR's (>= 6.3)
    forward projection with parallelproj's, bin by bin.

- **Sinogram-based, shift-variant resolution models**: new
  :class:`.SinogramResolutionOperator` (`#220
  <https://github.com/KUL-recon-lab/parallelproj/issues/220>`_), the
  :math:`R_{\mathrm{sino}}` in :math:`A = M R_{\mathrm{sino}} P R_{\mathrm{img}}`:
  a dense radial kernel matrix (one for all planes or one per plane group)
  and axial kernel matrices per plane group (planes of different segments are
  never mixed), for non-TOF and TOF sinograms, all sinogram axis orders, view
  subsets and both sinogram LOR descriptors, with an exact adjoint.  New
  module :mod:`parallelproj.resolution` (part of #208):
  :func:`.doi_radial_kernel` (radial kernel of the depth-of-interaction
  blurring of crystals without DOI measurement, plus an optional Gaussian),
  :func:`.mean_interaction_depth` and :func:`.sinogram_radial_positions`.
- **Sorted listmode events**: new :meth:`.ListmodePETProjector.event_sort_order`
  returns the order that sorts TOF listmode events by the direction of their
  LOR and the position of their TOF bin in the image
  (``parallelproj_core.tof_lm_sort_key``).  Sorting the events once before a
  reconstruction makes the TOF listmode projections on GPUs up to an order of
  magnitude faster (many events, large image); see the listmode SVRG / SAGA-EM
  example.

Priors and optimisation
"""""""""""""""""""""""

- **Neighbourhoods with distance weights** (`#194
  <https://github.com/KUL-recon-lab/parallelproj/issues/194>`_): new
  :class:`.NeighbourDifference` operator, differences
  :math:`x_{j + o_k} - x_j` for a configurable set of offsets (``"axis"``,
  ``"full"`` :math:`3^d - 1` neighbourhood, ``"radius"``, explicit offsets,
  optionally restricted to some axes), every pair once (as in STIR), with
  optional distance weights (``"inverse"``, ``"inverse_squared"``) for
  non-isotropic voxels (``offset_weights``, ``pair_weights(x)``,
  :meth:`.NeighbourDifference.pair_slices`).
- **PairwisePrior** (`#196
  <https://github.com/KUL-recon-lab/parallelproj/issues/196>`_, `#198
  <https://github.com/KUL-recon-lab/parallelproj/issues/198>`_): new
  :class:`.PairwisePrior`, :math:`\sum_{(j,k)} w_{jk} \psi(x_k, x_j)` over the
  pairs of a :class:`.NeighbourDifference`, with the pair potentials
  :class:`.QuadraticPotential`, :class:`.LogCoshPotential` and
  :class:`.RelativeDifferencePotential` (or any :class:`.PairPotential`).
  Value, gradient, Hessian-vector product, Hessian diagonal and separable
  majorizer are implemented once.  Pair weights: the distance weights of the
  neighbourhood times :math:`\kappa_j \kappa_k` (``kappa`` voxel map) times
  optional per-pair ``weights``.  All methods loop over the offsets, so the
  peak memory is a few images, independent of the neighbourhood (RDP, 3D,
  3 x 3 x 3 neighbourhood: majorizer 273 -> 12 images, gradient 119 -> 10,
  about 2x faster; ``benchmarks/04_pairwise_prior_memory.py``).
- **Relative difference prior** (`#192
  <https://github.com/KUL-recon-lab/parallelproj/issues/192>`_):
  :class:`.RelativeDifferencePrior`, a :class:`.PairwisePrior` with the
  :class:`.RelativeDifferencePotential`
  (:math:`(x_j - x_k)^2 / (x_j + x_k + \gamma |x_j - x_k| + \varepsilon)`,
  for :math:`x \geq 0`); with the full 3 x 3 x 3 neighbourhood and
  inverse-distance weights its value equals STIR's RDP.
  :meth:`.RelativeDifferencePrior.kappa_weights` gives the weights of Tsai et
  al.  Its ``separable_majorizer_curvature`` is the optimal curvature of the
  isotropic quadratic majorizer of every pair,
  :math:`H(r, t; \gamma) / (x_j + x_k + \varepsilon)`, computed numerically
  with a safety margin (at least 1.5 %); unlike
  :math:`2\,\operatorname{diag}(H)` it majorizes the prior everywhere.  The
  tables of :math:`H` for :math:`\gamma \in \{0, 1, 2, 4, 8, 16, 32\}` ship
  with parallelproj (``parallelproj/_rdp_tables.json``, 33 x 33 nodes, readable
  from any language; `#205
  <https://github.com/KUL-recon-lab/parallelproj/issues/205>`_); other values
  are computed on first use (about 20 s) and cached on disk
  (``~/.cache/parallelproj`` or ``$PARALLELPROJ_CACHE_DIR``).
  ``scripts/build_rdp_tables.py`` regenerates the shipped file.
- **Separable majorizers and Hessians of C2 functions** (`#185
  <https://github.com/KUL-recon-lab/parallelproj/issues/185>`_, `#187
  <https://github.com/KUL-recon-lab/parallelproj/issues/187>`_):

  - :meth:`.C2Function.hessian_vec_prod` (:math:`H_f(x)\, v`) and
    :meth:`.C2Function.hessian_diag` (:math:`\operatorname{diag}(H_f(x))`;
    :math:`|A|^{2\,T} \operatorname{diag}(H_g)` for a
    :class:`.C2AffineObjective` with a separable inner function, see
    :attr:`.C2Function.is_separable`);
  - :meth:`.C2Function.separable_majorizer_curvature`: a curvature
    :math:`c(x) \geq 0` of a separable quadratic majorizer (Huber's optimal
    curvature for :class:`.LogCosh`, exact for
    :class:`.HalfSquaredL2Deviation`, De Pierro's surrogate
    :math:`|A|^T (c_g \odot |A| 1)` for :class:`.C2AffineObjective`, the sum
    for :class:`.SumC2Function`), for majorize-minimize steps and safe
    preconditioners;
  - :func:`.diagonal_em_preconditioner`:
    :math:`\tilde x / (A^T 1 + c(\tilde x)\, \tilde x)` with a floor
    :math:`\tilde x = \max(x, 10^{-3} \bar x)`, so that voxels set to 0 are
    not stuck at 0;
  - :meth:`.LinearOperator.abs_apply`, :meth:`.LinearOperator.abs_adjoint`,
    :meth:`.LinearOperator.abs_sq_adjoint` and
    :attr:`.LinearOperator.nonnegative` (the PET projectors,
    :class:`.GaussianFilterOperator` and composites of non-negative operators
    are non-negative);
  - :class:`.LogCosh` has element-wise ``weights``.

- **Objective values usable for monitoring**: :class:`.NegPoissonLogL`
  (deviance, every term :math:`\geq 0`), :class:`.NegPoissonLogLListmode`,
  :class:`.LogCosh`, :class:`.HalfSquaredL2Deviation` and
  :class:`.MixedL21Norm` sum their values in float64 (where the backend
  supports it), so convergence monitoring and line searches work with
  float32 data and :math:`10^7`--:math:`10^9` bins.

GPU
"""

- **Projections on the current CUDA stream** (#176): all projectors pass the
  current stream of their arrays' GPU to the backend (PyTorch:
  ``torch.cuda.current_stream(device)``, CuPy:
  ``cupy.cuda.get_current_stream()``).  A projection behaves like any other
  PyTorch / CuPy operation: it is correctly ordered with the other work on
  that stream (also inside ``with torch.cuda.stream(s):``), and projections on
  several GPUs run at the same time when called one after another from one
  thread.  CPU arrays are not affected.

Examples and documentation
~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Reconstruction examples restructured** (`#195
  <https://github.com/KUL-recon-lab/parallelproj/issues/195>`_), in a
  learning order, all MAP examples with :class:`.PairwisePrior`:

  - sinogram (``03_algorithms``, 10 examples): 00 MLEM and OSEM, 01 FBP,
    02 MAP-EM and preconditioned gradient descent (log-cosh and RDP),
    03 why the curvature of the prior must be a majorizer (RDP with
    :math:`\gamma` = 4 and 32, preconditioner floor, :math:`\kappa`
    weights, log-cosh), 04 subset methods that converge (SVRG and SAGA-EM
    against OS-MAP-EM, 3D TOF), 05 PDHG / SPDHG with DTV, 06 TOF variance,
    07 memory-mapped OSEM, 08 ``NegPoissonLogL`` modes, 09 resolution models
    (noise-free 200 ps TOF data of an 80 cm scanner, image-based and image +
    sinogram resolution models);
  - listmode: 00 listmode SVRG and SAGA-EM (with a check that the listmode
    and sinogram log-likelihoods differ by a constant), 01 listmode SPDHG;
  - transmission (MLTR / SPS, OS-MLTR / SVRG, MAPTR, MLAA): log-cosh via
    ``PairwisePrior(LogCoshPotential(delta), ...)``, preconditioners with the
    separable majorizer of the prior;
  - PyTorch: new 02 projection layers on multiple GPUs with CUDA streams
    (`#177 <https://github.com/KUL-recon-lab/parallelproj/issues/177>`_);
  - new section ``07_real_data``: reconstruction of the PETRIC challenge data
    (PETRIC 1 and 2, non-TOF and TOF) without STIR: reading the data and
    checking the forward model (with the residuals that reveal errors of the
    correction factors), post-smoothed OSEM and PETRIC's MAP problem (RDP)
    solved with a few epochs of preconditioned SVRG; and TOF OSEM of a 2 h
    NEMA image quality phantom acquisition of a GE Discovery MI 4-ring PET/CT
    (sinograms from Zenodo).  The data must be downloaded first; these
    examples are not run when the documentation is built;
  - 2.x examples that were renamed or replaced: sinogram
    ``00_run_mlem_osem_svrg`` -> ``00_run_mlem_osem`` (SVRG is in 04),
    ``01_run_sgd_svrg`` -> ``04_run_svrg_saga_em``, ``04_run_depierro`` ->
    ``02_run_map_em_pgd``, ``03_run_fbp`` -> ``01_run_fbp``, and
    ``02_run_pdhg_spdhg_dtv`` / ``05_run_tof_variance`` /
    ``06_run_osem_memmap`` / ``07_run_mlem_negpoissonlogl_modes`` are now
    05 / 06 / 07 / 08; listmode ``00_run_listmode_mlem_osem_svrg`` and
    ``01_run_listmode_sgd_svrg`` -> ``00_run_listmode_svrg_saga_em``,
    ``02_lm_spdhg`` -> ``01_lm_spdhg``.

- **Open in Colab** (replaces Binder): every example page has an *Open in
  Colab* button.  The
  notebooks (branch ``colab-notebooks``, ``.github/workflows/colab_notebooks.yml``)
  start with a setup cell that installs ``parallelproj[cuda12]`` on a GPU
  runtime (``[cpu]`` otherwise) and downloads the files the example needs.
- **New "Theory" section**: the reconstruction problem, majorize-minimize
  (MLEM, MAP-EM, the EM surrogate with Jensen's inequality), the curvature of
  the prior (Hessian diagonal versus separable majorizer), diagonal
  preconditioners (floor, mask; :doc:`/theory/preconditioners` shows that the
  preconditioned gradient step is one Newton step on De Pierro's MAP-EM
  surrogate), convergent subset algorithms (SVRG, SAGA-EM, sEM-VR) and a
  checklist.
- **Example gallery look** (`#178
  <https://github.com/KUL-recon-lab/parallelproj/issues/178>`_): all examples
  follow one template (learning goals, numbered sections, summary and next
  steps) with a shared figure style (colour-vision-deficiency-safe colours,
  static figures of ``show_vol_cuts`` in the documentation), axis labels
  ``x0``, ``x1``, ``x2``, and text that contradicted the code or the results
  was corrected (e.g. the FBP image was about 9 times too large).  The
  interactive viewer ``show_vol_cuts`` can apply a Gaussian post filter
  (``post_filter=True``).
- **Shorter documentation build** (`#169
  <https://github.com/KUL-recon-lab/parallelproj/issues/169>`_): the slowest
  iterative examples run fewer iterations on the CPU (as on Read the Docs) and
  say so; ``PARALLELPROJ_EXAMPLES_FULL_ITERATIONS=1`` runs the full numbers.
  No example computes an RDP table.
- New API page :doc:`api_core` for :class:`.Array`, :func:`.to_numpy_array`
  and :func:`.empty_cuda_cache`.

Bug fixes
~~~~~~~~~

- **Edge cases found in the pre-release review**
  (`#244 <https://github.com/KUL-recon-lab/parallelproj/issues/244>`_):

  - ``VstackOperator`` lost the imaginary part when a complex operator (or a
    complex ``scale``) was applied to a real array; a ``np.complex64``
    ``scale`` was stored as its real part.
  - ``LinearOperator.norm`` returned ``nan`` for a zero operator (now ``0``).
  - ``NegPoissonLogLListmode`` failed for an empty event list (e.g. an empty
    subset).
  - ``ListmodePETProjector`` failed for strided 1D arrays of array libraries
    other than NumPy, CuPy and PyTorch.
  - ``ParallelViewProjector2D.show_views`` drew the image at the wrong
    position for an off-centre image origin.
  - NumPy integers are accepted for the integer arguments of
    ``Michelogram`` and of the compression, mashing and segment selection
    operators (``bool`` is not).
- **``SinogramMashingOperator`` put oblique planes into the mirror segment**
  (`#227 <https://github.com/KUL-recon-lab/parallelproj/issues/227>`_): the
  fine ring pair ``(s, e)`` went to the coarse plane ``(e // M, s // M)``, so
  even ``transaxial_factor = axial_factor = 1`` was not the identity.  The
  coarse plane now follows the orientation of the coarse LOR, and for the few
  bins whose coarse LOR runs the other way the TOF axis is reversed.  Mashed
  sinograms of axially non-uniform objects change.  ``coarse_scanner`` keeps
  ``phi0`` of the fine scanner, and a ``transaxial_factor`` that leaves an odd
  number of coarse LOR endpoints per ring raises a clear ``ValueError``.
- **Companion descriptors keep the sinogram layout** (#227):
  ``SinogramAxialCompressionOperator.out_lor_descriptor`` and
  ``SinogramMashingOperator.coarse_lor_descriptor`` dropped
  ``lor_endpoint_order`` and ``view0_shift``, so projectors built on them did
  not match the compressed / mashed data.
- **Axial compression of a segment-restricted span-1 sinogram** (#227) gave
  NaN in ``mode="average"`` and an infinite ``norm()``.  The output now keeps
  only the target segments that the input fills; partially filled target
  segments raise a ``ValueError`` that names the span-1 segments to select.
- **``build_bin_to_class``** (#227) returned uninitialised memory for bins in
  no class; it now raises ``ValueError`` unless the classes partition the
  bins.
- **``RegularPolygonPETLORDescriptor`` validation** (#227): an odd number of
  LOR endpoints per ring (zero-length LORs) and a negative ``radial_trim``
  raise ``ValueError``; an odd number of polygon sides warns (the radial
  sinogram symmetries do not hold).
- **Unlisting with ``LOREndpointOrder.END_START``**
  (`#228 <https://github.com/KUL-recon-lab/parallelproj/issues/228>`_):
  ``regular_polygon_events_to_sinogram`` put every oblique event into the
  mirror segment.
- **Sinogram to listmode with a views subset** (#228):
  ``convert_sinogram_to_crystal_index_events`` / ``convert_sinogram_to_listmode``
  ignored the projector's ``views``.  They now use the crystal pairs of the
  projected views and require a sinogram of the projector's ``out_shape``.
- **TOF windows of more than 64 bins were truncated silently**
  (`#229 <https://github.com/KUL-recon-lab/parallelproj/issues/229>`_): the
  backend truncates and renormalizes wider kernels, warning only for CPU
  arrays.  :class:`.TOFParameters` now warns on creation on every device.
- **Toggling ``RegularPolygonPETProjector.tof``** (#229) did not update
  ``out_shape``.
- **Projector inputs** (#229): float64 or non-contiguous (e.g. transposed)
  arrays failed with an opaque backend error, and with them
  ``LinearOperator.norm()`` and the default ``adjointness_test()`` of every
  projector.  Inputs are now cast to float32 and made contiguous (outputs stay
  float32).  An input of the wrong shape was projected without an error; it
  now raises ``ValueError``.  ``ListmodePETProjector`` casts the event coordinates to float32
  and ``event_tofbins`` to ``int16`` and checks their shapes.  ``norm()`` has a new ``dtype``
  argument.
- **``TOFParameters`` validation** (#229): ``num_tofbins=27.0`` was stored
  as a float and infinite ``tofbin_width`` / ``num_sigmas`` were accepted.
- **``EqualBlockPETProjector(num_chunks=...)``** (#229): ``0`` raised
  ``ZeroDivisionError`` and negative values returned zeros.
- **``adjointness_test()`` / ``norm()`` of ``ParallelViewProjector3D`` on a
  GPU** created the test arrays on the CPU when called without ``dev``.
- **``GaussianFilterOperator`` was not self-adjoint for some keyword
  arguments** (`#230 <https://github.com/KUL-recon-lab/parallelproj/issues/230>`_),
  e.g. ``mode="nearest"`` / ``"mirror"`` (adjointness errors of up to 3 %),
  ``order != 0`` or ``cval != 0``.  It now takes only ``sigma``, ``truncate``
  and ``mode`` (see *Breaking changes*), which also work on CuPy < 14.
- **``NegPoissonLogL`` with integer counts** (#230) failed on PyTorch and
  array-api-strict; integer data are now cast to the default floating dtype.
  With ``enable_extra_checks``, exact mode also warns for negative ``x`` at
  bins with zero counts.
- **Log-cosh in float32** (#230): the values of ``LogCosh`` lost all
  accuracy for small arguments (cancellation); they now use :math:`\log(1 + 2\sinh^2(z/2))` there.  The
  log-cosh Hessians used :math:`1 - \tanh^2(z)`, which is exactly 0 from
  :math:`|z| \approx 9` in float32; they now use
  :math:`4 e^{-2|z|} / (1 + e^{-2|z|})^2`.
- **``to_subset_mmap`` with subsets of different shapes**
  (`#231 <https://github.com/KUL-recon-lab/parallelproj/issues/231>`_)
  silently broadcast one-view subsets, or failed with a NumPy error and left
  the partly written file behind; it now raises ``ValueError`` (no file is
  left behind), also for an empty list of subsets.
- **``get_distributed_views_and_slices(1, ...)``** (#231) returned no
  subsets.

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
  :attr:`.Michelogram.span` returns ``None``.  Combine it with a matching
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
