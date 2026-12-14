Subset algorithms that converge
===============================

Subsets
-------

The data are split into :math:`m` subsets (for sinograms: interleaved
views, e.g. views :math:`k, k + m, k + 2m, \dots` in subset :math:`k`; for
listmode: interleaved events), so that

.. math::

    D(x) = \sum_{k=1}^{m} D_k(x), \qquad
    \Phi(x) = \sum_{k=1}^{m} f_k(x), \quad f_k = D_k + \tfrac{\beta}{m} R .

Every subset "sees" the whole image, so :math:`m\, \nabla f_k(x)` is a cheap
(one subset projection, :math:`1/m` of a data pass) but noisy estimate of
:math:`\nabla \Phi(x)`.  An **epoch** is one sweep over all subsets; the cost
unit is the **data pass**, one forward and one back projection of all data.

Ordered subsets: fast, but no convergence
-----------------------------------------

OSEM :footcite:p:`Hudson1994`, OS-MAP-EM and SGD take one update per subset
with :math:`m\, \nabla f_k` (or the subset EM statistic scaled by :math:`m`).
In the first epochs this is almost :math:`m` times faster than the full
algorithm.  But the subset gradients do not vanish at the solution, so with a
fixed :math:`m` and step size the iterates end in a **limit cycle** around
the solution, and the objective stalls and oscillates.  Decreasing the step
size (relaxation, e.g. BSREM :footcite:p:`Ahn2003`, used clinically with the
RDP) restores convergence, but then the late iterations become slow.

Variance reduction
------------------

Variance-reduced methods replace :math:`m \nabla f_k(x)` by an estimate
:math:`g` that is **unbiased** (its average over :math:`k` is
:math:`\nabla \Phi(x)`) and whose **variance vanishes** as the iterates
converge.  Then fixed step sizes and subset updates converge.  For PET with
the RDP see :footcite:t:`Twyman2023`.  Three variants are useful here, all
started from a quick OSEM image (one epoch) and all using the preconditioner
:math:`p` of :doc:`preconditioners` or the MAP-EM update of :doc:`mm`.

SVRG
^^^^

SVRG :footcite:p:`Johnson2013` stores the subset gradients at an **anchor**
image :math:`\tilde x` (recomputed every few epochs, e.g. every second one)
and uses

.. math::

    g = \nabla \Phi(\tilde x) + m \bigl(\nabla f_k(x) - \nabla f_k(\tilde x)\bigr),
    \qquad x \leftarrow \bigl[x - p \odot g\bigr]_+ ,

with the preconditioner :math:`p` (majorizer curvature, floor), recomputed at
the anchors, and step size 1.  At an anchor also a full gradient step is
taken.  An epoch with an anchor costs **2 data passes**, the others 1.

SAGA-EM
^^^^^^^

SAGA :footcite:p:`Defazio2014` stores one quantity per subset and updates it
when the subset is visited, so no anchor passes are needed.  Combined with
MAP-EM: store the back projected ratios :math:`r^{(k)} = A_k^T (y_k / \bar
y_k)` of every subset (recall :math:`\nabla D = S - \sum_k r^{(k)}`), and in
an update of subset :math:`k`

.. math::

    \hat r = \sum_j r^{(j)}_{\rm stored} + m \bigl(r^{(k)}(x) - r^{(k)}_{\rm stored}\bigr),
    \qquad r^{(k)}_{\rm stored} \leftarrow r^{(k)}(x),
    \qquad \hat e = x \odot \max(\hat r, 0),

followed by the MAP-EM update of :doc:`mm` with the statistic :math:`\hat e`
and the full sensitivity :math:`S`.  This is SAGA's gradient estimate,
turned into an EM-type step.  Cost: **1 data pass per epoch**, plus one to fill
the store at the start image.

.. warning::

   Apply the variance reduction to :math:`r`, not to the EM statistic
   :math:`e = x \odot r`.  Every stored :math:`e^{(k)}` contains the image at
   which it was computed, and :math:`m` times the difference of the current
   and the stored images is fed back into the next update without damping:
   in our tests the SAGA estimate of :math:`e` diverged.

sEM-VR
^^^^^^

Stochastic EM with variance reduction :footcite:p:`Chen2018` applies the
SVRG idea to the EM statistic:

.. math::

    \hat e = e(\tilde x) + m \bigl(e^{(k)}(x) - e^{(k)}(\tilde x)\bigr),
    \qquad e^{(k)}(x) = x \odot r^{(k)}(x),

clipped at 0, followed by the MAP-EM update.  Anchors as in SVRG (2 data
passes per anchor epoch).

Properties
^^^^^^^^^^

- **MM-type updates** (SAGA-EM, sEM-VR) keep the image positive, need no
  step size, and a voxel at 0 can recover; they need the curvature of the
  prior to be a **majorizer**.  Their variance-reduced statistics can become
  negative and are clipped, which removes the convergence guarantee (in
  practice: rarely active in our tests).
- **SVRG** only needs gradients and the preconditioner; negative estimates
  are harmless.  With step size 1 and the projection on :math:`x \geq 0`
  there is no formal guarantee either, but with the majorizer preconditioner
  and the floor it was robust in all our tests.
- Incremental EM without variance reduction (COSEM / MISO
  :footcite:p:`Neal1998,Hsiao2002,Mairal2015`) also converges, but per data
  pass it is hardly faster than MAP-EM without subsets.

In a 2D test (non-TOF, 8 subsets), SVRG was fastest in the first data
passes and SAGA-EM after about 15 passes; both reached a relative objective
gap of :math:`10^{-3}` in about 40 - 50 data passes, where OS-MAP-EM stalled
at about :math:`5 \cdot 10^{-3}`.  sEM-VR behaved like SVRG.  In 3D TOF tests with sinogram and listmode data
(:ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py`,
:ref:`sphx_glr_auto_examples_04_listmode_algorithms_00_run_listmode_svrg_saga_em.py`;
RDP with :math:`\gamma = 4`, :math:`\kappa`, 12 subsets), SVRG was ahead
of SAGA-EM by one to two data passes, and both left OS-MAP-EM behind after
about 4 data passes.

Costs and memory
----------------

Per epoch (:math:`m` subset updates), with :math:`P` the cost of one data
pass and :math:`J` the number of voxels:

.. list-table::
   :header-rows: 1
   :widths: 20 22 30 28

   * - algorithm
     - data passes / epoch
     - extra storage (images)
     - per subset update (no projection)
   * - OS-MAP-EM
     - 1
     - :math:`\leq m` (subset sensitivities)
     - prior gradient + curvature
   * - SVRG (anchor every 2nd epoch)
     - 1.5
     - :math:`m + 3` (subset gradients, full gradient, anchor, :math:`p`)
     - prior gradient
   * - SAGA-EM
     - 1 (+1 once to fill the store)
     - :math:`m + 1` (stored ratios and their sum)
     - prior gradient + curvature
   * - sEM-VR (anchor every 2nd epoch)
     - 1.5
     - :math:`m + 1` (anchor statistics)
     - prior gradient + curvature

The projections dominate everything else.  Example: a 3D TOF sinogram of a
clinical scanner (:math:`\approx 1.6 \cdot 10^8` LORs :math:`\times` 27 TOF
bins :math:`\approx 4.4 \cdot 10^9` bins) needs 17.5 GB per float32 sinogram
for the data and another 17.5 GB for the contamination, while an image of
:math:`256 \times 256 \times 89` voxels needs 23 MB, so that the :math:`m =
28` stored images of any of the variance-reduced methods need only about
0.7 GB.  The **memory does not distinguish the algorithms** (and all of them
can stream the data subset by subset from host memory); the number of data
passes per epoch and the robustness do.  At clinical count levels, listmode
data (a few GB for :math:`10^8` events) are much smaller than a TOF
sinogram.

Practical recipe
----------------

1. Warm start: one epoch of OSEM from a uniform image (0 outside the field
   of view).
2. :math:`\kappa` weights (if wanted) from the heavily smoothed warm-start
   image.
3. SVRG with the preconditioner :math:`\underline{x} / (S + c(\underline{x})\,\underline{x})`
   (majorizer :math:`c`, floor), step size 1, anchor every second epoch --
   or SAGA-EM with the majorizer and the stored ratios computed at the
   start image.  (Filling the store during the OSEM warm start saves one
   data pass, but the stored ratios then belong to very different images,
   and SAGA-EM was slower and erratic in its first epochs.)
4. Monitor the objective (float64 sums) against data passes.

Examples
--------

- :ref:`sphx_glr_auto_examples_03_algorithms_00_run_mlem_osem.py` --
  MLEM and OSEM: why OSEM does not converge.
- :ref:`sphx_glr_auto_examples_03_algorithms_04_run_svrg_saga_em.py` --
  OS-MAP-EM, SVRG and SAGA-EM with sinogram data.
- :ref:`sphx_glr_auto_examples_04_listmode_algorithms_00_run_listmode_svrg_saga_em.py` --
  the same with listmode data.

References
----------

.. footbibliography::
