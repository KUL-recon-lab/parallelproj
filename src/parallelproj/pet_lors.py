"""PET line-of-response (LOR) descriptors - definition of PET sinograms / histograms

Defines how detector endpoint pairs map to sinogram bins (plane, view, radial
bin) through the :class:`Michelogram` axial layout and the
:class:`RegularPolygonPETLORDescriptor` class.  Also covers sinogram axis
ordering conventions, zig-zag crystal pairing, and utilities for computing
LOR start/end coordinates and visualising the scanner geometry.
Moreover, also implements :class:`EqualBlockPETLORDescriptor` that allows to
define PET data histograms for scanners consisting of equal Block without cylindrical
symmetry.
"""

from __future__ import annotations

import dataclasses

import abc
import enum
import warnings
from collections.abc import Sequence
from types import ModuleType

import numpy as np
import array_api_compat
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle


from mpl_toolkits.mplot3d import Axes3D

from ._backend import Array, to_numpy_array

from .operators import LinearOperator
from .tof import TOFParameters, _is_scalar, _scalar_value
from .pet_scanners import (
    ModularizedPETScannerGeometry,
    RegularPolygonPETScannerGeometry,
    RingEndpointOrdering,
)


class SinogramSpatialAxisOrder(enum.Enum):
    """order of spatial axis in a sinogram R (radial), V (view), P (plane)"""

    RVP = enum.auto()
    """[radial,view,plane]"""
    RPV = enum.auto()
    """[radial,plane,view]"""
    VRP = enum.auto()
    """[view,radial,plane]"""
    VPR = enum.auto()
    """[view,plane,radial]"""
    PRV = enum.auto()
    """[plane,radial,view]"""
    PVR = enum.auto()
    """[plane,view,radial]"""


class SinogramZigZagOrder(enum.Enum):
    """Zig-zag ordering of in-ring detector pairs for each sinogram view.

    For a scanner with :math:`n` detector endpoints per ring and view index 0,
    the two variants differ in which detector (start or end) steps first as the
    radial bin index increases from the central LOR outward.

    ``END_FIRST``
        The *end* detector steps first for each new radial pair.
        Pairs (start, end) at view 0, from the central LOR outwards:
        (0,n/2), (0,n/2-1), (1,n/2-1), (1,n/2-2), ...

    ``START_FIRST``
        The *start* detector steps first for each new radial pair.
        Pairs (start, end) at view 0, from the central LOR outwards:
        (0,n/2), (1,n/2), (1,n/2-1), (2,n/2-1), ...
    """

    END_FIRST = enum.auto()
    """End crystal steps first (default, historically used convention)."""
    START_FIRST = enum.auto()
    """Start crystal steps first."""


class ViewDirection(enum.Enum):
    """Direction in which the sinogram *view* index increases.

    View 0 is always the central LOR through detectors ``(0, N/2)``; this enum
    only controls whether increasing the view index advances the detector pair
    in the ``+`` or ``-`` direction around the ring.
    """

    PLUS = enum.auto()
    """View index increases with increasing detector index (default)."""
    MINUS = enum.auto()
    """View index increases with decreasing detector index."""


class RadialDirection(enum.Enum):
    """Direction in which the sinogram *radial* (tangential) index increases.

    The central radial bin always connects detectors ``(0, N/2)``; this enum
    controls which side of the centre positive radial offsets fall on.
    """

    PLUS = enum.auto()
    """Radial index increases with increasing detector-index difference (default)."""
    MINUS = enum.auto()
    """Radial index increases with decreasing detector-index difference."""


class LOREndpointOrder(enum.Enum):
    """Which physical endpoint of each LOR is the start (``xstart``) vs the end
    (``xend``).

    Non-TOF projections are unaffected (an LOR is geometrically symmetric).  For
    TOF, the TOF-bin axis is defined along ``xstart -> xend``, so swapping the
    endpoints reverses the TOF bins (bin ``k`` <-> bin ``num_tofbins - 1 - k``).
    Use this to match a given vendor's start/end -- and hence TOF-bin --
    convention.

    Note
    ----
    :attr:`TOFParameters.tofcenter_offset` is measured along ``xstart -> xend``
    and is **not** adjusted automatically.  If you combine a non-zero
    ``tofcenter_offset`` with ``END_START``, negate the offset yourself.
    """

    START_END = enum.auto()
    """``xstart`` is the descriptor's start endpoint (default; original behaviour)."""
    END_START = enum.auto()
    """``xstart`` and ``xend`` are exchanged for every LOR."""


class MichelogramLayout(enum.Enum):
    """Axial plane layout / segmentation convention for a :class:`Michelogram`."""

    STANDARD = enum.auto()
    """Siemens/CTI-style layout parameterised by an odd ``span`` (default)."""
    GE = enum.auto()
    """GE-style mixed axial layout.

    Segment 0 collects ring differences :math:`\\{-1, 0, +1\\}` (the
    :math:`\\pm 1` *cross* planes are summed into virtual direct planes at the
    intermediate axial positions, exactly as in a Siemens span-3 segment 0),
    while every oblique segment :math:`\\pm k` collects the ring-difference pair
    :math:`\\{\\pm 2k, \\pm(2k+1)\\}` without combination.  Segments are ordered
    ``0, +1, -1, +2, -2, ...`` with axial positions increasing within each
    segment.  ``span`` is ignored for this layout (see :attr:`Michelogram.span`,
    which returns ``None``).  This is the segment (``theta``) / ring-difference
    (``dZ``) plane ordering used by GE-style sinograms (also known as
    "span 2" in STIR).  Combine it with a matching
    :class:`RegularPolygonPETLORDescriptor` for the GE scanner of interest.
    """


class SegmentOrder(enum.Enum):
    """Order in which the signed oblique segments are laid out in a
    :class:`Michelogram`.

    Segment 0 always comes first; the two conventions differ only in whether
    the positive or the negative member of each :math:`\\pm k` pair precedes
    the other.  This is a pure permutation of the sinogram planes -- the number
    of planes, their multiplicities and the segment *numbering*
    (:meth:`Michelogram.ring_diff_to_segment`) are unaffected.
    """

    POSITIVE_FIRST = enum.auto()
    """Segments ordered ``0, +1, -1, +2, -2, ...`` (default)."""
    NEGATIVE_FIRST = enum.auto()
    """Segments ordered ``0, -1, +1, -2, +2, ...``."""


class Michelogram:
    """Axial plane layout for a cylindrical PET scanner under odd span.

    Encapsulates the segment / axial-position combinatorics that map every
    valid ring pair :math:`(s, e)` onto a sinogram plane index under
    span conventions.

    For span :math:`S` (odd) and a maximum ring difference :math:`D`, each
    ring pair with :math:`|e - s| \\le D` is assigned a segment via
    :meth:`ring_diff_to_segment`.  Ring pairs sharing the same
    :math:`(\\text{segment},\\; s + e)` collapse into a single plane.
    Planes are ordered by :math:`(|\\text{seg}|,\\; -\\text{seg},\\; s + e)`
    :math:`[0, +1, -1, +2, -2, \\ldots]` with axial bins increasing in
    :math:`s + e` (equivalently in z for equispaced rings).

    The class knows nothing about ring z-positions, scanner radius, or
    sinogram axis ordering -- it operates on pure integer indices.  Consumers
    (e.g. :class:`RegularPolygonPETLORDescriptor`,
    :class:`SinogramAxialCompressionOperator`) combine it with the geometry-
    and array-API-specific information they need.

    For span ``= 1`` the layout reduces to the unspanned Michelogram (each
    ring pair is its own plane with :attr:`max_multiplicity` ``== 1``); the
    ordering ``rd = 0, +1, -1, +2, -2, ...`` with each ring difference
    sorted by ring sum.

    Parameters
    ----------
    num_rings : int
        Number of detector rings (:math:`R \\ge 1`).
    max_ring_difference : int
        Maximum ring difference :math:`|e - s|` considered (:math:`\\ge 0`).
        Values larger than ``num_rings - 1`` have no extra effect.
    span : int, optional
        Axial compression factor -- must be odd and :math:`\\ge 1`.
        Default ``1`` (no compression).  Ignored (and reported as ``None``)
        for ``layout=MichelogramLayout.GE``.
    layout : MichelogramLayout, optional
        Axial plane layout / segmentation convention, by default
        ``MichelogramLayout.STANDARD``.  See :class:`MichelogramLayout`.
    segment_order : SegmentOrder, optional
        Order of the signed oblique segments, by default
        ``SegmentOrder.POSITIVE_FIRST`` (``0, +1, -1, +2, -2, ...``).  Use
        ``SegmentOrder.NEGATIVE_FIRST`` for ``0, -1, +1, -2, +2, ...``.  This
        only permutes the sinogram planes; segment numbering and plane counts
        are unchanged.  See :class:`SegmentOrder`.

    Examples
    --------
    >>> m = Michelogram(num_rings=3, max_ring_difference=2, span=3)
    >>> int(m.num_planes)
    7
    >>> int(m.max_multiplicity)
    2
    >>> int(m.ring_diff_to_segment(0)), int(m.ring_diff_to_segment(2)), \
        int(m.ring_diff_to_segment(-2))
    (0, 1, -1)
    >>> m.plane_segment.tolist()  # POSITIVE_FIRST (default): +1 before -1
    [0, 0, 0, 0, 0, 1, -1]
    >>> m2 = Michelogram(3, 2, span=3, segment_order=SegmentOrder.NEGATIVE_FIRST)
    >>> m2.plane_segment.tolist()  # NEGATIVE_FIRST: -1 before +1
    [0, 0, 0, 0, 0, -1, 1]
    """

    # ------------------------------------------------------------------
    # Construction / core formula
    # ------------------------------------------------------------------

    def __init__(
        self,
        num_rings: int,
        max_ring_difference: int,
        span: int = 1,
        layout: MichelogramLayout = MichelogramLayout.STANDARD,
        segment_order: SegmentOrder = SegmentOrder.POSITIVE_FIRST,
    ) -> None:
        num_rings = _int_arg(num_rings)
        max_ring_difference = _int_arg(max_ring_difference)
        span = _int_arg(span)
        if not _is_int(num_rings) or num_rings < 1:
            raise ValueError("num_rings must be a positive integer")
        if not _is_int(max_ring_difference) or max_ring_difference < 0:
            raise ValueError("max_ring_difference must be a non-negative integer")
        if not isinstance(layout, MichelogramLayout):
            raise TypeError("layout must be a MichelogramLayout")
        if not isinstance(segment_order, SegmentOrder):
            raise TypeError("segment_order must be a SegmentOrder")

        self._layout = layout
        self._segment_order = segment_order

        if layout is MichelogramLayout.GE:
            # GE layout has a fixed (mixed) segmentation; span is meaningless.
            if span != 1:
                import warnings

                warnings.warn(
                    "span is ignored for layout=MichelogramLayout.GE "
                    "(the GE segmentation is fixed); span will be reported as None.",
                    stacklevel=2,
                )
            self._span: int | None = None
            self._half_span: int | None = None
        else:
            if not _is_int(span) or span < 1 or span % 2 == 0:
                raise ValueError("span must be an odd positive integer")
            self._span = int(span)
            self._half_span = (self._span - 1) // 2

        self._num_rings = int(num_rings)
        self._max_ring_difference = int(max_ring_difference)

        self._build()

    @classmethod
    def ge(
        cls,
        num_rings: int,
        max_ring_difference: int,
        segment_order: SegmentOrder = SegmentOrder.POSITIVE_FIRST,
    ) -> "Michelogram":
        """Convenience constructor for the GE-style layout.

        Equivalent to ``Michelogram(num_rings, max_ring_difference,
        layout=MichelogramLayout.GE, segment_order=segment_order)``.  See
        :class:`MichelogramLayout` for the segmentation definition and
        :class:`SegmentOrder` for the segment ordering.
        """
        return cls(
            num_rings,
            max_ring_difference,
            layout=MichelogramLayout.GE,
            segment_order=segment_order,
        )

    def ring_diff_to_segment(self, rd: int) -> int:
        """Signed segment number for a given ring difference :math:`e - s`.

        For the ``STANDARD`` layout: ``0`` if :math:`|rd| \\le
        \\text{half\\_span}`, otherwise :math:`\\pm k` with :math:`k = \\lceil
        (|rd| - \\text{half\\_span}) / S \\rceil` and the sign of :math:`rd`.

        For the ``GE`` layout: ``0`` if :math:`|rd| \\le 1`, otherwise
        :math:`\\pm k` with :math:`k = \\lfloor |rd| / 2 \\rfloor` (so each
        oblique segment holds the ring-difference pair :math:`\\{2k, 2k+1\\}`)
        and the sign of :math:`rd`.
        """
        abs_rd = abs(rd)
        if self._layout is MichelogramLayout.GE:
            if abs_rd <= 1:
                return 0
            k = abs_rd // 2
            return k if rd > 0 else -k

        S = self._span
        half_span = self._half_span
        if abs_rd <= half_span:
            return 0
        k = (abs_rd - half_span + S - 1) // S
        return k if rd > 0 else -k

    def _build(self) -> None:
        """Compute and cache the full plane layout."""
        R = self._num_rings
        D = self._max_ring_difference

        # Group every valid ring pair (s, e) by (segment, s + e).  Iteration
        # order here does not matter -- we sort the result.
        plane_groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for s in range(R):
            for e in range(R):
                rd = e - s
                if abs(rd) > D:
                    continue
                seg = self.ring_diff_to_segment(rd)
                key = (seg, s + e)
                plane_groups.setdefault(key, []).append((s, e))

        # Segment sequence + within-segment axial-midpoint order.  ``sign``
        # selects which member of each +/-k segment pair comes first:
        #   POSITIVE_FIRST (sign=-1): 0, +1, -1, +2, -2, ...
        #   NEGATIVE_FIRST (sign=+1): 0, -1, +1, -2, +2, ...
        sign = 1 if self._segment_order is SegmentOrder.NEGATIVE_FIRST else -1
        sorted_keys = sorted(
            plane_groups.keys(), key=lambda k: (abs(k[0]), sign * k[0], k[1])
        )

        num_planes = len(sorted_keys)
        plane_segment = np.empty(num_planes, dtype=np.int32)
        plane_axial_midpoint_int = np.empty(num_planes, dtype=np.int32)
        plane_multiplicity = np.empty(num_planes, dtype=np.int32)

        for pi, key in enumerate(sorted_keys):
            plane_segment[pi] = key[0]
            plane_axial_midpoint_int[pi] = key[1]
            plane_multiplicity[pi] = len(plane_groups[key])

        max_mult = int(plane_multiplicity.max()) if num_planes > 0 else 0

        plane_start_rings = np.zeros((num_planes, max_mult), dtype=np.int32)
        plane_end_rings = np.zeros((num_planes, max_mult), dtype=np.int32)
        plane_mask = np.zeros((num_planes, max_mult), dtype=np.float32)

        # Inverse lookup table; -1 indicates an invalid pair (|rd| > D).
        plane_for_ring_pair_table = np.full((R, R), -1, dtype=np.int32)

        for pi, key in enumerate(sorted_keys):
            pairs = plane_groups[key]
            for k, (s, e) in enumerate(pairs):
                plane_start_rings[pi, k] = s
                plane_end_rings[pi, k] = e
                plane_mask[pi, k] = 1.0
                plane_for_ring_pair_table[s, e] = pi

        self._num_planes = num_planes
        self._max_multiplicity = max_mult
        self._plane_segment = plane_segment
        self._plane_axial_midpoint_int = plane_axial_midpoint_int
        self._plane_multiplicity = plane_multiplicity
        self._plane_start_rings = plane_start_rings
        self._plane_end_rings = plane_end_rings
        self._plane_mask = plane_mask
        self._plane_for_ring_pair_table = plane_for_ring_pair_table
        # ``None`` on a normally-constructed Michelogram; set to the parent's
        # plane indices only on the result of :meth:`select_segments`.
        self._parent_plane_indices: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Read-only properties
    # ------------------------------------------------------------------

    @property
    def num_rings(self) -> int:
        """Number of rings."""
        return self._num_rings

    @property
    def max_ring_difference(self) -> int:
        """Maximum ring difference :math:`|e - s|`."""
        return self._max_ring_difference

    @property
    def span(self) -> int | None:
        """Axial compression factor (odd), or ``None`` for the GE layout."""
        return self._span

    @property
    def layout(self) -> MichelogramLayout:
        """Axial plane layout convention (``STANDARD`` or ``GE``)."""
        return self._layout

    @property
    def segment_order(self) -> SegmentOrder:
        """Order of the signed oblique segments (``POSITIVE_FIRST`` or
        ``NEGATIVE_FIRST``)."""
        return self._segment_order

    @property
    def num_planes(self) -> int:
        """Total number of sinogram planes."""
        return self._num_planes

    @property
    def max_multiplicity(self) -> int:
        """Largest plane multiplicity (most ring pairs in any one plane)."""
        return self._max_multiplicity

    @property
    def plane_segment(self) -> np.ndarray:
        """Signed segment number for each plane, shape ``(num_planes,)``,
        dtype ``int32``."""
        return self._plane_segment

    @property
    def plane_axial_midpoint_int(self) -> np.ndarray:
        """Integer axial midpoint :math:`s + e` (= twice the actual midpoint)
        for each plane, shape ``(num_planes,)``, dtype ``int32``."""
        return self._plane_axial_midpoint_int

    @property
    def plane_multiplicity(self) -> np.ndarray:
        """Number of ring pairs contributing to each plane,
        shape ``(num_planes,)``, dtype ``int32``."""
        return self._plane_multiplicity

    @property
    def plane_start_rings(self) -> np.ndarray:
        """Contributing start ring indices per plane, right-padded with ``0``.

        Shape ``(num_planes, max_multiplicity)``, dtype ``int32``.  Use
        :attr:`plane_mask` to identify the valid entries.
        """
        return self._plane_start_rings

    @property
    def plane_end_rings(self) -> np.ndarray:
        """Contributing end ring indices per plane, right-padded with ``0``.

        Shape ``(num_planes, max_multiplicity)``, dtype ``int32``.  Use
        :attr:`plane_mask` to identify the valid entries.
        """
        return self._plane_end_rings

    @property
    def plane_mask(self) -> np.ndarray:
        """Validity mask for :attr:`plane_start_rings` / :attr:`plane_end_rings`.

        Shape ``(num_planes, max_multiplicity)``, dtype ``float32``.  Entries
        are ``1.0`` for valid contributing ring pairs and ``0.0`` for
        right-padding.
        """
        return self._plane_mask

    @property
    def plane_for_ring_pair_table(self) -> np.ndarray:
        """``(num_rings, num_rings)`` lookup table whose entry ``[s, e]``
        is the plane index for ring pair ``(s, e)``, or ``-1`` if
        :math:`|e - s| > \\text{max\\_ring\\_difference}` or if the ring pair
        is in a segment that was not selected (:meth:`select_segments`)."""
        return self._plane_for_ring_pair_table

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def plane_for_ring_pair(self, s: int, e: int) -> int:
        """Plane index for the ring pair ``(s, e)``.

        Raises
        ------
        IndexError
            If either ``s`` or ``e`` is outside ``[0, num_rings)``.
        ValueError
            If :math:`|e - s| > \\text{max\\_ring\\_difference}`, or if the
            ring pair is in a segment that was not selected
            (:meth:`select_segments`).
        """
        if not (0 <= s < self._num_rings) or not (0 <= e < self._num_rings):
            raise IndexError(
                f"ring indices out of range: ({s}, {e}); "
                f"num_rings={self._num_rings}"
            )
        pi = int(self._plane_for_ring_pair_table[s, e])
        if pi < 0:
            if abs(e - s) <= self._max_ring_difference:
                raise ValueError(
                    f"ring pair ({s}, {e}) is in a segment that is not part of "
                    "this segment-restricted Michelogram (select_segments)"
                )
            raise ValueError(
                f"ring pair ({s}, {e}) has |rd|={abs(e - s)} > "
                f"max_ring_difference={self._max_ring_difference}"
            )
        return pi

    @property
    def parent_plane_indices(self) -> np.ndarray | None:
        """Plane indices of this michelogram's planes in the parent it was
        derived from, shape ``(num_planes,)``, dtype ``int64`` -- or ``None``
        for a normally-constructed :class:`Michelogram`.

        Set only by :meth:`select_segments`: entry ``k`` is the plane index that
        restricted plane ``k`` had in the full michelogram, so a full sinogram
        can be reduced to the restricted one with
        ``full_sino[..., parent_plane_indices, ...]`` along the plane axis.
        """
        return self._parent_plane_indices

    def select_segments(self, segments: Sequence[int]) -> "Michelogram":
        """Return a new :class:`Michelogram` keeping only the given segments.

        ``max_ring_difference`` / ``span`` / ``layout`` still define the
        segmentation; ``segments`` selects which of the resulting signed
        segments to keep.  The selection is treated as a *set* -- plane
        ordering remains governed by :attr:`segment_order`, so the restricted
        michelogram is the order-preserving subsequence of this one, with plane
        indices renumbered ``0 .. K-1``.  Segment *labels* are unchanged (e.g.
        ``select_segments([1])`` yields planes whose ``plane_segment`` is still
        ``1``, not ``0``).

        The result exposes :attr:`parent_plane_indices` (the plane index each
        kept plane had here), enabling gather/scatter between the full and
        restricted sinograms (see :class:`SinogramSegmentSelectionOperator`).

        Parameters
        ----------
        segments : Sequence[int]
            Signed segment numbers to keep.  Order and duplicates are ignored.

        Raises
        ------
        TypeError
            If ``segments`` is not a sequence of ints (e.g. a bare ``int``).
        ValueError
            If ``segments`` is empty or contains a segment that does not exist
            for this michelogram.
        """
        if isinstance(segments, (int, np.integer, str)):
            raise TypeError("segments must be a sequence of ints, not a scalar")
        try:
            seg_list = [int(s) for s in segments]
        except TypeError as exc:  # not iterable
            raise TypeError("segments must be a sequence of ints") from exc

        if len(seg_list) == 0:
            raise ValueError("segments must be a non-empty sequence of ints")

        seg_set = set(seg_list)
        available = {int(s) for s in np.unique(self._plane_segment)}
        missing = sorted(seg_set - available)
        if missing:
            raise ValueError(
                f"requested segment(s) {missing} are not present in this "
                f"michelogram; available segments are {sorted(available)}"
            )

        keep_segments = np.asarray(sorted(seg_set), dtype=self._plane_segment.dtype)
        parent_idx = np.nonzero(np.isin(self._plane_segment, keep_segments))[0].astype(
            np.int64
        )

        new = object.__new__(type(self))
        # scalar configuration is inherited unchanged
        new._layout = self._layout
        new._segment_order = self._segment_order
        new._span = self._span
        new._half_span = self._half_span
        new._num_rings = self._num_rings
        new._max_ring_difference = self._max_ring_difference

        # plane arrays are the order-preserving subsequence of this michelogram
        new._plane_segment = self._plane_segment[parent_idx].copy()
        new._plane_axial_midpoint_int = self._plane_axial_midpoint_int[parent_idx].copy()
        new._plane_multiplicity = self._plane_multiplicity[parent_idx].copy()
        new._num_planes = int(parent_idx.shape[0])
        # every kept segment has >= 1 plane and the selection is non-empty, so
        # num_planes >= 1 and .max() is always well defined.
        new._max_multiplicity = int(new._plane_multiplicity.max())

        # trim the padded ring columns to the restricted max multiplicity (the
        # first ``max_multiplicity`` columns always hold every valid entry)
        mm = new._max_multiplicity
        new._plane_start_rings = self._plane_start_rings[parent_idx, :mm].copy()
        new._plane_end_rings = self._plane_end_rings[parent_idx, :mm].copy()
        new._plane_mask = self._plane_mask[parent_idx, :mm].copy()

        # rebuild the (num_rings, num_rings) lookup table with the new indices
        table = np.full((self._num_rings, self._num_rings), -1, dtype=np.int32)
        for new_pi in range(new._num_planes):
            for k in range(int(new._plane_multiplicity[new_pi])):
                s = int(new._plane_start_rings[new_pi, k])
                e = int(new._plane_end_rings[new_pi, k])
                table[s, e] = new_pi
        new._plane_for_ring_pair_table = table

        new._parent_plane_indices = parent_idx
        return new

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    def average_z_per_plane(self, ring_positions) -> tuple[np.ndarray, np.ndarray]:
        """Mean ring z-coordinate per plane, separately for start and end rings.

        Equivalent to averaging ``ring_positions`` over the contributing ring
        pairs of each plane.  For span ``=1`` planes this is trivially the
        single contributing ring's z; for span ``> 1`` planes it produces the
        averaged-LOR z-position used by the spanned setup of
        :class:`RegularPolygonPETLORDescriptor` and by
        :meth:`show_segment_lors`.

        Parameters
        ----------
        ring_positions : array-like, shape ``(num_rings,)``
            z-coordinate of each ring (any backend; converted via ``np.asarray``).

        Returns
        -------
        start_z : np.ndarray, shape ``(num_planes,)``, dtype ``float32``
        end_z : np.ndarray, shape ``(num_planes,)``, dtype ``float32``
        """
        ring_pos = np.asarray(ring_positions, dtype=np.float64)
        if ring_pos.ndim != 1 or ring_pos.shape[0] != self._num_rings:
            raise ValueError(
                "ring_positions must be a 1-D array of length "
                f"num_rings={self._num_rings}"
            )
        mult = self._plane_multiplicity.astype(np.float64)
        start_z = (ring_pos[self._plane_start_rings] * self._plane_mask).sum(
            axis=1
        ) / mult
        end_z = (ring_pos[self._plane_end_rings] * self._plane_mask).sum(axis=1) / mult
        return start_z.astype(np.float32), end_z.astype(np.float32)

    # ------------------------------------------------------------------
    # Axial compression
    # ------------------------------------------------------------------

    def compression_index_maps_to(
        self, target: "Michelogram"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build gather/scatter index maps to a pre-built target Michelogram.

        Returns the integer index structures needed to map planes of this
        Michelogram onto planes of ``target``.

        Both Michelograms must describe the same scanner geometry
        (``target.num_rings == self.num_rings``), and ``target.span`` must
        be an integer multiple of ``self.span``.  Because both spans are
        odd by construction, the ratio ``target.span / self.span`` is then
        automatically odd, which guarantees that every ring pair of any
        input plane shares the same target plane -- so the operation is a
        single-valued gather.

        The target's ``max_ring_difference`` must be at least
        ``self.max_ring_difference`` so every input ring pair has a target
        plane.  If it is strictly greater, the resulting maps still work but
        some output planes will have zero multiplicity (output bins that no
        input ring pair contributes to).

        Parameters
        ----------
        target : Michelogram
            Pre-built target Michelogram.  Validation rules above.

        Returns
        -------
        target_for_p1 : np.ndarray, shape ``(self.num_planes,)``, dtype ``int64``
            For each plane of this Michelogram, the corresponding plane index
            in ``target``.
        idx2d : np.ndarray, shape ``(target.num_planes, target_max_mult)``, ``int64``
            For each target plane, the indices in this Michelogram that
            contribute, right-padded with ``0``.  Use ``mask`` to filter.
        mask : np.ndarray, same shape as ``idx2d``, dtype ``float32``
            ``1.0`` for valid entries, ``0.0`` for right-padding.
        target_multiplicity : np.ndarray, shape ``(target.num_planes,)``, ``int32``
            Number of self-planes folded into each target plane.

        Raises
        ------
        TypeError
            If ``target`` is not a :class:`Michelogram` instance.
        ValueError
            If ``target.num_rings`` differs from ``self.num_rings``;
            if ``target.span < self.span``;
            if ``self.span`` does not divide ``target.span``;
            if ``target.max_ring_difference < self.max_ring_difference``;
            or if ``target`` is segment-restricted (:meth:`select_segments`)
            and does not contain all ring pairs of this Michelogram.
        """
        if not isinstance(target, Michelogram):
            raise TypeError("target must be a Michelogram instance")
        if self._span is None:
            raise ValueError(
                "axial compression mapping is not supported from a GE-layout source"
            )
        if target.num_rings != self._num_rings:
            raise ValueError(
                f"target.num_rings ({target.num_rings}) must match "
                f"self.num_rings ({self._num_rings})"
            )
        if target.span is None:
            # GE target: every input plane's ring pairs must land in one target
            # (GE) plane.  This holds when the input is span-1 (one ring pair per
            # plane); higher-span sources could split across GE planes.
            if self._span != 1:
                raise ValueError(
                    "compression to the GE layout requires a span-1 source"
                )
        else:
            if target.span < self._span:
                raise ValueError(
                    f"target.span ({target.span}) must be >= self.span ({self._span})"
                )
            if target.span % self._span != 0:
                raise ValueError(
                    f"target.span ({target.span}) must be an integer multiple "
                    f"of self.span ({self._span})"
                )
        if target.max_ring_difference < self._max_ring_difference:
            raise ValueError(
                f"target.max_ring_difference ({target.max_ring_difference}) "
                f"must be >= self.max_ring_difference "
                f"({self._max_ring_difference}) so every input ring pair "
                "has a target plane"
            )

        num_planes_in = self._num_planes
        target_for_p1 = np.empty(num_planes_in, dtype=np.int64)

        # Any ring pair in an input plane maps to the same target plane
        # under the divisibility condition checked above, so we take the
        # first one as a representative.
        for pi in range(num_planes_in):
            s = int(self._plane_start_rings[pi, 0])
            e = int(self._plane_end_rings[pi, 0])
            target_for_p1[pi] = target.plane_for_ring_pair(s, e)

        # Invert: per target plane, list contributing input plane indices.
        num_planes_out = target.num_planes
        groups: list[list[int]] = [[] for _ in range(num_planes_out)]
        for pi in range(num_planes_in):
            groups[int(target_for_p1[pi])].append(pi)

        target_multiplicity = np.fromiter(
            (len(g) for g in groups), dtype=np.int32, count=num_planes_out
        )
        target_max_mult = int(target_multiplicity.max()) if num_planes_out > 0 else 0

        idx2d = np.zeros((num_planes_out, target_max_mult), dtype=np.int64)
        mask = np.zeros((num_planes_out, target_max_mult), dtype=np.float32)
        for n, g in enumerate(groups):
            if g:
                idx2d[n, : len(g)] = g
                mask[n, : len(g)] = 1.0

        return target_for_p1, idx2d, mask, target_multiplicity

    def compression_index_maps(
        self, target_span: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build gather/scatter index maps to a higher-span Michelogram.

        Convenience wrapper around :meth:`compression_index_maps_to` that
        builds the target Michelogram internally as
        ``Michelogram(self.num_rings, self.max_ring_difference,
        span=target_span, segment_order=self.segment_order)`` (the segment
        ordering is inherited from ``self``).

        Parameters
        ----------
        target_span : int
            Odd integer ``>= self.span``; additionally
            ``(target_span // self.span)`` must be odd.

        Returns
        -------
        See :meth:`compression_index_maps_to`.

        Raises
        ------
        ValueError
            If ``target_span`` is not a positive odd integer.  Further
            validation errors are raised by
            :meth:`compression_index_maps_to`.
        """
        target_span = _int_arg(target_span)
        if not _is_int(target_span) or target_span < 1 or target_span % 2 == 0:
            raise ValueError("target_span must be an odd positive integer")
        target = Michelogram(
            self._num_rings,
            self._max_ring_difference,
            span=target_span,
            segment_order=self._segment_order,
        )
        return self.compression_index_maps_to(target)

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def show(
        self,
        ax: Axes,
        show_merge_lines: bool = True,
        plane_index_fontsize: float = 6,
        **kwargs,
    ) -> None:
        """Draw the Michelogram scatter plot onto ``ax``.

        Each point represents a valid ring pair ``(s, e)``, colored by
        ``abs(segment)``.  For ``span > 1``, ring pairs that share the same
        ``(segment, s + e)`` and therefore collapse into the same sinogram
        plane are connected by a thin grey line when ``show_merge_lines``
        is ``True``.

        Parameters
        ----------
        ax : plt.Axes
            2-D matplotlib axes (not 3-D).
        show_merge_lines : bool, optional
            Draw lines connecting ring pairs that merge into the same plane.
            Defaults to ``True``.  Only has a visible effect for ``span > 1``.
        plane_index_fontsize : float, optional
            Font size of the per-plane index annotations placed at each
            ring-pair (or merged-group) centroid.  Defaults to ``6``.  Useful
            knob when the Michelogram is large (lower to avoid overlap) or
            small (raise for readability).
        **kwargs
            Forwarded to ``ax.scatter`` (e.g. ``s=4``, ``cmap="RdBu_r"``).
        """
        self._draw_axes(
            ax,
            show_merge_lines=show_merge_lines,
            plane_index_fontsize=plane_index_fontsize,
            **kwargs,
        )

    def show_segment_lors(
        self,
        ring_positions,
        axs=None,
        uncompressed_lor_kwargs: dict | None = None,
        compressed_lor_kwargs: dict | None = None,
        inset_plane_index_fontsize: float = 4,
    ):
        """Side-view LOR diagram per segment with a Michelogram inset.

        Mirrors the descriptor's
        :meth:`RegularPolygonPETLORDescriptor.show_segment_lors`, but takes
        ``ring_positions`` explicitly so the Michelogram can be visualised
        standalone (e.g. with ``np.arange(num_rings)`` for a purely
        schematic plot, or with the user's actual ring z-positions).

        Subplots are arranged in a 2-row grid (when negative segments exist):

        * **columns** indexed by ``abs(segment)``: 0, 1, 2, ...
        * **row 0** non-negative segments (0, +1, +2, ...)
        * **row 1, col 0** Michelogram inset
        * **row 1, col >= 1** negative segments (-1, -2, ...)

        Each LOR subplot shows the uncompressed (per-ring-pair) LORs as
        solid black lines and the compressed (axially-averaged) LORs as
        dashed coloured lines.

        Parameters
        ----------
        ring_positions : array-like, shape ``(num_rings,)``
            z-coordinate of each ring.
        axs : 2-D array-like of Axes, optional
            Pre-existing axes of shape ``(n_rows, n_cols)``.  If ``None``,
            a new figure is created.
        uncompressed_lor_kwargs : dict, optional
            Style overrides for the uncompressed LOR lines.
        compressed_lor_kwargs : dict, optional
            Style overrides for the compressed LOR lines.
        inset_plane_index_fontsize : float, optional
            Font size of the plane indices in the Michelogram inset.

        Returns
        -------
        matplotlib.figure.Figure
        """
        R = self._num_rings
        D = self._max_ring_difference

        ring_pos = np.asarray(ring_positions, dtype=np.float64)
        if ring_pos.ndim != 1 or ring_pos.shape[0] != R:
            raise ValueError(
                f"ring_positions must be a 1-D array of length num_rings={R}"
            )

        start_z, end_z = self.average_z_per_plane(ring_pos)
        start_z_np = np.asarray(start_z, dtype=np.float64)
        end_z_np = np.asarray(end_z, dtype=np.float64)
        seg_arr_np = np.asarray(self._plane_segment, dtype=np.int32)

        all_segs = sorted(set(int(v) for v in seg_arr_np))
        abs_segs = sorted(set(abs(s) for s in all_segs))
        n_cols = len(abs_segs)
        neg_segs = [s for s in all_segs if s < 0]
        n_rows = 2 if neg_segs else 1

        unc_kw: dict = {"color": "black", "lw": 1.0, "alpha": 0.5}
        if uncompressed_lor_kwargs:
            unc_kw.update(uncompressed_lor_kwargs)
        com_kw: dict = {"lw": 1.5, "alpha": 0.9, "linestyle": "--"}
        if compressed_lor_kwargs:
            com_kw.update(compressed_lor_kwargs)

        created_fig = axs is None
        if created_fig:
            fig, raw = plt.subplots(
                n_rows,
                n_cols,
                figsize=(3 * n_cols, 4 * n_rows),
                squeeze=False,
            )
            _axs = raw
        else:
            _axs = np.asarray(axs)
            fig = _axs.flat[0].get_figure()

        # coordinate normalisation
        z_min, z_max = ring_pos.min(), ring_pos.max()
        z_span = max(z_max - z_min, 1.0)
        margin = 0.12 * z_span
        x_L, x_R = -z_span / 2.0, z_span / 2.0
        ring_r = 0.35 * z_span / max(R, 1)

        # uncompressed ring-pair lookup keyed by signed segment
        uncompressed: dict[int, list[tuple[int, int]]] = {s: [] for s in all_segs}
        for s_ring in range(R):
            for e_ring in range(R):
                rd = e_ring - s_ring
                if abs(rd) > D:
                    continue
                seg = self.ring_diff_to_segment(rd)
                if seg in uncompressed:
                    uncompressed[seg].append((s_ring, e_ring))

        n_colors = len(abs_segs)
        base_cmap = plt.get_cmap("tab10" if n_colors <= 10 else "tab20")

        for col_idx, abs_seg in enumerate(abs_segs):
            color = base_cmap(col_idx)

            for row_idx in range(n_rows):
                ax = _axs[row_idx, col_idx]

                # [1, 0]: Michelogram inset instead of the non-existent
                # segment -0.
                if row_idx == 1 and abs_seg == 0:
                    self._draw_axes(ax, plane_index_fontsize=inset_plane_index_fontsize)
                    continue

                seg_val = abs_seg if row_idx == 0 else -abs_seg

                if seg_val not in all_segs:
                    ax.axis("off")
                    continue

                # (a) uncompressed ring-pair LORs
                for s_r, e_r in uncompressed[seg_val]:
                    ax.plot(
                        [x_L, x_R],
                        [ring_pos[s_r], ring_pos[e_r]],
                        **unc_kw,
                    )

                # (b) compressed (averaged) LORs
                mask = seg_arr_np == seg_val
                kw = dict(com_kw)
                if "color" not in kw:
                    kw["color"] = color
                for sz, ez in zip(start_z_np[mask], end_z_np[mask]):
                    ax.plot([x_L, x_R], [float(sz), float(ez)], **kw)

                # detector rings: one Circle per ring at each detector side
                for xpos in [x_L, x_R]:
                    for z in ring_pos:
                        ax.add_patch(
                            Circle(
                                (xpos, float(z)),
                                ring_r,
                                edgecolor="black",
                                facecolor="lightgray",
                                lw=0.6,
                                zorder=5,
                            )
                        )

                if seg_val > 0:
                    seg_label = f"+{abs_seg}"
                elif seg_val < 0:
                    seg_label = f"-{abs_seg}"
                else:
                    seg_label = "0"
                n_compressed = int((seg_arr_np == seg_val).sum())
                n_uncompressed = len(uncompressed[seg_val])
                ax.set_title(
                    f"seg {seg_label}  {n_compressed} / {n_uncompressed}",
                    fontsize="small",
                )
                ax.set_xlim(x_L - 2 * ring_r, x_R + 2 * ring_r)
                ax.set_ylim(z_min - margin * 2.0, z_max + margin * 2.0)
                ax.set_aspect("equal")
                ax.axis("off")

                if row_idx == 0 and col_idx == 0:
                    ax.legend(
                        handles=[
                            Line2D(
                                [0],
                                [0],
                                color="black",
                                lw=1.0,
                                alpha=0.5,
                                label="uncompressed",
                            ),
                            Line2D(
                                [0],
                                [0],
                                color="black",
                                lw=1.5,
                                linestyle="--",
                                label="compressed",
                            ),
                        ],
                        loc="upper right",
                        fontsize="x-small",
                    )

        if created_fig:
            fig.tight_layout()
        return fig

    def _draw_axes(
        self,
        ax: Axes,
        show_merge_lines: bool = True,
        plane_index_fontsize: float = 6,
        **kwargs,
    ) -> None:
        """Internal helper: draw the Michelogram onto an existing axes.

        Shared between :meth:`show` (main use) and :meth:`show_segment_lors`
        (inset).
        """
        R = self._num_rings
        D = self._max_ring_difference

        # Unroll the padded layout into flat arrays of valid ring pairs.
        total = int(self._plane_mask.sum())
        start_arr = np.empty(total, dtype=np.float32)
        end_arr = np.empty(total, dtype=np.float32)
        seg_arr = np.empty(total, dtype=np.int32)
        idx = 0
        for pi in range(self._num_planes):
            seg = int(self._plane_segment[pi])
            m = int(self._plane_multiplicity[pi])
            for k in range(m):
                start_arr[idx] = int(self._plane_start_rings[pi, k])
                end_arr[idx] = int(self._plane_end_rings[pi, k])
                seg_arr[idx] = seg
                idx += 1

        abs_seg_arr = np.abs(seg_arr)
        n_colors = int(abs_seg_arr.max()) + 1

        base_cmap = plt.get_cmap("tab10" if n_colors <= 10 else "tab20")
        cmap = ListedColormap([base_cmap(i) for i in range(n_colors)])
        norm = BoundaryNorm(np.arange(-0.5, n_colors, 1.0), cmap.N)

        kwargs.setdefault("s", 20)
        ax.scatter(
            start_arr,
            end_arr,
            c=abs_seg_arr.astype(np.float32),
            cmap=cmap,
            norm=norm,
            **kwargs,
        )

        if show_merge_lines and self._max_multiplicity > 1:
            for pi in range(self._num_planes):
                m = int(self._plane_multiplicity[pi])
                if m > 1:
                    xs = self._plane_start_rings[pi, :m].astype(np.float32)
                    ys = self._plane_end_rings[pi, :m].astype(np.float32)
                    order = np.argsort(xs)
                    ax.plot(
                        xs[order],
                        ys[order],
                        color="gray",
                        lw=0.5,
                        alpha=0.5,
                    )

        # Annotate each plane at the group centroid with its plane index.
        for pi in range(self._num_planes):
            m = int(self._plane_multiplicity[pi])
            xs = [int(self._plane_start_rings[pi, k]) for k in range(m)]
            ys = [int(self._plane_end_rings[pi, k]) for k in range(m)]
            cx = float(np.mean(xs))
            cy = float(np.mean(ys))
            ax.text(
                cx,
                cy,
                str(pi),
                ha="center",
                va="center",
                fontsize=plane_index_fontsize,
                color="black",
                fontweight="bold",
                zorder=10,
            )

        ax.set_xlabel("start ring")
        ax.set_ylabel("end ring")
        _layout_label = (
            "layout=GE"
            if self._layout is MichelogramLayout.GE
            else f"span={self._span}"
        )
        ax.set_title(f"Michelogram\n({_layout_label}, max Dring={D})", fontsize="small")
        ax.set_aspect("equal")
        ax.set_xlim(-0.5, R - 0.5)
        ax.set_ylim(-0.5, R - 0.5)

    def __repr__(self) -> str:
        if self._layout is MichelogramLayout.GE:
            extra = "layout=GE"
        else:
            extra = f"span={self._span}"
        if self._segment_order is not SegmentOrder.POSITIVE_FIRST:
            extra += f", segment_order={self._segment_order.name}"
        if self._parent_plane_indices is not None:
            segs = np.unique(np.asarray(self.plane_segment)).tolist()
            extra += f", segments={segs}"
        return (
            f"{self.__class__.__name__}("
            f"num_rings={self._num_rings}, "
            f"max_ring_difference={self._max_ring_difference}, "
            f"{extra})"
        )


class PETLORDescriptor(abc.ABC):
    """abstract base class to describe which modules / indices in modules of a
    modularized PET scanner are in coincidence; defining geometrical LORs"""

    def __init__(self, scanner: ModularizedPETScannerGeometry) -> None:
        """
        Parameters
        ----------
        scanner : ModularizedPETScannerGeometry
            a modularized PET scanner
        """
        self._scanner = scanner

    @abc.abstractmethod
    def get_lor_coordinates(self) -> tuple[Array, Array]:
        """Return the start and end world coordinates of all (or a subset of) LORs.

        Subclasses may accept optional keyword arguments to restrict which LORs
        are returned (e.g. ``views=`` for sinogram descriptors,
        ``block_pair_nums=`` for block descriptors).  Calling with no arguments
        always returns all LORs.

        Returns
        -------
        xstart : Array
            Float array of shape ``(..., 3)`` with the world coordinates of the
            LOR start points.  The leading dimensions depend on the concrete
            subclass: ``(N, 3)`` for block-based descriptors,
            ``(*spatial_sinogram_shape, 3)`` for sinogram-based descriptors.
        xend : Array
            Float array with the same shape as ``xstart`` containing the LOR
            end points.
        """
        raise NotImplementedError

    @property
    def scanner(self) -> ModularizedPETScannerGeometry:
        """the scanner for which coincidences are described"""
        return self._scanner

    @property
    def xp(self) -> ModuleType:
        """array module to use for storing the LOR endpoints"""
        return self.scanner.xp

    @property
    def dev(self):
        """device of the LOR endpoints (``array_api_compat.device``)"""
        return self.scanner.dev


class EqualBlockPETLORDescriptor(PETLORDescriptor):
    """LOR descriptor for scanners whose modules all have the same number of endpoints.

    LORs are defined by pairs of modules (blocks) that are in coincidence.
    The ``all_block_pairs`` array encodes these pairs as an integer array of
    shape ``(num_block_pairs, 2)``, where each row ``[i, j]`` means module
    ``i`` and module ``j`` form a valid coincidence pair.  Every endpoint in
    block ``i`` is paired with every endpoint in block ``j``, giving
    ``num_lor_endpoints_per_block ** 2`` LORs per block pair.

    Prefer :class:`RegularPolygonPETLORDescriptor` for cylindrically-symmetric
    scanners, which exploits the regular-polygon geometry to define sinogram
    axes (plane, view, radial) directly.  Use this class for scanners with
    arbitrary or non-cylindrical block arrangements where no such sinogram
    parameterisation exists.
    """

    def __init__(
        self, scanner: ModularizedPETScannerGeometry, all_block_pairs: Array
    ) -> None:
        """
        Parameters
        ----------
        scanner : ModularizedPETScannerGeometry
            A modularized PET scanner consisting of block modules
            with the same number of LOR endpoints.
        all_block_pairs : Array
            An array containing pairs of integer numbers encoding
            which block pairs are in coincidence and form valid LORs.
        """
        # check if all modules (blocks) have the same number of LOR enpoints
        lor_endpoints_per_block = [x.num_lor_endpoints for x in scanner.modules]
        if not all(x == lor_endpoints_per_block[0] for x in lor_endpoints_per_block):
            raise ValueError(
                "All modules (blocks) must have the same number of LOR endpoints"
            )

        super().__init__(scanner)
        self._scanner = scanner
        self._all_block_pairs = self.xp.asarray(all_block_pairs, device=self.dev)
        self._num_lorendpoints_per_block = self.scanner.modules[0].num_lor_endpoints
        self._num_lors_per_block_pair = self._num_lorendpoints_per_block**2

    @property
    def all_block_pairs(self) -> Array:
        """all block pairs in coincidence"""
        return self._all_block_pairs

    @property
    def num_block_pairs(self) -> int:
        """number of block pairs in coincidence"""
        return self._all_block_pairs.shape[0]

    @property
    def num_lorendpoints_per_block(self) -> int:
        """number of LOR endpoints per block"""
        return self._num_lorendpoints_per_block

    @property
    def num_lors_per_block_pair(self) -> int:
        """number of LORs per block pair"""
        return self._num_lors_per_block_pair

    @property
    def xp(self) -> ModuleType:
        """array module to use for storing the LOR endpoints"""
        return self.scanner.xp

    @property
    def dev(self):
        """device of the LOR endpoints (``array_api_compat.device``)"""
        return self.scanner.dev

    def get_lor_coordinates(
        self, block_pair_nums: None | Array = None
    ) -> tuple[Array, Array]:
        """
        Get the coordinates of LORs for the given block pair numbers.

        Parameters
        ----------
        block_pair_nums : None or Array, optional
            The block pair numbers for which to retrieve the LOR coordinates.
            If None, all block pair numbers will be used.

        Returns
        -------
        tuple[Array, Array]
        A tuple containing two arrays:
            - the start coordinates of the LORs, with shape (N, 3), where N is the total number of LORs.
            - the end coordinates of the LORs, with shape (N, 3)
        """
        if block_pair_nums is None:
            block_pair_nums = self.xp.arange(
                self._all_block_pairs.shape[0], device=self.dev
            )

        assert block_pair_nums is not None

        num_selected = block_pair_nums.shape[0]

        # get start and end block indices for all selected block pairs
        bp = self.xp.take(
            self._all_block_pairs, block_pair_nums, axis=0
        )  # (num_selected, 2)
        start_blocks = bp[:, 0]  # (num_selected,)
        end_blocks = bp[:, 1]  # (num_selected,)

        # build the within-block endpoint index pairs via meshgrid (computed once)
        tmp = self.xp.arange(self._num_lorendpoints_per_block, device=self.dev)
        a, b = self.xp.meshgrid(tmp, tmp, indexing="ij")
        a = self.xp.reshape(a, (-1,))  # (num_lors_per_block_pair,)
        b = self.xp.reshape(b, (-1,))  # (num_lors_per_block_pair,)

        # flat index over all (block_pair, lor) combinations
        lor_idx = self.xp.arange(
            num_selected * self._num_lors_per_block_pair, device=self.dev
        )
        within_pair_idx = lor_idx % self._num_lors_per_block_pair
        pair_idx = lor_idx // self._num_lors_per_block_pair

        # tile endpoint indices and repeat block indices across all LORs
        a_all = self.xp.take(a, within_pair_idx, axis=0)
        b_all = self.xp.take(b, within_pair_idx, axis=0)
        start_blocks_all = self.xp.take(start_blocks, pair_idx, axis=0)
        end_blocks_all = self.xp.take(end_blocks, pair_idx, axis=0)

        xstart = self.scanner.get_lor_endpoints(start_blocks_all, a_all)
        xend = self.scanner.get_lor_endpoints(end_blocks_all, b_all)

        return xstart, xend

    def show_block_pair_lors(
        self, ax: Axes, block_pair_nums: Array, lw: float = 0.2, **kwargs
    ) -> None:
        """show all LORs connecting all endpoints between blocks forming a block pairs

        Parameters
        ----------
        ax : plt.Axes
            a 3D matplotlib axes
        block_pair_nums : Array
            Integer array of block pair indices to show.
        lw : float, optional
            the line width, by default 0.2
        """

        xs, xe = self.get_lor_coordinates(block_pair_nums=block_pair_nums)

        p1s = to_numpy_array(xs)
        p2s = to_numpy_array(xe)

        ls = np.hstack([p1s, p2s]).copy()
        ls = ls.reshape((-1, 2, 3))
        lc = Line3DCollection(ls, linewidths=lw, **kwargs)
        ax.add_collection(lc)


class _SinogramLayoutMixin:
    """Sinogram axis logic shared by the sinogram LOR descriptors.

    Requires ``sinogram_order``, ``num_planes``, ``num_views``, ``num_rad``,
    ``xp`` and ``dev``.
    """

    sinogram_order: SinogramSpatialAxisOrder
    num_planes: int
    num_views: int
    num_rad: int
    xp: ModuleType
    dev: str

    @property
    def plane_axis_num(self) -> int:
        """the axis number of the plane axis"""
        return self.sinogram_order.name.find("P")

    @property
    def radial_axis_num(self) -> int:
        """the axis number of the radial axis"""
        return self.sinogram_order.name.find("R")

    @property
    def view_axis_num(self) -> int:
        """the axis number of the view axis"""
        return self.sinogram_order.name.find("V")

    @property
    def spatial_sinogram_shape(self) -> tuple[int, ...]:
        """the shape of the sinogram in spatial order"""
        shape = [0, 0, 0]
        shape[self.plane_axis_num] = self.num_planes
        shape[self.view_axis_num] = self.num_views
        shape[self.radial_axis_num] = self.num_rad
        return tuple(shape)

    def __str__(self) -> str:
        """string representation"""

        return (
            self.__class__.__name__
            + " with spatial sinogram shape ("
            + ", ".join(
                [
                    f"{self.spatial_sinogram_shape[i]}{self.sinogram_order.name[i]}"
                    for i in range(3)
                ]
            )
            + ")"
        )

    def get_distributed_views_and_slices(
        self, num_subsets: int, num_dim: int
    ) -> tuple[list[Array], list[tuple[slice, ...]]]:
        """distribute sinogram views numbers into subsets

        Parameters
        ----------
        num_subsets : int
            number of subsets, ``1 <= num_subsets <= num_views``; subset
            ``k`` holds every ``num_subsets``-th view starting at a view
            ``i`` (the subsets are ordered such that consecutive subsets are
            far apart).  All subsets have the same number of views if
            ``num_views`` is divisible by ``num_subsets``.
        num_dim : int
            number of dimensions of the sinogram
            to setup the subset slices
            (e.g. 3 for non-TOF, 4 for TOF)

        Returns
        -------
        tuple[list[Array], list[tuple[slice, ...]]]
            subset views numbers and subset slices
        """
        if (
            isinstance(num_subsets, bool)
            or int(num_subsets) != num_subsets
            or not 1 <= num_subsets <= self.num_views
        ):
            raise ValueError(
                f"num_subsets must be an integer in [1, num_views = {self.num_views}], "
                f"got {num_subsets!r}"
            )
        num_subsets = int(num_subsets)
        step = max(num_subsets // 2, 1)
        subset_nums = []

        for i in range(step):
            subset_nums += [x for x in range(i, num_subsets, step)]

        subset_slices = []
        subset_views = []
        all_views = self.xp.arange(self.num_views, device=self.dev)

        for i in subset_nums:
            sl = num_dim * [slice(None)]
            sl[self.view_axis_num] = slice(i, None, num_subsets)
            sl = tuple(sl)
            subset_slices.append(sl)
            subset_views.append(all_views[sl[self.view_axis_num]])

        return subset_views, subset_slices


class RegularPolygonPETLORDescriptor(_SinogramLayoutMixin, PETLORDescriptor):
    """LOR descriptor for a regular polygon PET scanner where
    we have coincidences within and between "rings (polygons of modules)"
    The geometrical LORs can be sorted into a sinogram having a
    "plane", "view" and "radial" axis."""

    def __init__(
        self,
        scanner: RegularPolygonPETScannerGeometry,
        michelogram: Michelogram | None = None,
        radial_trim: int = 3,
        sinogram_order: SinogramSpatialAxisOrder = SinogramSpatialAxisOrder.RVP,
        zig_zag_order: SinogramZigZagOrder = SinogramZigZagOrder.END_FIRST,
        view_direction: ViewDirection = ViewDirection.PLUS,
        radial_direction: RadialDirection = RadialDirection.PLUS,
        lor_endpoint_order: LOREndpointOrder = LOREndpointOrder.START_END,
        view0_shift: int = 0,
    ) -> None:
        """

        Parameters
        ----------
        scanner : RegularPolygonPETScannerGeometry
            a regular polygon PET scanner.
        michelogram : Michelogram, optional
            the axial plane layout -- the single source of truth for the
            spanning combinatorics (segments, axial midpoints, ring-pair
            grouping, ordering).  If ``None`` (default), a span-1 layout with
            no constraint on the ring difference is used, i.e.
            ``Michelogram(scanner.num_rings, scanner.num_rings - 1, span=1)``.
            The Michelogram must have ``num_rings == scanner.num_rings``.
        radial_trim : int, optional
            number of geometrial LORs to disregard on each side in the radial
            direction (non-negative).  Defaults to 3.
        sinogram_order : SinogramSpatialAxisOrder, optional
            the order of the sinogram axes.  Defaults to
            ``SinogramSpatialAxisOrder.RVP``.
        zig_zag_order : SinogramZigZagOrder, optional
            the zig-zag ordering convention for in-ring detector pairs.
            Defaults to ``SinogramZigZagOrder.END_FIRST``.
        view_direction : ViewDirection, optional
            direction in which the view index increases (``PLUS`` default).
            View 0's central bin always connects detectors ``(0, N/2)``.
        radial_direction : RadialDirection, optional
            direction in which the radial index increases (``PLUS`` default).
            Together with ``ring_endpoint_ordering`` (crystal numbering) and
            ``view_direction`` these knobs reproduce any vendor's
            ``(view, radial) <-> detector-pair`` convention.
        lor_endpoint_order : LOREndpointOrder, optional
            which physical endpoint of each LOR is the start (``xstart``) vs the
            end (``xend``), by default ``LOREndpointOrder.START_END``.  Only
            matters for TOF, where it reverses the TOF-bin axis; non-TOF
            projections are unchanged.  See :class:`LOREndpointOrder` (note the
            ``tofcenter_offset`` caveat for non-zero offsets).
        view0_shift : int, optional
            non-negative integer ``m`` (default 0) that shifts the detector
            anchor of the views: view 0's central radial bin then connects
            detectors ``((0 + m) mod N, (N/2 + m) mod N)`` instead of
            ``(0, N/2)`` (``N`` = number of detectors per ring).  The same
            shift is applied to every view, i.e. it rotates the
            ``view -> detector-pair`` assignment by ``m`` crystals.
        """

        super().__init__(scanner)

        if michelogram is None:
            michelogram = Michelogram(
                num_rings=scanner.num_rings,
                max_ring_difference=scanner.num_rings - 1,
                span=1,
            )
        elif michelogram.num_rings != scanner.num_rings:
            raise ValueError(
                f"michelogram.num_rings ({michelogram.num_rings}) must equal "
                f"scanner.num_rings ({scanner.num_rings})"
            )

        if (
            isinstance(radial_trim, bool)
            or not _is_int(radial_trim)
            or radial_trim < 0
        ):
            raise ValueError(
                f"radial_trim must be a non-negative integer, got {radial_trim!r}"
            )
        radial_trim = int(radial_trim)
        n_ring = scanner.num_lor_endpoints_per_ring
        if n_ring % 2 != 0:
            raise ValueError(
                "the sinogram layout needs an even number of LOR endpoints per "
                f"ring, got {n_ring} (num_sides * num_lor_endpoints_per_side); "
                "with an odd number some LORs would connect a crystal with "
                "itself and others would be missing"
            )
        if scanner.num_sides % 2 != 0:
            warnings.warn(
                f"the scanner has an odd number of sides ({scanner.num_sides}): "
                "opposing crystals are not diametrically opposite, so the "
                "central radial bin does not pass through the scanner centre "
                "and the radial range is not symmetric about it (radial_trim "
                "trims the field of view asymmetrically; the radial sinogram "
                "symmetries do not hold)",
                stacklevel=2,
            )

        self._scanner = scanner
        self._radial_trim = radial_trim
        self._michelogram = michelogram
        self._max_ring_difference = self._michelogram.max_ring_difference
        self._span = self._michelogram.span

        self._num_rad = scanner.num_lor_endpoints_per_ring - 1 - 2 * self._radial_trim
        if self._num_rad < 1:
            raise ValueError(
                f"radial_trim={self._radial_trim} is too large for this scanner: "
                f"it leaves num_rad={self._num_rad} radial bins "
                f"(num_lor_endpoints_per_ring={scanner.num_lor_endpoints_per_ring}, "
                f"num_rad = num_lor_endpoints_per_ring - 1 - 2*radial_trim). "
                f"Reduce radial_trim to at most "
                f"{(scanner.num_lor_endpoints_per_ring - 2) // 2}."
            )
        self._num_views = scanner.num_lor_endpoints_per_ring // 2

        if not isinstance(lor_endpoint_order, LOREndpointOrder):
            raise TypeError("lor_endpoint_order must be a LOREndpointOrder")

        if not _is_int(view0_shift) or view0_shift < 0:
            raise ValueError("view0_shift must be a non-negative integer")

        self._sinogram_order = sinogram_order
        self._zig_zag_order = zig_zag_order
        self._view_direction = view_direction
        self._radial_direction = radial_direction
        self._lor_endpoint_order = lor_endpoint_order
        self._view0_shift = int(view0_shift)

        # declare all attributes set by the setup methods so they are
        # visible in __init__
        self._num_planes: int = 0
        # None only when span > 1; the properties guard with AttributeError
        # before returning.
        self._start_plane_index: Array | None = None
        self._end_plane_index: Array | None = None
        # always set to a real Array by the setup methods
        self._start_plane_z: Array = None  # type: ignore[assignment]
        self._end_plane_z: Array = None  # type: ignore[assignment]
        self._plane_multiplicity: Array = None  # type: ignore[assignment]
        self._plane_segment: Array = None  # type: ignore[assignment]
        self._start_in_ring_index: Array = None  # type: ignore[assignment]
        self._end_in_ring_index: Array = None  # type: ignore[assignment]

        self._setup_plane_data()
        self._setup_view_indices()
        if self._lor_endpoint_order is LOREndpointOrder.END_START:
            self._swap_lor_endpoints()

    def _swap_lor_endpoints(self) -> None:
        """Exchange the start/end endpoint of every LOR (see LOREndpointOrder).

        Swaps both the transaxial (in-ring) and axial (plane) start/end arrays
        together, so that ``xstart`` <-> ``xend`` and every ``start_*`` /
        ``end_*`` property stay mutually consistent.  Geometrically a no-op for
        non-TOF; for TOF it reverses the TOF-bin axis.
        """
        self._start_in_ring_index, self._end_in_ring_index = (
            self._end_in_ring_index,
            self._start_in_ring_index,
        )
        self._start_plane_z, self._end_plane_z = (
            self._end_plane_z,
            self._start_plane_z,
        )
        self._start_plane_index, self._end_plane_index = (
            self._end_plane_index,
            self._start_plane_index,
        )

    @property
    def scanner(self) -> RegularPolygonPETScannerGeometry:
        """the scanner for which coincidences are described"""
        return self._scanner


    @property
    def symmetry_axis(self) -> int:
        """the scanner (axial) axis: 0, 1 or 2"""
        return self._scanner.symmetry_axis
    @property
    def radial_trim(self) -> int:
        """number of geometrial LORs to disregard in the radial direction"""
        return self._radial_trim

    @property
    def max_ring_difference(self) -> int:
        """the maximum ring difference"""
        return self._max_ring_difference

    @property
    def num_planes(self) -> int:
        """number of planes in the sinogram"""
        return self._num_planes

    @property
    def num_rad(self) -> int:
        """number of radial elements in the sinogram"""
        return self._num_rad

    @property
    def num_views(self) -> int:
        """number of views in the sinogram"""
        return self._num_views

    @property
    def span(self) -> int | None:
        """axial compression factor (1 = no compression; ``None`` for GE layout)"""
        return self._span

    @property
    def michelogram(self) -> Michelogram:
        """The :class:`Michelogram` describing the axial plane layout.

        This is the single source of truth for the spanning combinatorics
        (segments, axial midpoints, ring-pair grouping, ordering).  Useful
        for visualization, axial compression operators, or any user code
        that needs access to the integer ring-pair structure.
        """
        return self._michelogram

    @property
    def start_plane_index(self) -> Array:
        """start ring index for all planes (only defined for single-ring-pair planes)"""
        if self._michelogram.max_multiplicity > 1:
            raise ValueError(
                "start_plane_index is only defined when every plane is a single "
                "ring pair (span=1). Use start_plane_z instead."
            )
        assert self._start_plane_index is not None
        return self._start_plane_index

    @property
    def end_plane_index(self) -> Array:
        """end ring index for all planes (only defined for single-ring-pair planes)"""
        if self._michelogram.max_multiplicity > 1:
            raise ValueError(
                "end_plane_index is only defined when every plane is a single "
                "ring pair (span=1). Use end_plane_z instead."
            )
        assert self._end_plane_index is not None
        return self._end_plane_index

    @property
    def start_plane_z(self) -> Array:
        """start z-coordinate for all planes (averaged over constituent ring pairs for span > 1)"""
        return self._start_plane_z

    @property
    def end_plane_z(self) -> Array:
        """end z-coordinate for all planes (averaged over constituent ring pairs for span > 1)"""
        return self._end_plane_z

    @property
    def plane_multiplicity(self) -> Array:
        """number of ring pairs contributing to each plane (always 1 for span=1)"""
        return self._plane_multiplicity

    @property
    def plane_segment(self) -> Array:
        """Signed segment number for each plane.

        The segment follows the :attr:`michelogram`'s ring order: for span 1
        it equals the Michelogram's ring difference ``rd = e - s``.  With
        ``lor_endpoint_order=END_START`` the descriptor exchanges the start and
        end of every LOR (:attr:`start_plane_index` is the Michelogram's end
        ring), but the segment numbers keep their sign, i.e. then
        ``plane_segment == start_plane_index - end_plane_index`` for span 1.
        """
        return self._plane_segment

    @property
    def start_in_ring_index(self) -> Array:
        """start index within ring for all views - shape (num_views, num_rad)"""
        return self._start_in_ring_index

    @property
    def end_in_ring_index(self) -> Array:
        """end index within ring for all views - shape (num_views, num_rad)"""
        return self._end_in_ring_index

    @property
    def sinogram_order(self) -> SinogramSpatialAxisOrder:
        """the order of the sinogram axes"""
        return self._sinogram_order

    @property
    def zig_zag_order(self) -> SinogramZigZagOrder:
        """the zig-zag ordering convention for in-ring detector pairs"""
        return self._zig_zag_order

    @property
    def view_direction(self) -> ViewDirection:
        """direction in which the view index increases"""
        return self._view_direction

    @property
    def radial_direction(self) -> RadialDirection:
        """direction in which the radial index increases"""
        return self._radial_direction

    @property
    def lor_endpoint_order(self) -> LOREndpointOrder:
        """which physical endpoint is the LOR start (``xstart``) vs end (``xend``)"""
        return self._lor_endpoint_order

    @property
    def view0_shift(self) -> int:
        """detector-anchor shift ``m`` of the views (view 0's central bin
        connects ``((0 + m) mod N, (N/2 + m) mod N)``)"""
        return self._view0_shift

    def _setup_plane_data(self) -> None:
        """Project the Michelogram's per-plane data onto the scanner's xp/device.

        Reads ``plane_segment`` and ``plane_multiplicity`` directly from the
        Michelogram and casts them to ``xp`` arrays on the scanner's device.
        Computes ``start_plane_z`` / ``end_plane_z`` by averaging the scanner's
        ring positions over each plane's contributing ring pairs via
        :meth:`Michelogram.average_z_per_plane`.

        For ``span == 1`` the per-plane data is single-valued, so
        ``start_plane_index`` and ``end_plane_index`` are exposed as 1-D
        arrays of ring indices (the first column of the Michelogram's padded
        layout).  For ``span > 1`` they remain ``None`` and the
        :attr:`start_plane_index` / :attr:`end_plane_index` properties raise
        ``ValueError``; the padded per-plane ring indices are available
        via ``self.michelogram.plane_start_rings`` / ``plane_end_rings``.
        """
        m = self._michelogram
        xp = self.xp
        dev = self.dev

        self._num_planes = m.num_planes
        self._plane_segment = xp.asarray(m.plane_segment, device=dev)
        self._plane_multiplicity = xp.asarray(m.plane_multiplicity, device=dev)

        ring_positions_np = np.asarray(
            to_numpy_array(self._scanner.ring_positions), dtype=np.float64
        )
        start_z, end_z = m.average_z_per_plane(ring_positions_np)
        self._start_plane_z = xp.asarray(start_z, device=dev)
        self._end_plane_z = xp.asarray(end_z, device=dev)

        if m.max_multiplicity == 1:
            self._start_plane_index = xp.asarray(m.plane_start_rings[:, 0], device=dev)
            self._end_plane_index = xp.asarray(m.plane_end_rings[:, 0], device=dev)
        else:
            self._start_plane_index = None
            self._end_plane_index = None

    def _setup_view_indices(self) -> None:
        """Build the (view, radial) -> (start, end) in-ring crystal index maps.

        Convention (STIR-compatible anchor): view 0's *central* radial bin
        connects detectors ``(0, N/2)``.  For signed tangential coordinate
        ``t`` (``t = 0`` at the centre) and view ``v``,

            start = ( s_v * v + a(t) )            mod N
            end   = ( s_v * v - b(t) + N/2 )       mod N

        where ``a, b`` are the interleaving half-steps ``floor(t/2)`` and
        ``ceil(t/2)`` (swapped by ``zig_zag_order``), ``s_v = +/-1`` from
        ``view_direction`` and the radial coordinate is flipped by
        ``radial_direction`` (``s_r = +/-1``).  ``ring_endpoint_ordering`` on
        the scanner independently controls the physical crystal numbering.  A
        non-negative ``view0_shift = m`` adds ``m`` to both endpoints, so view
        0's central bin connects ``((0 + m) mod N, (N/2 + m) mod N)``.
        """
        n = self._scanner.num_lor_endpoints_per_ring
        nv = self._num_views  # = n // 2
        trim = self._radial_trim

        # full (untrimmed) signed tangential coordinate, centred at 0
        # (n-1 bins; t == 0 is the central opposing-pair LOR).
        center = (n - 2) // 2
        t_full = np.arange(n - 1, dtype=np.int64) - center

        s_v = 1 if self._view_direction is ViewDirection.PLUS else -1
        s_r = 1 if self._radial_direction is RadialDirection.PLUS else -1
        t = s_r * t_full

        a = np.floor_divide(t, 2)  # floor(t/2)
        b = np.floor_divide(t + 1, 2)  # ceil(t/2)
        if self._zig_zag_order is SinogramZigZagOrder.START_FIRST:
            a, b = b, a

        # ``view0_shift`` rotates the detector anchor of every view by m crystals
        v = s_v * np.arange(nv, dtype=np.int64)[:, None] + self._view0_shift  # (nv, 1)
        start = (v + a[None, :]) % n  # (nv, n-1)
        end = (v - b[None, :] + n // 2) % n

        # keep the central `num_rad` radial bins (symmetric trim)
        rad_slc = slice(trim, (n - 1) - trim)
        start = start[:, rad_slc].astype(np.int32)
        end = end[:, rad_slc].astype(np.int32)

        self._start_in_ring_index = self.xp.asarray(start, device=self.dev)
        self._end_in_ring_index = self.xp.asarray(end, device=self.dev)

    def get_lor_coordinates(
        self,
        views: None | Array = None,
    ) -> tuple[Array, Array]:
        """return the start and end coordinates of all LORs / or a subset of views

        Parameters
        ----------
        views : None | Array, optional
            the views to consider, by default None means all views

        Returns
        -------
        xstart : Array
            Float array of shape ``(*spatial_sinogram_shape, 3)`` containing
            the LOR start coordinates for the selected views.
        xend : Array
            Float array of the same shape as ``xstart`` containing the LOR
            end coordinates.
        """

        if views is None:
            views = self.xp.arange(self.num_views, device=self.dev)

        # --- (1) setup the LOR start / end points for all views of plane 0

        start_in_ring_index = self.xp.take(self.start_in_ring_index, views, axis=0)
        end_in_ring_index = self.xp.take(self.end_in_ring_index, views, axis=0)

        if self.view_axis_num > self.radial_axis_num:
            start_in_ring_index = start_in_ring_index.T
            end_in_ring_index = end_in_ring_index.T

        shape_2d = start_in_ring_index.shape

        start_inds_2d = self.xp.reshape(start_in_ring_index, (-1,))
        end_inds_2d = self.xp.reshape(end_in_ring_index, (-1,))

        xstart_2d = self.xp.reshape(
            self.scanner.get_lor_endpoints(
                self.xp.zeros_like(start_inds_2d), start_inds_2d
            ),
            shape_2d + (3,),
        )
        xend_2d = self.xp.reshape(
            self.scanner.get_lor_endpoints(
                self.xp.zeros_like(end_inds_2d), end_inds_2d
            ),
            shape_2d + (3,),
        )

        xstart_3d = []
        xend_3d = []

        # --- (2) stack copies of the plane 0 LOR start / end points for all planes with updated "z" coordinates

        for i in range(self.num_planes):
            xstart = self.xp.asarray(xstart_2d, copy=True)
            xend = self.xp.asarray(xend_2d, copy=True)

            xstart[..., self._scanner.symmetry_axis] = float(self._start_plane_z[i])
            xend[..., self._scanner.symmetry_axis] = float(self._end_plane_z[i])

            xstart_3d.append(xstart)
            xend_3d.append(xend)

        xstart_3d = self.xp.stack(xstart_3d, axis=self.plane_axis_num)
        xend_3d = self.xp.stack(xend_3d, axis=self.plane_axis_num)

        return xstart_3d, xend_3d

    def show_views(
        self, ax: Axes, views: Array, planes: Array, lw: float = 0.2, **kwargs
    ) -> None:
        """Show all LORs for the given views and planes.

        Parameters
        ----------
        ax : plt.Axes
            A 3D matplotlib axes.
        views : Array
            Integer array of view indices to display.
        planes : Array
            Integer array of plane indices to display.
        lw : float, optional
            Line width, by default 0.2.
        """

        xs, xe = self.get_lor_coordinates(views=views)

        xs = self.xp.reshape(
            self.xp.take(xs, planes, axis=self.plane_axis_num), (-1, 3)
        )
        xe = self.xp.reshape(
            self.xp.take(xe, planes, axis=self.plane_axis_num), (-1, 3)
        )

        p1s = to_numpy_array(xs)
        p2s = to_numpy_array(xe)

        ls = np.hstack([p1s, p2s]).copy()
        ls = ls.reshape((-1, 2, 3))
        lc = Line3DCollection(ls, linewidths=lw, **kwargs)
        ax.add_collection(lc)

    def show_tof_bins(
        self,
        ax: Axes3D,
        tof_parameters: TOFParameters,
        views: int | Array | None = None,
        plane: int = 0,
        show_endpoints: bool = True,
        bin_cmap: str = "seismic",
        show_bin_labels: bool = False,
        label_fontsize: float = 8.0,
        lw: float = 2.0,
        show_colorbar: bool = False,
    ) -> None:
        """Visualise the TOF bin grid for the specified sinogram views and plane.

        Each LOR is drawn as a sequence of coloured line segments -- one per
        TOF bin -- directly along the LOR ("zebra" style).  Bin colour runs
        from blue (bin 0, xstart side) to red (bin N-1, xend side) via
        ``bin_cmap``.  Bins whose extent falls completely outside the physical
        LOR (i.e. beyond the detector positions) are silently skipped, so
        short edge LORs naturally show fewer coloured segments than central
        ones.

        Parameters
        ----------
        ax : Axes3D
            3-D matplotlib axes to draw on.  The caller is responsible for
            creating the figure and axes.
        tof_parameters : TOFParameters
            TOF bin geometry (number of bins, bin width, centre offset).
        views : int, array-like, or None
            Sinogram view index / indices to draw.

            * ``int`` -- draw only that view.
            * array-like -- draw those specific views.
            * ``None`` (default) -- draw the single middle view
              (``num_views // 2``).

        plane : int
            Sinogram plane index (axial ring pair).  Default ``0``.
        show_endpoints : bool
            Call :meth:`~.RegularPolygonPETScannerGeometry.show_lor_endpoints`
            to annotate detector positions.  Default ``True``.
        bin_cmap : str
            Matplotlib colourmap for the bin segments.  Default ``"seismic"``.
        show_bin_labels : bool
            Annotate the bin numbers on the central LOR of the drawn set.
            Default ``False`` (useful only for scanners with few LORs).
        label_fontsize : float
            Font size for bin labels when ``show_bin_labels=True``.
        lw : float
            Line width of the coloured bin segments.  Default ``2.0``.
        show_colorbar : bool
            Add a colorbar mapping bin index to colour.  Default ``False``.
        """
        num_tof_bins = tof_parameters.num_tofbins
        tofbin_width = tof_parameters.tofbin_width
        if not _is_scalar(tof_parameters.tofcenter_offset):
            raise NotImplementedError(
                "show_tof_bins supports only a scalar tofcenter_offset"
            )
        tofcenter_off = _scalar_value(tof_parameters.tofcenter_offset)

        fig = ax.get_figure()

        if views is None:
            views = self.xp.asarray([self.num_views // 2], device=self.dev)
        elif isinstance(views, int):
            views = self.xp.asarray([views], device=self.dev)
        else:
            views = self.xp.asarray(views, device=self.dev)

        if show_endpoints:
            self.scanner.show_lor_endpoints(ax, annotation_fontsize=8)

        xstart_all, xend_all = self.get_lor_coordinates(views=views)
        xs_np = to_numpy_array(xstart_all)
        xe_np = to_numpy_array(xend_all)

        p_ax = self.plane_axis_num
        xs_plane = np.take(xs_np, [plane], axis=p_ax).squeeze(axis=p_ax)
        xe_plane = np.take(xe_np, [plane], axis=p_ax).squeeze(axis=p_ax)
        xs_flat = xs_plane.reshape(-1, 3)
        xe_flat = xe_plane.reshape(-1, 3)

        bin_colors = plt.get_cmap(bin_cmap)(np.linspace(0, 1, num_tof_bins))

        sym_hat = np.zeros(3)
        sym_hat[self.scanner.symmetry_axis] = 1.0

        n_lors = xs_flat.shape[0]
        label_idx = n_lors // 2

        for idx in range(n_lors):
            xs = xs_flat[idx]
            xe = xe_flat[idx]
            lor_vec = xe - xs
            lor_len = np.linalg.norm(lor_vec)
            lor_dir = lor_vec / lor_len
            midpoint = (xs + xe) / 2
            lor_half = lor_len / 2.0

            for k in range(num_tof_bins):
                t_a = (k - num_tof_bins / 2) * tofbin_width + tofcenter_off
                t_b = (k + 1 - num_tof_bins / 2) * tofbin_width + tofcenter_off
                t_a = max(t_a, -lor_half)
                t_b = min(t_b, lor_half)
                if t_a >= t_b:
                    continue
                p1 = midpoint + t_a * lor_dir
                p2 = midpoint + t_b * lor_dir
                ax.plot(
                    [p1[0], p2[0]],
                    [p1[1], p2[1]],
                    [p1[2], p2[2]],
                    color=bin_colors[k],
                    lw=lw,
                    solid_capstyle="butt",
                    zorder=3,
                )

            if show_bin_labels and idx == label_idx:
                lor_proj = lor_dir - np.dot(lor_dir, sym_hat) * sym_hat
                proj_len = np.linalg.norm(lor_proj)
                if proj_len > 1e-6:
                    lor_proj /= proj_len
                perp = np.cross(sym_hat, lor_proj)
                perp_len = np.linalg.norm(perp)
                if perp_len > 1e-6:
                    perp /= perp_len
                label_off = perp * self.scanner.radius * 0.12

                for k in range(num_tof_bins):
                    t_c = (k - (num_tof_bins - 1) / 2) * tofbin_width + tofcenter_off
                    if abs(t_c) > lor_half:
                        continue
                    lc = midpoint + t_c * lor_dir + label_off
                    ax.text(
                        lc[0],
                        lc[1],
                        lc[2],
                        str(k),
                        fontsize=label_fontsize,
                        ha="center",
                    )

        ax.set_xlabel("x0 (mm)")
        ax.set_ylabel("x1 (mm)")
        ax.set_zlabel("x2 (mm)")

        if show_colorbar:
            from matplotlib.colors import Normalize
            import matplotlib.cm as mpl_cm

            norm = Normalize(vmin=0, vmax=num_tof_bins - 1)
            sm = mpl_cm.ScalarMappable(cmap=bin_cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, shrink=0.4, pad=0.05, label="TOF bin")
            cbar.set_ticks(range(num_tof_bins))

    def show_michelogram(
        self,
        ax: Axes,
        show_merge_lines: bool = True,
        **kwargs,
    ) -> None:
        """Visualize the Michelogram.

        Thin wrapper around :meth:`Michelogram.show`; see that method for full
        documentation of arguments.
        """
        self._michelogram.show(ax, show_merge_lines=show_merge_lines, **kwargs)

    def show_segment_lors(
        self,
        axs=None,
        uncompressed_lor_kwargs: dict | None = None,
        compressed_lor_kwargs: dict | None = None,
    ):
        """Side-view LOR diagram per segment with the Michelogram inset.

        Thin wrapper around :meth:`Michelogram.show_segment_lors`; this
        method supplies the scanner's ring positions automatically.  See
        :meth:`Michelogram.show_segment_lors` for full documentation.
        """
        ring_positions_np = np.asarray(
            to_numpy_array(self._scanner.ring_positions), dtype=np.float64
        )
        return self._michelogram.show_segment_lors(
            ring_positions_np,
            axs=axs,
            uncompressed_lor_kwargs=uncompressed_lor_kwargs,
            compressed_lor_kwargs=compressed_lor_kwargs,
        )

class TabulatedSinogramLORDescriptor(_SinogramLayoutMixin, PETLORDescriptor):
    """Sinogram LOR descriptor defined by tables of LOR endpoints.

    The LORs of a sinogram are **separable**: the transaxial endpoints depend
    only on (view, radial bin), the axial endpoints only on the plane.  The LOR
    of bin (view :math:`v`, radial bin :math:`r`, plane :math:`p`) runs from

    .. math::

        (\\text{transaxial\\_start}[v, r],\\; \\text{plane\\_start\\_z}[p])
        \\quad\\text{to}\\quad
        (\\text{transaxial\\_end}[v, r],\\; \\text{plane\\_end\\_z}[p]),

    with the two transaxial coordinates placed on the axes other than
    ``symmetry_axis`` (in increasing axis order) and the axial coordinate on
    ``symmetry_axis``.  All coordinates are world coordinates in mm.

    Unlike :class:`RegularPolygonPETLORDescriptor`, which derives the LORs from
    a scanner geometry, this class takes the LORs as given.  This describes
    sinograms of any scanner whose LORs can be tabulated -- e.g. data
    preprocessed by other software (with mashed views, arbitrary axial
    compression, detectors in blocks) -- with the same projector
    (:class:`.RegularPolygonPETProjector`), TOF handling and view subsets.
    The tables are small: :math:`4 \\cdot n_v n_r + 2 n_p` numbers.

    :meth:`from_lor_descriptor` tabulates an existing
    :class:`RegularPolygonPETLORDescriptor`.
    """

    def __init__(
        self,
        xp: ModuleType,
        dev: str,
        transaxial_start: Array,
        transaxial_end: Array,
        plane_start_z: Array,
        plane_end_z: Array,
        symmetry_axis: int = 2,
        sinogram_order: SinogramSpatialAxisOrder = SinogramSpatialAxisOrder.VRP,
    ) -> None:
        """
        Parameters
        ----------
        xp : ModuleType
            array module (array API compatible, e.g. ``array_api_compat.numpy``)
        dev : str
            device of the tables and of the returned LOR coordinates
        transaxial_start, transaxial_end : Array
            transaxial LOR start / end points in mm, shape
            ``(num_views, num_rad, 2)``; the last axis holds the coordinates
            along the two axes other than ``symmetry_axis``, in increasing
            axis order
        plane_start_z, plane_end_z : Array
            axial coordinate (along ``symmetry_axis``) of the LOR start / end
            points in mm for every plane, shape ``(num_planes,)``
        symmetry_axis : int, optional
            the scanner (axial) axis of the world coordinates, by default 2
        sinogram_order : SinogramSpatialAxisOrder, optional
            order of the spatial sinogram axes, by default
            ``SinogramSpatialAxisOrder.VRP`` (views outermost, planes
            innermost: the fastest order for projections of images whose
            scanner axis is the last axis, and contiguous views for view
            subsets)
        """
        if symmetry_axis not in (0, 1, 2):
            raise ValueError("symmetry_axis must be 0, 1 or 2")
        if not isinstance(sinogram_order, SinogramSpatialAxisOrder):
            raise TypeError("sinogram_order must be a SinogramSpatialAxisOrder")

        def as_float(a: Array) -> Array:
            return xp.asarray(a, dtype=xp.float32, device=dev)

        ts, te = as_float(transaxial_start), as_float(transaxial_end)
        zs, ze = as_float(plane_start_z), as_float(plane_end_z)
        if ts.ndim != 3 or ts.shape[-1] != 2:
            raise ValueError("transaxial_start must have shape (num_views, num_rad, 2)")
        if te.shape != ts.shape:
            raise ValueError("transaxial_end must have the shape of transaxial_start")
        if zs.ndim != 1 or ze.shape != zs.shape:
            raise ValueError("plane_start_z and plane_end_z must have the same shape (num_planes,)")

        self._xp = xp
        # device object of the tables (array_api_compat.device)
        self._dev = array_api_compat.device(ts)
        self._transaxial_start = ts
        self._transaxial_end = te
        self._plane_start_z = zs
        self._plane_end_z = ze
        self._symmetry_axis = int(symmetry_axis)
        self._sinogram_order = sinogram_order

    @classmethod
    def from_lor_descriptor(
        cls,
        lor_descriptor: RegularPolygonPETLORDescriptor,
        sinogram_order: SinogramSpatialAxisOrder | None = None,
    ) -> "TabulatedSinogramLORDescriptor":
        """Tabulate the LORs of a :class:`RegularPolygonPETLORDescriptor`.

        Parameters
        ----------
        lor_descriptor : RegularPolygonPETLORDescriptor
            the descriptor to tabulate
        sinogram_order : SinogramSpatialAxisOrder or None, optional
            sinogram order of the new descriptor, by default (None) the one
            of ``lor_descriptor``

        Returns
        -------
        TabulatedSinogramLORDescriptor
            descriptor with the same LORs (bin by bin, for every view subset)
        """
        xp = lor_descriptor.xp
        sym = lor_descriptor.symmetry_axis
        trans = [i for i in range(3) if i != sym]
        xs, xe = lor_descriptor.get_lor_coordinates()
        perm = (lor_descriptor.view_axis_num, lor_descriptor.radial_axis_num, lor_descriptor.plane_axis_num, 3)
        xs = xp.permute_dims(xs, perm)  # (view, radial, plane, 3)
        xe = xp.permute_dims(xe, perm)
        return cls(
            xp,
            lor_descriptor.dev,
            transaxial_start=xp.stack([xs[:, :, 0, trans[0]], xs[:, :, 0, trans[1]]], axis=-1),
            transaxial_end=xp.stack([xe[:, :, 0, trans[0]], xe[:, :, 0, trans[1]]], axis=-1),
            plane_start_z=xs[0, 0, :, sym],
            plane_end_z=xe[0, 0, :, sym],
            symmetry_axis=sym,
            sinogram_order=lor_descriptor.sinogram_order if sinogram_order is None else sinogram_order,
        )

    @property
    def xp(self) -> ModuleType:
        """array module of the tables and of the returned LOR coordinates"""
        return self._xp

    @property
    def dev(self):
        """device of the tables and of the returned LOR coordinates
        (``array_api_compat.device``)"""
        return self._dev

    @property
    def scanner(self) -> None:
        """None: a tabulated descriptor has no scanner geometry"""
        return None

    @property
    def symmetry_axis(self) -> int:
        """the scanner (axial) axis of the world coordinates: 0, 1 or 2"""
        return self._symmetry_axis

    @property
    def sinogram_order(self) -> SinogramSpatialAxisOrder:
        """order of the spatial sinogram axes"""
        return self._sinogram_order

    @property
    def num_views(self) -> int:
        """number of views"""
        return int(self._transaxial_start.shape[0])

    @property
    def num_rad(self) -> int:
        """number of radial bins"""
        return int(self._transaxial_start.shape[1])

    @property
    def num_planes(self) -> int:
        """number of planes"""
        return int(self._plane_start_z.shape[0])

    @property
    def transaxial_start(self) -> Array:
        """transaxial LOR start points, shape ``(num_views, num_rad, 2)``"""
        return self._transaxial_start

    @property
    def transaxial_end(self) -> Array:
        """transaxial LOR end points, shape ``(num_views, num_rad, 2)``"""
        return self._transaxial_end

    @property
    def plane_start_z(self) -> Array:
        """axial LOR start coordinate of every plane, shape ``(num_planes,)``"""
        return self._plane_start_z

    @property
    def plane_end_z(self) -> Array:
        """axial LOR end coordinate of every plane, shape ``(num_planes,)``"""
        return self._plane_end_z

    def get_lor_coordinates(self, views: None | Array = None) -> tuple[Array, Array]:
        """return the start and end coordinates of all LORs / or a subset of views

        Parameters
        ----------
        views : None | Array, optional
            the views to consider, by default None means all views

        Returns
        -------
        xstart : Array
            Float array of shape ``(*spatial_sinogram_shape, 3)`` (with the
            number of selected views on the view axis) containing the LOR
            start coordinates.
        xend : Array
            Float array of the same shape as ``xstart`` containing the LOR
            end coordinates.
        """
        xp = self.xp
        if views is None:
            views = xp.arange(self.num_views, device=self.dev)

        order = self.sinogram_order.name  # e.g. "VRP"
        v_ax, r_ax, p_ax = order.index("V"), order.index("R"), order.index("P")

        def assemble(trans: Array, z: Array) -> Array:
            t = xp.take(trans, views, axis=0)  # (nv, nr, 2)
            shape = [0, 0, 0]
            shape[v_ax], shape[r_ax], shape[p_ax] = t.shape[0], t.shape[1], z.shape[0]
            # transaxial coordinate k as (nv, nr) placed on the view / radial axes
            vr_shape = [1, 1, 1]
            vr_shape[v_ax], vr_shape[r_ax] = t.shape[0], t.shape[1]
            vr_perm = (0, 1) if v_ax < r_ax else (1, 0)
            p_shape = [1, 1, 1]
            p_shape[p_ax] = z.shape[0]
            comps = []
            k = 0
            for ax in range(3):
                if ax == self._symmetry_axis:
                    c = xp.reshape(z, tuple(p_shape))
                else:
                    c = xp.reshape(xp.permute_dims(t[:, :, k], vr_perm), tuple(vr_shape))
                    k += 1
                comps.append(xp.broadcast_to(c, tuple(shape)))
            # stacking along a new last axis gives a C-contiguous array
            return xp.stack(comps, axis=-1)

        return (
            assemble(self._transaxial_start, self._plane_start_z),
            assemble(self._transaxial_end, self._plane_end_z),
        )

    def show_lor_endpoints(self, ax: Axes, views: None | Array = None, **kwargs) -> None:
        """scatter plot of the transaxial LOR endpoints (3D axes)

        Parameters
        ----------
        ax : Axes
            3D matplotlib axes
        views : None | Array, optional
            views to show, by default all
        **kwargs
            passed to ``ax.scatter``
        """
        xs, xe = self.get_lor_coordinates(views)
        pts = np.concatenate(
            [np.reshape(to_numpy_array(xs), (-1, 3)), np.reshape(to_numpy_array(xe), (-1, 3))]
        )
        pts = np.unique(pts, axis=0)
        kwargs.setdefault("s", 1)
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], **kwargs)


class SinogramAxialCompressionOperator(LinearOperator):
    """Linear operator that axially compresses a span-1 PET sinogram to a higher odd span (or GE).

    The output layout is chosen with ``target_layout``: a STANDARD higher odd
    ``span`` (default) or the GE layout (``target_layout=MichelogramLayout.GE``,
    which ignores ``target_span``).  In both cases every span-1 ring pair is
    assigned to an output plane by the target :class:`Michelogram`.  A useful
    consequence: the ``mode="average"`` **adjoint** distributes a compressed
    sinogram back onto the span-1 grid while preserving counts -- e.g. to
    un-combine a GE sinogram into span-1 (and then, say, mash it with
    :class:`SinogramMashingOperator`).

    For an input :class:`RegularPolygonPETLORDescriptor` with ``span=1`` and a
    target odd span :math:`S`, every span-1 ring pair
    :math:`(s, e)` is assigned to an output bin
    :math:`(\\text{segment}, \\text{axial midpoint})` where

    * ``segment`` is determined by the ring difference :math:`rd = e - s` under
      target span :math:`S` (see :meth:`Michelogram.ring_diff_to_segment`),
    * ``axial midpoint`` is :math:`s + e` (an integer equal to twice the actual
      midpoint).

    All span-1 ring pairs sharing the same
    :math:`(\\text{segment}, s + e)` collapse into a single output plane.

    Two reduction modes are supported:

    * ``mode="sum"`` (default).  The output plane is the **sum** of the
      contributing input planes:

      .. math::

          y_n \\;=\\; \\sum_{p_1 \\in \\mathcal{G}(n)} x_{p_1}
          \\qquad
          \\left(G^T y\\right)_{p_1} \\;=\\; y_{\\,\\tau(p_1)}\\,.

      This is the natural reduction for **counts-like** sinograms -- emission
      data, measured counts, randoms, etc. -- which add when ring pairs are
      grouped together.

    * ``mode="average"``.  The output plane is the **mean** of the
      contributing input planes:

      .. math::

          y_n \\;=\\; \\frac{1}{m_n} \\sum_{p_1 \\in \\mathcal{G}(n)} x_{p_1}
          \\qquad
          \\left(G_{\\rm avg}^T y\\right)_{p_1}
              \\;=\\; \\frac{y_{\\,\\tau(p_1)}}{m_{\\,\\tau(p_1)}}\\,.

      This is the natural reduction for **multiplicative-factor** sinograms --
      attenuation factors, sensitivity / normalisation factors, geometric
      efficiency -- which should *average* rather than *sum* when ring pairs
      are grouped together.

    In both expressions, :math:`\\mathcal{G}(n)` is the set of input plane
    indices mapped to output plane :math:`n`, :math:`m_n = |\\mathcal{G}(n)|`
    is the plane multiplicity, and :math:`\\tau(p_1)` is the output plane
    index for input plane :math:`p_1`.

    Output plane ordering is that of a :class:`RegularPolygonPETLORDescriptor`
    with the same scanner and sinogram layout as the input, but with a
    :class:`Michelogram` of span ``target_span`` (same ``max_ring_difference``
    and, by default, the same segment order as the input).  That companion
    descriptor is exposed as :attr:`out_lor_descriptor` for visualization
    (e.g. ``show_michelogram``, ``show_segment_lors``) or for composing the
    operator with a span-:math:`S` projector.

    The closed-form operator 2-norms are

    .. math::

        \\|G_{\\rm sum}\\|_2 = \\sqrt{\\max_n m_n}\\,, \\qquad
        \\|G_{\\rm avg}\\|_2 = 1 / \\sqrt{\\min_n m_n}\\,,

    derived from :math:`G_{\\rm sum} G_{\\rm sum}^T = \\operatorname{diag}(m_n)`
    and :math:`G_{\\rm avg} G_{\\rm avg}^T = \\operatorname{diag}(1/m_n)`.
    :meth:`norm` returns these directly without power iteration.

    Parameters
    ----------
    lor_descriptor : RegularPolygonPETLORDescriptor
        A ``span=1`` LOR descriptor whose sinogram is to be compressed.  If its
        Michelogram is segment-restricted (:meth:`Michelogram.select_segments`),
        the output keeps only the target segments that it fills, and every
        kept target plane must receive all of its span-1 ring pairs
        (``ValueError`` otherwise, naming the span-1 segments to select).  The
        companion :attr:`out_lor_descriptor` inherits the input's sinogram
        layout, including ``lor_endpoint_order`` and ``view0_shift``.
    target_span : int or None
        Odd integer ``>= 1`` giving the target axial compression (STANDARD
        layout).  ``1`` is accepted and yields the identity (unless
        ``target_segment_order`` differs from the input's segment order, in
        which case it is a permutation of the planes).
        Ignored (and may be ``None``) when ``target_layout`` is
        :attr:`MichelogramLayout.GE`.
    mode : {"sum", "average"}, optional
        Reduction mode.  ``"sum"`` (default) is appropriate for counts-like
        sinograms; ``"average"`` is appropriate for multiplicative-factor
        sinograms such as attenuation or sensitivity factors.  ``"average"`` is
        also the mode whose **adjoint** distributes a compressed sinogram back to
        span-1 while preserving counts (e.g. to un-combine a GE sinogram).
    num_tof_bins : int or None, optional
        If ``None`` (default), the operator acts on the 3D spatial sinogram
        with shape :attr:`RegularPolygonPETLORDescriptor.spatial_sinogram_shape`.
        If a positive integer, the operator acts on a 4D TOF sinogram whose
        trailing axis (size ``num_tof_bins``) is the TOF axis and is passed
        through unchanged.
    target_layout : MichelogramLayout, optional
        Axial layout of the output sinogram.  ``STANDARD`` (default) uses
        ``target_span``; ``GE`` compresses the span-1 input to the GE layout
        (``target_span`` is ignored).  The GE target requires a span-1 input.
    target_segment_order : SegmentOrder or None, optional
        Segment ordering of the output sinogram.  ``None`` (default) uses the
        segment order of the input Michelogram.  See :class:`SegmentOrder`.

        .. versionchanged:: 3.0
           The default is the segment order of the input instead of
           ``SegmentOrder.POSITIVE_FIRST``.

    Examples
    --------
    >>> import array_api_compat.numpy as xp
    >>> import parallelproj.pet_scanners as pps
    >>> import parallelproj.pet_lors as ppl
    >>> scanner = pps.RegularPolygonPETScannerGeometry(
    ...     xp, "cpu", radius=65.0, num_sides=12, num_lor_endpoints_per_side=4,
    ...     lor_spacing=4.0, ring_positions=xp.asarray([0.0, 1.0, 2.0]),
    ...     symmetry_axis=2,
    ... )
    >>> lor_s1 = ppl.RegularPolygonPETLORDescriptor(
    ...     scanner, ppl.Michelogram(scanner.num_rings, 2, span=1), radial_trim=1,
    ... )
    >>> comp = ppl.SinogramAxialCompressionOperator(lor_s1, target_span=3)
    >>> comp.in_shape, comp.out_shape  # doctest: +SKIP
    ((..., ..., 9), (..., ..., 7))
    >>> comp.adjointness_test(xp, "cpu")
    True
    """

    def __init__(
        self,
        lor_descriptor: RegularPolygonPETLORDescriptor,
        target_span: int | None = None,
        mode: str = "sum",
        num_tof_bins: int | None = None,
        target_layout: MichelogramLayout = MichelogramLayout.STANDARD,
        target_segment_order: SegmentOrder | None = None,
    ) -> None:
        if not isinstance(lor_descriptor, RegularPolygonPETLORDescriptor):
            raise TypeError("lor_descriptor must be a RegularPolygonPETLORDescriptor")
        if lor_descriptor.span != 1:
            raise ValueError("input lor_descriptor must have span=1")
        if not isinstance(target_layout, MichelogramLayout):
            raise TypeError("target_layout must be a MichelogramLayout")
        if target_segment_order is None:
            target_segment_order = lor_descriptor.michelogram.segment_order
        elif not isinstance(target_segment_order, SegmentOrder):
            raise TypeError("target_segment_order must be a SegmentOrder or None")
        if mode not in ("sum", "average"):
            raise ValueError(f"mode must be 'sum' or 'average', got {mode!r}")
        target_span = _int_arg(target_span)
        num_tof_bins = _int_arg(num_tof_bins)
        if num_tof_bins is not None and (
            not _is_int(num_tof_bins) or num_tof_bins < 1
        ):
            raise ValueError("num_tof_bins must be a positive integer or None")

        super().__init__()

        self._lor_descriptor = lor_descriptor
        self._target_layout = target_layout
        self._target_segment_order = target_segment_order
        self._mode = mode
        self._num_tof_bins = num_tof_bins

        self._xp = lor_descriptor.xp
        self._dev = lor_descriptor.dev
        self._plane_axis = lor_descriptor.plane_axis_num

        # Build the target Michelogram exactly once and reuse it for both
        # the companion descriptor and the compression index maps below.
        if target_layout is MichelogramLayout.GE:
            # GE target: span is meaningless; keep the input's max ring difference
            self._target_span = None
            target_michelogram = Michelogram(
                num_rings=lor_descriptor.scanner.num_rings,
                max_ring_difference=lor_descriptor.max_ring_difference,
                layout=MichelogramLayout.GE,
                segment_order=target_segment_order,
            )
        else:
            if (
                not _is_int(target_span)
                or target_span < 1
                or target_span % 2 == 0
            ):
                raise ValueError("target_span must be an odd positive integer")
            self._target_span = int(target_span)
            target_michelogram = Michelogram(
                num_rings=lor_descriptor.scanner.num_rings,
                max_ring_difference=lor_descriptor.max_ring_difference,
                span=self._target_span,
                segment_order=target_segment_order,
            )

        if lor_descriptor.michelogram.parent_plane_indices is not None:
            target_michelogram = self._restrict_target(
                lor_descriptor.michelogram, target_michelogram
            )

        self._out_lor_descriptor = RegularPolygonPETLORDescriptor(
            scanner=lor_descriptor.scanner,
            michelogram=target_michelogram,
            radial_trim=lor_descriptor.radial_trim,
            sinogram_order=lor_descriptor.sinogram_order,
            zig_zag_order=lor_descriptor.zig_zag_order,
            view_direction=lor_descriptor.view_direction,
            radial_direction=lor_descriptor.radial_direction,
            lor_endpoint_order=lor_descriptor.lor_endpoint_order,
            view0_shift=lor_descriptor.view0_shift,
        )

        self._build_index_maps(target_michelogram)

        # in/out shapes honour sinogram_order's plane_axis_num and optional TOF.
        spatial_in = tuple(lor_descriptor.spatial_sinogram_shape)
        spatial_out = tuple(self._out_lor_descriptor.spatial_sinogram_shape)
        if num_tof_bins is None:
            self._in_shape = spatial_in
            self._out_shape = spatial_out
        else:
            self._in_shape = spatial_in + (int(num_tof_bins),)
            self._out_shape = spatial_out + (int(num_tof_bins),)

    @staticmethod
    def _restrict_target(src: Michelogram, target: Michelogram) -> Michelogram:
        """Restrict the target to the segments that a segment-restricted span-1
        input fills.

        Every kept target plane must receive *all* of its span-1 ring pairs --
        otherwise the compressed sinogram would not match a projector built
        on :attr:`out_lor_descriptor` (planes without data, or planes holding
        only part of their ring pairs).  A ``ValueError`` names the span-1
        segments to select instead.
        """
        full_src = Michelogram(
            src.num_rings,
            src.max_ring_difference,
            span=1,
            segment_order=src.segment_order,
        )
        _, _, _, mult = src.compression_index_maps_to(target)
        target_full, _, _, mult_full = full_src.compression_index_maps_to(target)
        seg = np.asarray(target.plane_segment)
        touched = np.unique(seg[mult > 0])
        in_touched = np.isin(seg, touched)
        if np.any(mult[in_touched] != mult_full[in_touched]):
            needed = np.unique(
                np.asarray(full_src.plane_segment)[np.isin(seg[target_full], touched)]
            )
            have = np.unique(np.asarray(src.plane_segment))
            raise ValueError(
                f"the segment-restricted input (span-1 segments {have.tolist()}) "
                f"fills the target segments {touched.tolist()} only partially; "
                f"select the span-1 segments {needed.tolist()} (whole target "
                "segments) instead"
            )
        return target.select_segments([int(t) for t in touched])

    def _build_index_maps(self, target_michelogram: Michelogram) -> None:
        """Build the gather/scatter index structures from the Michelogram.

        All the combinatorial work -- segment assignment, ring-pair grouping,
        STIR-standard plane ordering, padded index construction -- lives on
        :class:`Michelogram`.  This method just converts those numpy arrays
        to the descriptor's ``xp`` and ``dev`` and stores them.

        ``target_michelogram`` is the pre-built target Michelogram already
        used to construct the companion span-N descriptor, reused here so
        the layout is built only once per operator.

        Stores on ``self``:

        * ``_target_for_p1`` : shape ``(num_planes_1,)``, the output plane
          index for every input plane.  Used by :meth:`_adjoint`.
        * ``_idx2d_flat``    : shape ``(num_planes_n * max_mult,)``, flattened
          gather index.  ``xp.take(x, _idx2d_flat, axis=plane_axis)`` followed
          by a reshape gives ``(num_planes_n, max_mult)`` along the plane axis.
        * ``_mask2d``        : shape ``(num_planes_n, max_mult)``, ``1.0`` for
          valid entries and ``0.0`` for right-padding.  Used to zero-out
          padding contributions in :meth:`_apply`.
        * ``_multiplicity``  : shape ``(num_planes_n,)``, multiplicity of each
          output plane.
        * ``_max_mult``      : the largest plane multiplicity.

        Because the companion span-N descriptor is built from the same
        Michelogram instance, its plane ordering and per-plane multiplicity
        agree with this operator's by construction; no cross-check is needed.
        """
        target_for_p1, idx2d, mask2d, multiplicity = (
            self._lor_descriptor.michelogram.compression_index_maps_to(
                target_michelogram
            )
        )

        num_planes_n = int(multiplicity.shape[0])
        max_mult = int(idx2d.shape[1]) if num_planes_n > 0 else 0

        xp = self._xp
        dev = self._dev

        self._num_planes_1 = int(target_for_p1.shape[0])
        self._num_planes_n = num_planes_n
        self._max_mult = max_mult
        nz = multiplicity[multiplicity > 0]
        self._min_mult = int(nz.min()) if nz.size > 0 else 0
        self._target_for_p1 = xp.asarray(target_for_p1, device=dev)
        # store flat indices because the array API standard only requires
        # 1-D indices for xp.take (multi-dim take is not portable).
        self._idx2d_flat = xp.asarray(idx2d.reshape(-1), device=dev)
        self._mask2d = xp.asarray(mask2d, device=dev)
        self._multiplicity = xp.asarray(multiplicity, device=dev)

        # Pre-computed reciprocals used by mode="average".  Stored as
        # multiplications instead of divisions inside the hot path.
        mult_f = multiplicity.astype(np.float32)
        inv_multiplicity = np.where(
            mult_f > 0, 1.0 / np.maximum(mult_f, 1.0), 0.0
        ).astype(np.float32)
        self._inv_multiplicity = xp.asarray(inv_multiplicity, device=dev)
        # inv-multiplicity broadcast onto the input-plane axis (one entry per
        # input plane, equal to 1/m_{tau(p1)}).  Used by the average-mode
        # adjoint.
        inv_multiplicity_at_target = inv_multiplicity[target_for_p1]
        self._inv_multiplicity_at_target = xp.asarray(
            inv_multiplicity_at_target, device=dev
        )

    # ------------------------------------------------------------------
    # LinearOperator interface
    # ------------------------------------------------------------------

    @property
    def xp(self) -> ModuleType:
        """array module of the operator"""
        return self._xp

    @property
    def dev(self):
        """device of the operator's arrays (``array_api_compat.device``)"""
        return self._dev

    @property
    def in_shape(self) -> tuple[int, ...]:
        """Spatial sinogram shape of the span-1 input, optionally with a trailing TOF axis."""
        return self._in_shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """Spatial sinogram shape of the compressed output, optionally with a trailing TOF axis."""
        return self._out_shape

    def _apply(self, x: Array) -> Array:
        """Compress along the plane axis.

        For ``mode="sum"``: ``y_n = sum_{p1 in group(n)} x_{p1}``.
        For ``mode="average"``: divide the sum by the per-plane multiplicity.
        """
        xp = self._xp
        ax = self._plane_axis

        # gather all contributing input planes per output plane.  After the
        # 1-D take we still have x.ndim axes, with the plane axis enlarged to
        # num_planes_n * max_mult; the reshape then splits that into
        # (num_planes_n, max_mult).
        gathered = xp.take(x, self._idx2d_flat, axis=ax)

        new_shape = list(x.shape)
        new_shape[ax] = self._num_planes_n
        new_shape.insert(ax + 1, self._max_mult)
        gathered = xp.reshape(gathered, tuple(new_shape))

        # Broadcast the (num_planes_n, max_mult) mask across all other axes.
        mask_shape = [1] * gathered.ndim
        mask_shape[ax] = self._num_planes_n
        mask_shape[ax + 1] = self._max_mult
        gathered = gathered * xp.reshape(self._mask2d, tuple(mask_shape))

        # Sum over the multiplicity axis (at ax + 1).
        result = xp.sum(gathered, axis=ax + 1)

        if self._mode == "average":
            # Divide every output plane by its multiplicity m_n.
            inv_shape = [1] * result.ndim
            inv_shape[ax] = self._num_planes_n
            result = result * xp.reshape(self._inv_multiplicity, tuple(inv_shape))

        return result

    def _adjoint(self, y: Array) -> Array:
        """Expand the compressed sinogram back along the plane axis.

        For ``mode="sum"``: ``x_{p1} = y_{tau(p1)}`` -- each input plane gets
        the value of its target output plane.
        For ``mode="average"``: the broadcast value is additionally divided
        by the multiplicity of the target output plane.
        """
        xp = self._xp
        ax = self._plane_axis
        result = xp.take(y, self._target_for_p1, axis=ax)

        if self._mode == "average":
            # Divide every input plane by m_{tau(p1)}.
            inv_shape = [1] * result.ndim
            inv_shape[ax] = self._num_planes_1
            result = result * xp.reshape(
                self._inv_multiplicity_at_target, tuple(inv_shape)
            )

        return result

    def norm(
        self,
        xp: ModuleType,
        dev: str,
        num_iter: int = 30,
        iscomplex: bool = False,
        verbose: bool = False,
    ) -> float:
        """Operator 2-norm in closed form.

        Because each input plane belongs to exactly one output plane,

        * ``mode="sum"``:    :math:`G G^T = \\operatorname{diag}(m_n)`
          and therefore :math:`\\|G\\|_2 = \\sqrt{\\max_n m_n}`.
        * ``mode="average"``: :math:`G_{\\rm avg} G_{\\rm avg}^T
          = \\operatorname{diag}(1/m_n)`
          and therefore :math:`\\|G_{\\rm avg}\\|_2 = 1 / \\sqrt{\\min_n m_n}`.

        Both norms are independent of TOF, ``xp``, and ``dev``; the inherited
        signature is retained for compatibility with
        :class:`LinearOperator.norm` but its arguments (``xp``, ``dev``,
        ``num_iter``, ``iscomplex``, ``verbose``) are ignored.
        """
        if self._mode == "sum":
            return float(np.sqrt(self._max_mult))
        # mode == "average"
        return float(1.0 / np.sqrt(self._min_mult))

    # ------------------------------------------------------------------
    # Public read-only properties
    # ------------------------------------------------------------------

    @property
    def lor_descriptor(self) -> RegularPolygonPETLORDescriptor:
        """The input (span-1) LOR descriptor."""
        return self._lor_descriptor

    @property
    def out_lor_descriptor(self) -> RegularPolygonPETLORDescriptor:
        """Auto-built companion descriptor whose plane ordering matches this
        operator's output."""
        return self._out_lor_descriptor

    @property
    def target_span(self) -> int | None:
        """Target span (odd, >= 1), or ``None`` for a GE-layout target."""
        return self._target_span

    @property
    def target_layout(self) -> MichelogramLayout:
        """Axial layout of the output sinogram (``STANDARD`` or ``GE``)."""
        return self._target_layout

    @property
    def mode(self) -> str:
        """Reduction mode, either ``"sum"`` or ``"average"``."""
        return self._mode

    @property
    def num_tof_bins(self) -> int | None:
        """Number of TOF bins, or ``None`` for a non-TOF operator."""
        return self._num_tof_bins

    @property
    def plane_multiplicity(self) -> Array:
        """Number of span-1 planes that collapse into each output plane.

        Shape ``(num_planes_n,)``.  Equals the diagonal of
        :math:`G G^T`.
        """
        return self._multiplicity

    @property
    def target_plane_for_input_plane(self) -> Array:
        """Output plane index for each span-1 input plane.

        Shape ``(num_planes_1,)``.  Useful for the closed-form check
        :math:`(G^T G\\,\\mathbf{1})_{p_1} = m_{\\,\\tau(p_1)}`.
        """
        return self._target_for_p1

    @property
    def max_plane_multiplicity(self) -> int:
        """Largest plane multiplicity (:math:`\\|G\\|_2^2`)."""
        return self._max_mult

    @property
    def num_planes_in(self) -> int:
        """Number of span-1 input planes."""
        return self._num_planes_1

    @property
    def num_planes_out(self) -> int:
        """Number of span-:math:`S` output planes."""
        return self._num_planes_n

    def __str__(self) -> str:
        tof_str = (
            f", {self._num_tof_bins} TOF bins" if self._num_tof_bins is not None else ""
        )
        return (
            f"{self.__class__.__name__}("
            f"target_span={self._target_span}, mode={self._mode!r}, "
            f"num_planes: {self._num_planes_1} -> {self._num_planes_n}, "
            f"max_multiplicity={self._max_mult}{tof_str})"
        )


def _is_int(value) -> bool:
    """True for Python and numpy integers (not for bool)"""
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _int_arg(value):
    """``value`` as Python int if it is a (numpy) integer, else unchanged"""
    return int(value) if _is_int(value) else value


def _grouped_gather_index(
    target: np.ndarray, n_out: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build a padded gather index from a many-to-one ``target`` map.

    Parameters
    ----------
    target : np.ndarray, shape (n_in,), int
        For every input bin, the output bin index it maps to, or ``-1`` if the
        input bin does not map into the output sinogram.
    n_out : int
        number of output bins.

    Returns
    -------
    idx2d : (n_out, max_mult) int64
        Padded input indices contributing to each output bin (right-padded with
        ``0``; padding is masked out by ``mask2d``).
    mask2d : (n_out, max_mult) float32
        ``1.0`` for valid entries, ``0.0`` for padding.
    multiplicity : (n_out,) int64
        number of input bins mapped to each output bin.
    max_mult : int
        the largest multiplicity (>= 1).
    """
    target = np.asarray(target).astype(np.int64)
    valid = target >= 0
    multiplicity = np.bincount(target[valid], minlength=n_out).astype(np.int64)
    # defensive only: the callers always pass targets < n_out, so this never
    # triggers; kept as a guard against a future stray out-of-range target.
    if multiplicity.shape[0] > n_out:  # pragma: no cover
        multiplicity = multiplicity[:n_out]
    max_mult = max(int(multiplicity.max()) if multiplicity.size else 0, 1)

    idx2d = np.zeros((n_out, max_mult), dtype=np.int64)
    mask2d = np.zeros((n_out, max_mult), dtype=np.float32)

    in_idx = np.nonzero(valid)[0]
    tgt = target[in_idx]
    order = np.argsort(tgt, kind="stable")
    in_sorted = in_idx[order]
    tgt_sorted = tgt[order]
    offsets = np.zeros(n_out, dtype=np.int64)
    if n_out > 1:
        offsets[1:] = np.cumsum(multiplicity)[:-1]
    slot = np.arange(in_sorted.shape[0], dtype=np.int64) - offsets[tgt_sorted]
    idx2d[tgt_sorted, slot] = in_sorted
    mask2d[tgt_sorted, slot] = 1.0
    return idx2d, mask2d, multiplicity, max_mult


def _masked_gather_sum(xp, arr, idx_flat, mask2d, n_out, max_mult, axis):
    """``sum_{j in group(n)} arr[..., j, ...]`` along ``axis`` via a 1-D take.

    ``idx_flat`` has shape ``(n_out * max_mult,)``; ``mask2d`` has shape
    ``(n_out, max_mult)`` and zeroes out right-padding.
    """
    gathered = xp.take(arr, idx_flat, axis=axis)
    new_shape = list(arr.shape)
    new_shape[axis] = n_out
    new_shape.insert(axis + 1, max_mult)
    gathered = xp.reshape(gathered, tuple(new_shape))
    mshape = [1] * gathered.ndim
    mshape[axis] = n_out
    mshape[axis + 1] = max_mult
    gathered = gathered * xp.reshape(mask2d, tuple(mshape))
    return xp.sum(gathered, axis=axis + 1)


def _scatter(xp, arr, target_clamped, valid_mask, axis):
    """``arr[..., target[k], ...]`` along ``axis`` (the transpose of a gather).

    ``target_clamped`` is the per-output index (with ``-1`` replaced by ``0``);
    ``valid_mask`` zeroes out entries whose original target was ``-1``.
    """
    out = xp.take(arr, target_clamped, axis=axis)
    vshape = [1] * out.ndim
    vshape[axis] = target_clamped.shape[0]
    return out * xp.reshape(valid_mask, tuple(vshape))


class SinogramSegmentSelectionOperator(LinearOperator):
    r"""Select a subset of Michelogram segments from a sinogram.

    Given a (full) :class:`RegularPolygonPETLORDescriptor` and a list of
    ``segments`` to keep, this operator

    * builds a companion :attr:`restricted_lor_descriptor` -- identical to the
      input descriptor but with the segment-restricted Michelogram
      (:meth:`Michelogram.select_segments`) -- which you use to build the
      projector that produces/consumes the *restricted* sinogram directly;
    * as a :class:`.LinearOperator`, **forward**-gathers the selected planes of
      a full sinogram into the restricted one, and its **adjoint** scatters a
      restricted sinogram back into a zero-filled full sinogram.

    The mapping only touches the plane axis (``lor_descriptor.plane_axis_num``),
    so both non-TOF ``(..., plane, ...)`` and TOF
    ``(..., plane, ..., tof)`` sinograms are supported (pass ``num_tof_bins``).
    Because it is a pure plane selection (each kept plane maps to exactly one
    distinct output plane), forward and adjoint are exact transposes and
    :math:`\|G\|_2 = 1`.

    Parameters
    ----------
    lor_descriptor : RegularPolygonPETLORDescriptor
        the full LOR descriptor whose sinogram is the operator input.
    segments : Sequence[int]
        signed segment numbers to keep (order/duplicates ignored; ordering of
        the restricted planes follows the michelogram's ``segment_order``).
    num_tof_bins : int, optional
        if given, the sinograms carry a trailing TOF axis of this length;
        ``None`` (default) for non-TOF sinograms.

    Example
    -------
    >>> import array_api_compat.numpy as xp
    >>> import parallelproj.pet_scanners as pps
    >>> import parallelproj.pet_lors as ppl
    >>> scanner = pps.RegularPolygonPETScannerGeometry(
    ...     xp, "cpu", radius=65.0, num_sides=4, num_lor_endpoints_per_side=2,
    ...     lor_spacing=4.0, ring_positions=xp.asarray([0.0, 1.0, 2.0]),
    ...     symmetry_axis=2)
    >>> full = ppl.RegularPolygonPETLORDescriptor(
    ...     scanner, ppl.Michelogram(scanner.num_rings, 2, span=1))
    >>> sel = ppl.SinogramSegmentSelectionOperator(full, segments=[0, -1, 1])
    >>> sel.restricted_lor_descriptor.num_planes <= full.num_planes
    True
    """

    def __init__(
        self,
        lor_descriptor: RegularPolygonPETLORDescriptor,
        segments: Sequence[int],
        num_tof_bins: int | None = None,
    ) -> None:
        if not isinstance(lor_descriptor, RegularPolygonPETLORDescriptor):
            raise TypeError("lor_descriptor must be a RegularPolygonPETLORDescriptor")
        num_tof_bins = _int_arg(num_tof_bins)
        if num_tof_bins is not None and (
            not _is_int(num_tof_bins) or num_tof_bins < 1
        ):
            raise ValueError("num_tof_bins must be a positive integer or None")

        super().__init__()

        self._lor_descriptor = lor_descriptor
        self._num_tof_bins = num_tof_bins
        self._xp = lor_descriptor.xp
        self._dev = lor_descriptor.dev
        self._plane_axis = lor_descriptor.plane_axis_num

        # ``select_segments`` validates ``segments`` (TypeError / ValueError).
        restricted_michelogram = lor_descriptor.michelogram.select_segments(segments)

        self._restricted_lor_descriptor = RegularPolygonPETLORDescriptor(
            scanner=lor_descriptor.scanner,
            michelogram=restricted_michelogram,
            radial_trim=lor_descriptor.radial_trim,
            sinogram_order=lor_descriptor.sinogram_order,
            zig_zag_order=lor_descriptor.zig_zag_order,
            view_direction=lor_descriptor.view_direction,
            radial_direction=lor_descriptor.radial_direction,
            lor_endpoint_order=lor_descriptor.lor_endpoint_order,
            view0_shift=lor_descriptor.view0_shift,
        )

        # effective segments, in the michelogram's segment_order
        seg_np = np.asarray(to_numpy_array(restricted_michelogram.plane_segment))
        _, first = np.unique(seg_np, return_index=True)
        self._segments: tuple[int, ...] = tuple(
            int(s) for s in seg_np[np.sort(first)]
        )

        # gather / scatter index structures (plane axis only)
        parent = np.asarray(restricted_michelogram.parent_plane_indices, dtype=np.int64)
        num_full = int(lor_descriptor.num_planes)
        num_sel = int(parent.shape[0])
        self._num_planes_in = num_full
        self._num_planes_out = num_sel

        # forward gather: restricted_plane k <- full_plane parent[k]
        # adjoint scatter: full_plane p <- restricted_plane src[p] iff kept
        src = np.zeros(num_full, dtype=np.int64)
        keep = np.zeros(num_full, dtype=np.float32)
        src[parent] = np.arange(num_sel, dtype=np.int64)
        keep[parent] = 1.0

        xp = self._xp
        dev = self._dev
        self._gather_idx = xp.asarray(parent, device=dev)
        self._scatter_src = xp.asarray(src, device=dev)
        self._keep_mask = xp.asarray(keep, device=dev)

        # in/out shapes honour sinogram_order's plane_axis_num and optional TOF.
        spatial_in = tuple(lor_descriptor.spatial_sinogram_shape)
        spatial_out = tuple(self._restricted_lor_descriptor.spatial_sinogram_shape)
        if num_tof_bins is None:
            self._in_shape = spatial_in
            self._out_shape = spatial_out
        else:
            self._in_shape = spatial_in + (int(num_tof_bins),)
            self._out_shape = spatial_out + (int(num_tof_bins),)

    # ------------------------------------------------------------------
    # LinearOperator interface
    # ------------------------------------------------------------------

    @property
    def xp(self) -> ModuleType:
        """array module of the operator"""
        return self._xp

    @property
    def dev(self):
        """device of the operator's arrays (``array_api_compat.device``)"""
        return self._dev

    @property
    def in_shape(self) -> tuple[int, ...]:
        """Spatial sinogram shape of the full input, optionally with a trailing TOF axis."""
        return self._in_shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """Spatial sinogram shape of the segment-restricted output, optionally with a trailing TOF axis."""
        return self._out_shape

    def _apply(self, x: Array) -> Array:
        """Gather the selected planes: ``y_k = x_{parent(k)}``."""
        return self._xp.take(x, self._gather_idx, axis=self._plane_axis)

    def _adjoint(self, y: Array) -> Array:
        """Scatter back into a zero-filled full sinogram.

        ``x_p = y_{src(p)}`` for kept planes and ``0`` otherwise.  Implemented
        as a (portable) 1-D gather followed by masking of the non-selected
        planes -- the exact transpose of :meth:`_apply`.
        """
        xp = self._xp
        ax = self._plane_axis
        gathered = xp.take(y, self._scatter_src, axis=ax)
        mask_shape = [1] * gathered.ndim
        mask_shape[ax] = self._num_planes_in
        return gathered * xp.reshape(self._keep_mask, tuple(mask_shape))

    def norm(
        self,
        xp: ModuleType,
        dev: str,
        num_iter: int = 30,
        iscomplex: bool = False,
        verbose: bool = False,
    ) -> float:
        r"""Operator 2-norm in closed form.

        Each kept plane maps to exactly one distinct output plane, so the rows
        of the selection matrix are orthonormal, :math:`G G^T = I` and
        :math:`\|G\|_2 = 1`.  The inherited signature is kept for API
        compatibility; its arguments are ignored.
        """
        return 1.0

    # ------------------------------------------------------------------
    # Public read-only properties
    # ------------------------------------------------------------------

    @property
    def lor_descriptor(self) -> RegularPolygonPETLORDescriptor:
        """The full (input) LOR descriptor."""
        return self._lor_descriptor

    @property
    def restricted_lor_descriptor(self) -> RegularPolygonPETLORDescriptor:
        """Companion descriptor with the segment-restricted Michelogram; use it
        to build the projector for the restricted sinogram."""
        return self._restricted_lor_descriptor

    @property
    def segments(self) -> tuple[int, ...]:
        """Kept segments, in the michelogram's ``segment_order``."""
        return self._segments

    @property
    def num_tof_bins(self) -> int | None:
        """Number of TOF bins, or ``None`` for non-TOF sinograms."""
        return self._num_tof_bins

    @property
    def num_planes_in(self) -> int:
        """Number of planes in the full input sinogram."""
        return self._num_planes_in

    @property
    def num_planes_out(self) -> int:
        """Number of planes in the segment-restricted output sinogram."""
        return self._num_planes_out

    def __str__(self) -> str:
        tof_str = (
            f", {self._num_tof_bins} TOF bins" if self._num_tof_bins is not None else ""
        )
        return (
            f"{self.__class__.__name__}("
            f"segments={list(self._segments)}, "
            f"num_planes: {self._num_planes_in} -> {self._num_planes_out}{tof_str})"
        )


class SinogramResolutionOperator(LinearOperator):
    r"""Sinogram-based (projection-space) resolution model with shift-variant kernels.

    Blurs a sinogram along the **radial** axis and/or along the **planes** of
    every segment (axial axis), with kernels that may vary with the position:

    .. math::

        y_{v, r, p} \;=\; \sum_{r'} \sum_{p'}
            K^{\mathrm{rad}}_{g(p)}[r, r'] \; K^{\mathrm{ax}}_{g(p)}[p, p'] \;
            x_{v, r', p'}\,,

    where :math:`g(p)` is the *plane group* (segment) of plane :math:`p`;
    :math:`p'` runs over the planes of the same group only, so planes of
    different segments are never mixed.  The radial kernel is either the
    same for all planes (``radial_kernel``) or one per plane group
    (``radial_kernels``).  The same radial kernel is used for all views
    (rotational symmetry), the view axis is not blurred, and TOF
    sinograms get the same spatial kernels in every TOF bin.  Together with
    an image-based model :math:`R_{\mathrm{img}}`, the forward model reads
    :math:`A = M \, R_{\mathrm{sino}} \, P \, R_{\mathrm{img}}`
    (:math:`M`: multiplicative corrections, :math:`P`: projector).

    The kernels are given as dense matrices (``kernel[out, in]``):
    column :math:`r'` of :math:`K^{\mathrm{rad}}` is the response in the
    sinogram to a single radial bin :math:`r'`.  Any (asymmetric,
    shift-variant) kernel can be described this way, e.g. the parallax / depth
    of interaction blurring that grows towards the edge of the field of view.
    By convention the columns sum to one (the model preserves counts); columns
    near the edges of the radial range may sum to less than one if part of the
    response falls outside the sinogram.  The operator does not normalise the
    kernels.  The adjoint applies the transposed matrices, so it is exact.

    With a Joseph projector and voxels that are small compared to the radial
    bin width, the projection alone can show sampling artefacts that a
    sinogram model does not remove.  It can then help to combine a narrow,
    shift-invariant image-based Gaussian :math:`R_{\mathrm{img}}` (e.g.
    :class:`.GaussianFilterOperator`) with the shift-variant sinogram model.
    The image-based Gaussian then adds to the total resolution: a kernel
    derived for the total sinogram response (e.g. a measured or simulated
    one) should account for its width (for Gaussians, the variances add).

    The radial kernels act within a view.  Depth-of-interaction blurring in a
    sinogram without view mashing also moves counts to the neighbouring views:
    moving one LOR endpoint by one crystal changes the view in about half of
    the cases (interleaved sinogram).  This model approximates such counts as
    staying in the original view, whose angle differs by only a few
    :math:`\pi / n_\mathrm{views}`.

    For scanners with a long axial field of view, the radial response depends
    on the polar angle of the LORs: the acollinearity blurring grows with the
    length of the LOR, and oblique photons interact closer to the crystal
    face (less parallax).  ``radial_kernels`` gives every plane group
    (segment) its own radial kernel.  In such scanners, the axial blurring of
    oblique LORs (depth of interaction times the tangent of the polar angle,
    at each LOR end) also moves counts to planes of *other* segments.  This
    is not modelled by the axial kernels, which act within a plane group.

    Parameters
    ----------
    lor_descriptor : RegularPolygonPETLORDescriptor or TabulatedSinogramLORDescriptor
        descriptor of the sinogram (axis order, shape and, for a regular-polygon
        descriptor, the segments of the planes).
    radial_kernel : Array or None, optional
        radial kernel matrix, shape ``(num_rad, num_rad)``, the same for all
        views and planes.  ``None``: no radial blurring (or ``radial_kernels``).
    radial_kernels : Sequence[Array | None] or None, optional
        one radial kernel matrix per plane group, shape ``(num_rad, num_rad)``;
        ``None`` for a group means no radial blurring in that group.  Not
        together with ``radial_kernel``.
    axial_kernels : Sequence[Array | None] or None, optional
        one axial kernel matrix per plane group, shape
        ``(num_planes_in_group, num_planes_in_group)``; ``None`` for a group
        means no axial blurring in that group.  ``None``: no axial blurring.
    plane_groups : Sequence[slice] or None, optional
        the planes of every group, as contiguous slices along the plane axis that
        cover all planes in order (e.g. ``segment_planes`` of
        :func:`parallelproj.io.interfile.read_projdata`).  ``None``: the
        segments of a :class:`RegularPolygonPETLORDescriptor`
        (:attr:`plane_groups_from_segments`).  Only used with ``axial_kernels``
        or ``radial_kernels``.
    views : Array or None, optional
        the views of the sinogram the operator acts on (e.g. a subset, as
        ``views`` of :class:`.RegularPolygonPETProjector`), by default all
        views.
    num_tof_bins : int or None, optional
        number of TOF bins (trailing TOF axis), ``None`` (default) for non-TOF
        sinograms.

    Example
    -------
    A shift-invariant radial Gaussian (sigma = 1 radial bin) for a small scanner:

    >>> import numpy as np
    >>> import array_api_compat.numpy as xp
    >>> import parallelproj.pet_scanners as pps
    >>> import parallelproj.pet_lors as ppl
    >>> scanner = pps.RegularPolygonPETScannerGeometry(
    ...     xp, "cpu", radius=65.0, num_sides=12, num_lor_endpoints_per_side=8,
    ...     lor_spacing=4.0, ring_positions=xp.asarray([0.0, 4.0, 8.0]),
    ...     symmetry_axis=2)
    >>> desc = ppl.RegularPolygonPETLORDescriptor(
    ...     scanner, ppl.Michelogram(scanner.num_rings, 1, span=1))
    >>> r = np.arange(desc.num_rad)
    >>> k = np.exp(-0.5 * (r[:, None] - r[None, :]) ** 2)
    >>> k /= k.sum(axis=0, keepdims=True)
    >>> res = ppl.SinogramResolutionOperator(desc, radial_kernel=xp.asarray(k))
    >>> res.in_shape == res.out_shape == desc.spatial_sinogram_shape
    True
    """

    def __init__(
        self,
        lor_descriptor: "RegularPolygonPETLORDescriptor | TabulatedSinogramLORDescriptor",
        radial_kernel: Array | None = None,
        axial_kernels: Sequence[Array | None] | None = None,
        plane_groups: Sequence[slice] | None = None,
        views: Array | None = None,
        num_tof_bins: int | None = None,
        radial_kernels: Sequence[Array | None] | None = None,
    ) -> None:
        if not isinstance(lor_descriptor, _SinogramLayoutMixin):
            raise TypeError(
                "lor_descriptor must be a sinogram LOR descriptor "
                "(RegularPolygonPETLORDescriptor or TabulatedSinogramLORDescriptor)"
            )
        num_tof_bins = _int_arg(num_tof_bins)
        if num_tof_bins is not None and (
            not _is_int(num_tof_bins) or num_tof_bins < 1
        ):
            raise ValueError("num_tof_bins must be a positive integer or None")

        super().__init__()

        xp = lor_descriptor.xp
        dev = lor_descriptor.dev
        self._lor_descriptor = lor_descriptor
        self._xp = xp
        self._dev = dev
        self._num_tof_bins = num_tof_bins
        self._view_axis = lor_descriptor.view_axis_num
        self._rad_axis = lor_descriptor.radial_axis_num
        self._plane_axis = lor_descriptor.plane_axis_num
        num_views = int(lor_descriptor.num_views)
        num_rad = int(lor_descriptor.num_rad)
        num_planes = int(lor_descriptor.num_planes)

        # ---- views ------------------------------------------------------
        if views is None:
            views_np = np.arange(num_views, dtype=np.int64)
        else:
            views_np = np.asarray(to_numpy_array(views)).astype(np.int64).ravel()
            if views_np.size == 0 or views_np.min() < 0 or views_np.max() >= num_views:
                raise ValueError(f"views must be non-empty and in [0, {num_views})")
        self._views = xp.asarray(views_np, device=dev)

        # ---- radial kernel (all planes) --------------------------------
        if radial_kernel is not None and radial_kernels is not None:
            raise ValueError("give radial_kernel or radial_kernels, not both")
        self._radial_kernel = None
        if radial_kernel is not None:
            self._radial_kernel = self._check_kernel(
                radial_kernel, num_rad, "radial_kernel"
            )
            # contiguous transpose for the adjoint (a transposed view in a
            # batched matmul is much slower with torch on GPUs)
            self._radial_kernel_t = self._transposed(self._radial_kernel)

        # ---- plane groups -------------------------------------------------
        self._plane_groups = None
        if axial_kernels is not None or radial_kernels is not None:
            if plane_groups is None:
                plane_groups = self.plane_groups_from_segments(lor_descriptor)
            groups = [slice(*g.indices(num_planes)) for g in plane_groups]
            pos = 0
            for g in groups:
                if g.step != 1 or g.start != pos or g.stop <= g.start:
                    raise ValueError(
                        "plane_groups must be contiguous, non-empty slices that "
                        "cover all planes in order"
                    )
                pos = g.stop
            if pos != num_planes:
                raise ValueError(
                    f"plane_groups cover {pos} planes, the descriptor has {num_planes}"
                )
            self._plane_groups = groups
        elif plane_groups is not None:
            raise ValueError(
                "plane_groups given without axial_kernels or radial_kernels"
            )

        # ---- radial kernels per plane group ---------------------------------
        self._radial_kernels = None
        if radial_kernels is not None:
            if len(radial_kernels) != len(groups):
                raise ValueError(
                    f"one radial kernel (or None) per plane group needed: "
                    f"{len(groups)} groups, {len(radial_kernels)} kernels"
                )
            self._radial_kernels = [
                None
                if kg is None
                else self._check_kernel(
                    kg, num_rad, f"radial kernel of planes {g.start}:{g.stop}"
                )
                for g, kg in zip(groups, radial_kernels)
            ]
            self._radial_kernels_t = [
                self._transposed(kg) for kg in self._radial_kernels
            ]

        # ---- axial kernels per plane group -------------------------------
        self._axial_kernels = None
        if axial_kernels is not None:
            if len(axial_kernels) != len(groups):
                raise ValueError(
                    f"one axial kernel (or None) per plane group needed: "
                    f"{len(groups)} groups, {len(axial_kernels)} kernels"
                )
            self._axial_kernels = [
                None
                if kg is None
                else self._check_kernel(
                    kg, g.stop - g.start, f"axial kernel of planes {g.start}:{g.stop}"
                )
                for g, kg in zip(groups, axial_kernels)
            ]
            self._axial_kernels_t = [
                self._transposed(kg) for kg in self._axial_kernels
            ]

        shape = list(lor_descriptor.spatial_sinogram_shape)
        shape[self._view_axis] = int(views_np.size)
        if num_tof_bins is not None:
            shape.append(int(num_tof_bins))
        self._shape = tuple(shape)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def plane_groups_from_segments(
        lor_descriptor: "RegularPolygonPETLORDescriptor",
    ) -> list[slice]:
        """The planes of every segment of a regular-polygon descriptor, as
        contiguous slices in plane order."""
        if not hasattr(lor_descriptor, "plane_segment"):
            raise ValueError(
                "the descriptor has no segment information (plane_segment); "
                "pass plane_groups, e.g. segment_planes of interfile.read_projdata"
            )
        seg = np.asarray(to_numpy_array(lor_descriptor.plane_segment))
        starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
        stops = np.r_[starts[1:], seg.size]
        if np.unique(seg[starts]).size != starts.size:
            raise ValueError("the planes of a segment are not contiguous")
        return [slice(int(a), int(b)) for a, b in zip(starts, stops)]

    def _check_kernel(self, k, n: int, name: str) -> Array:
        k = self._xp.asarray(k, device=self._dev)
        if tuple(k.shape) != (n, n):
            raise ValueError(f"{name} must have shape ({n}, {n}), got {tuple(k.shape)}")
        return k

    def _transposed(self, k: Array | None) -> Array | None:
        if k is None:
            return None
        return self._c_order(self._xp, self._xp.matrix_transpose(k))

    @staticmethod
    def _c_order(xp, a: Array) -> Array:
        """C-ordered copy (flattening a non C-ordered array copies it in C order)"""
        return xp.reshape(xp.reshape(a, (-1,)), tuple(a.shape))

    @staticmethod
    def _contract(xp, x: Array, k: Array, axis: int) -> Array:
        """``y[..., i, ...] = sum_j k[i, j] x[..., j, ...]`` along ``axis``.

        ``x`` is viewed as ``(a, n, b)`` (``a``, ``b``: the sizes before and
        after ``axis``) without copying, the result is C-ordered (the
        projectors need C order):

        * ``b == 1``: one GEMM ``(a, n) @ k^T``
        * ``a > 1``, ``n >= 64`` and ``b < n`` (e.g. the radial axis before a
          short TOF axis): moving the short axis forward and one GEMM
          ``(a * b, n) @ k^T`` is much faster on GPUs than ``a`` small
          products ``k @ (n, b)`` (5x for TOF with 13 bins), despite the two
          copies
        * otherwise: one (batched) matmul ``k @ (a, n, b)``
        """
        if k.dtype != x.dtype:
            k = xp.astype(k, x.dtype)
        shape = tuple(x.shape)
        n = shape[axis]
        a = int(np.prod(shape[:axis], dtype=np.int64))
        b = int(np.prod(shape[axis + 1 :], dtype=np.int64))
        if b == 1:
            y = xp.matmul(xp.reshape(x, (a, n)), xp.matrix_transpose(k))
        elif a > 1 and n >= 64 and b < n:
            xt = xp.permute_dims(xp.reshape(x, (a, n, b)), (0, 2, 1))
            y = xp.matmul(xp.reshape(xt, (a * b, n)), xp.matrix_transpose(k))
            y = xp.permute_dims(xp.reshape(y, (a, b, n)), (0, 2, 1))
            y = xp.reshape(y, (-1,))  # copy in C order
        else:
            y = xp.matmul(k, xp.reshape(x, (a, n, b)))
        return xp.reshape(y, shape)

    def _radial(self, x: Array, transpose: bool) -> Array:
        k = self._radial_kernel_t if transpose else self._radial_kernel
        return self._contract(self._xp, x, k, self._rad_axis)

    def _per_group(self, x: Array, transpose: bool) -> Array:
        """radial (per group) and axial kernels of every plane group; radial
        first in the forward direction, axial first for the adjoint"""
        xp = self._xp
        ax = self._plane_axis
        ngroups = len(self._plane_groups)
        if self._radial_kernels is None:
            rad = [None] * ngroups
        else:
            rad = self._radial_kernels_t if transpose else self._radial_kernels
        if self._axial_kernels is None:
            axial = [None] * ngroups
        else:
            axial = self._axial_kernels_t if transpose else self._axial_kernels
        steps = [(rad, self._rad_axis), (axial, ax)]
        if transpose:
            steps = steps[::-1]
        parts = []
        for i, g in enumerate(self._plane_groups):
            xg = x[(slice(None),) * ax + (g, ...)]
            for kernels, axis in steps:
                if kernels[i] is not None:
                    xg = self._contract(xp, xg, kernels[i], axis)
            parts.append(xg)
        return xp.concat(parts, axis=ax)

    # ------------------------------------------------------------------
    # LinearOperator interface
    # ------------------------------------------------------------------

    @property
    def in_shape(self) -> tuple[int, ...]:
        """sinogram shape (with the operator's views and an optional trailing TOF axis)"""
        return self._shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """sinogram shape (same as :attr:`in_shape`)"""
        return self._shape

    def _apply(self, x: Array) -> Array:
        if self._radial_kernel is not None:
            x = self._radial(x, transpose=False)
        if self._plane_groups is not None:
            x = self._per_group(x, transpose=False)
        return x

    def _adjoint(self, y: Array) -> Array:
        if self._plane_groups is not None:
            y = self._per_group(y, transpose=True)
        if self._radial_kernel is not None:
            y = self._radial(y, transpose=True)
        return y

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------

    @property
    def xp(self) -> ModuleType:
        """array module"""
        return self._xp

    @property
    def dev(self):
        """device of the operator's arrays (``array_api_compat.device``)"""
        return self._dev

    @property
    def lor_descriptor(self):
        """the LOR descriptor of the sinogram"""
        return self._lor_descriptor

    @property
    def views(self) -> Array:
        """the views the operator acts on"""
        return self._views

    @property
    def radial_kernel(self) -> Array | None:
        """radial kernel, shape ``(num_rad, num_rad)``, or ``None``"""
        return self._radial_kernel

    @property
    def radial_kernels(self) -> list[Array | None] | None:
        """radial kernel of every plane group, or ``None``"""
        return self._radial_kernels

    @property
    def axial_kernels(self) -> list[Array | None] | None:
        """axial kernel of every plane group, or ``None``"""
        return self._axial_kernels

    @property
    def plane_groups(self) -> list[slice] | None:
        """the planes of every group (axial or radial kernels per group), or ``None``"""
        return self._plane_groups

    @property
    def num_tof_bins(self) -> int | None:
        """number of TOF bins, or ``None`` for non-TOF sinograms"""
        return self._num_tof_bins

    def __str__(self) -> str:
        parts = []
        if self._radial_kernel is not None:
            parts.append("radial kernel")
        if self._radial_kernels is not None:
            n = sum(k is not None for k in self._radial_kernels)
            parts.append(f"radial kernels in {n}/{len(self._radial_kernels)} plane groups")
        if self._axial_kernels is not None:
            n = sum(k is not None for k in self._axial_kernels)
            parts.append(f"axial kernels in {n}/{len(self._axial_kernels)} plane groups")
        tof = f", {self._num_tof_bins} TOF bins" if self._num_tof_bins else ""
        return f"{self.__class__.__name__}({', '.join(parts) or 'identity'}{tof}, shape {self._shape})"


class SinogramMashingOperator(LinearOperator):
    """Detector mashing for a span-1 regular-polygon PET sinogram.

    Groups neighbouring detectors into larger **virtual** detectors located at
    the *average* endpoint position, dramatically reducing the number of LORs.

    * ``transaxial_factor`` (:math:`N`) groups :math:`N` neighbouring crystals
      **within each polygon side**;
    * ``axial_factor`` (:math:`M`) groups :math:`M` neighbouring rings.

    Because within-side averaging of uniformly spaced crystals (and of ring
    positions) again yields a regular polygon, the mashed geometry is itself a
    :class:`.RegularPolygonPETScannerGeometry`, exposed as
    :attr:`coarse_scanner`, with a matching span-1
    :attr:`coarse_lor_descriptor`.  A standard
    :class:`.RegularPolygonPETProjector` built on the latter projects directly
    along the mashed LORs (the fast, approximate forward model), while this
    operator composed with the fine projector is the exact mashed model.

    The operator maps every fine sinogram bin to the coarse bin whose two
    virtual detectors contain the fine bin's two endpoints -- the coarse
    *plane* follows the orientation of that coarse LOR: if its start detector
    contains the fine LOR's end point (which happens for a few transaxial
    bins), the fine ring pair ``(s, e)`` goes to the coarse plane
    ``(e // M, s // M)`` and the TOF axis is reversed.  Then

    * ``mode="sum"`` (default) **sums** the contributing fine bins -- the
      natural reduction for counts-like data (emission, measured counts);
    * ``mode="average"`` takes their **mean** -- appropriate for
      multiplicative factors (attenuation, normalisation) and matching a single
      coarse-geometry projector.

    The adjoint scatters/broadcasts accordingly.  Each fine bin maps to exactly
    one coarse bin, so :math:`G G^T = \\operatorname{diag}(m_n)` and the
    closed-form 2-norms are :math:`\\|G_{\\rm sum}\\| = \\sqrt{\\max_n m_n}`,
    :math:`\\|G_{\\rm avg}\\| = 1/\\sqrt{\\min_n m_n}` with :math:`m_n` the
    per-coarse-bin multiplicity; :meth:`norm` returns these directly.

    Constraints: the input descriptor must have ``span == 1``, ``N`` must divide
    ``num_lor_endpoints_per_side`` and ``M`` must divide ``num_rings``.
    GE-layout sinograms are mashed by *composition*: convert GE -> span-1 with
    the average-mode adjoint of a span-1 <-> GE
    :class:`SinogramAxialCompressionOperator`, mash the span-1 sinogram with this
    operator, giving a pure span-1 coarse sinogram (see the detector-mashing
    example).

    Parameters
    ----------
    lor_descriptor : RegularPolygonPETLORDescriptor
        the fine (un-mashed) span-1 descriptor.
    transaxial_factor : int, optional
        number of neighbouring within-side crystals to mash (``N``), default 1.
    axial_factor : int, optional
        number of neighbouring rings to mash (``M``), default 1.
    mode : {"sum", "average"}, optional
        reduction mode, default ``"sum"``.
    coarse_radial_trim : int or None, optional
        radial trim of the coarse descriptor.  ``None`` (default) derives it
        automatically from the fine->coarse mapping so that every coarse radial
        bin with at least one non-degenerate fine contributor is kept (no
        trimming-induced count loss) while no empty peripheral coarse radial bins
        remain.  Pass an explicit non-negative integer to override this (a larger
        value trims additional radial bins and will discard the fine LORs that
        map into them).
    num_tof_bins : int or None, optional
        if given, the operator acts on a 4D TOF sinogram whose trailing axis is
        the TOF axis: TOF bin ``k`` of a fine LOR goes to TOF bin ``k`` of its
        coarse LOR, or to bin ``num_tof_bins - 1 - k`` if the coarse LOR runs
        the other way (see above).

    Notes
    -----
    TOF binning of the mashed LOR is approximate because the averaged endpoints
    define a slightly different LOR direction (and midpoint) than the
    individual fine LORs.

    The coarse descriptor inherits the fine descriptor's sinogram layout
    (axis order, zig-zag order, view and radial direction,
    ``lor_endpoint_order``) and the segment order of its Michelogram; its
    ``view0_shift`` is the coarse detector that contains the fine anchor
    crystal ``view0_shift``.  With ``transaxial_factor = axial_factor = 1``
    the operator is the identity.

    A segment-restricted input (:meth:`Michelogram.select_segments`) is not
    supported: mash the full sinogram first and select the segments of the
    coarse sinogram afterwards (:class:`SinogramSegmentSelectionOperator`).
    """

    def __init__(
        self,
        lor_descriptor: RegularPolygonPETLORDescriptor,
        transaxial_factor: int = 1,
        axial_factor: int = 1,
        mode: str = "sum",
        coarse_radial_trim: int | None = None,
        num_tof_bins: int | None = None,
    ) -> None:
        from .pet_scanners import RegularPolygonPETScannerGeometry

        if not isinstance(lor_descriptor, RegularPolygonPETLORDescriptor):
            raise TypeError("lor_descriptor must be a RegularPolygonPETLORDescriptor")
        if lor_descriptor.span != 1:
            raise ValueError(
                "input lor_descriptor must have span=1; GE-layout sinograms are "
                "mashed by composing a span-1 <-> GE SinogramAxialCompressionOperator "
                "with this operator (see the detector-mashing example)"
            )
        if lor_descriptor.michelogram.parent_plane_indices is not None:
            raise ValueError(
                "a segment-restricted lor_descriptor (Michelogram.select_segments) "
                "is not supported; mash the full sinogram first and select the "
                "segments of the coarse sinogram afterwards"
            )
        transaxial_factor = _int_arg(transaxial_factor)
        axial_factor = _int_arg(axial_factor)
        coarse_radial_trim = _int_arg(coarse_radial_trim)
        num_tof_bins = _int_arg(num_tof_bins)
        if not _is_int(transaxial_factor) or transaxial_factor < 1:
            raise ValueError("transaxial_factor must be a positive integer")
        if not _is_int(axial_factor) or axial_factor < 1:
            raise ValueError("axial_factor must be a positive integer")
        if mode not in ("sum", "average"):
            raise ValueError(f"mode must be 'sum' or 'average', got {mode!r}")
        auto_coarse_radial_trim = coarse_radial_trim is None
        if not auto_coarse_radial_trim and (
            not _is_int(coarse_radial_trim) or coarse_radial_trim < 0
        ):
            raise ValueError(
                "coarse_radial_trim must be a non-negative integer or None"
            )
        if num_tof_bins is not None and (
            not _is_int(num_tof_bins) or num_tof_bins < 1
        ):
            raise ValueError("num_tof_bins must be a positive integer or None")

        scanner = lor_descriptor.scanner
        per_side = scanner.num_lor_endpoints_per_side
        N = transaxial_factor
        M = axial_factor
        if per_side % N != 0:
            raise ValueError(
                f"transaxial_factor ({N}) must divide num_lor_endpoints_per_side "
                f"({per_side})"
            )
        if scanner.num_rings % M != 0:
            raise ValueError(
                f"axial_factor ({M}) must divide num_rings ({scanner.num_rings})"
            )
        if (scanner.num_sides * (per_side // N)) % 2 != 0:
            raise ValueError(
                f"transaxial_factor ({N}) leaves an odd number of coarse LOR "
                f"endpoints per ring ({scanner.num_sides * (per_side // N)}); the "
                "sinogram layout needs an even number"
            )

        super().__init__()

        self._lor_descriptor = lor_descriptor
        self._transaxial_factor = N
        self._axial_factor = M
        self._mode = mode
        self._num_tof_bins = num_tof_bins
        self._xp = lor_descriptor.xp
        self._dev = lor_descriptor.dev
        self._ra = lor_descriptor.radial_axis_num
        self._va = lor_descriptor.view_axis_num
        self._pa = lor_descriptor.plane_axis_num

        xp = self._xp
        dev = self._dev

        # ---- coarse scanner: within-side averaged endpoints -> regular polygon
        per_side_c = per_side // N
        nrings_c = scanner.num_rings // M
        fine_pos = np.asarray(
            to_numpy_array(scanner.lor_endpoint_positions), dtype=np.float64
        )
        coarse_pos = fine_pos.reshape(per_side_c, N).mean(axis=1)
        fine_rings = np.asarray(
            to_numpy_array(scanner.ring_positions), dtype=np.float64
        )
        coarse_rings = fine_rings.reshape(nrings_c, M).mean(axis=1)
        fine_phis = np.asarray(
            to_numpy_array(scanner.modules[0].phis), dtype=np.float64
        )

        self._coarse_scanner = RegularPolygonPETScannerGeometry(
            xp,
            dev,
            radius=scanner.radius,
            num_sides=scanner.num_sides,
            ring_positions=xp.asarray(coarse_rings, dtype=xp.float32, device=dev),
            symmetry_axis=scanner.symmetry_axis,
            phi0=scanner.phi0,
            lor_endpoint_positions=xp.asarray(coarse_pos, dtype=xp.float32, device=dev),
            phis=xp.asarray(fine_phis, dtype=xp.float32, device=dev),
            ring_endpoint_ordering=scanner.ring_endpoint_ordering,
        )

        # ---- coarse michelogram covering every mashed ring pair, then descriptor
        s_ring = np.asarray(to_numpy_array(lor_descriptor.start_plane_index)).astype(
            np.int64
        )
        e_ring = np.asarray(to_numpy_array(lor_descriptor.end_plane_index)).astype(
            np.int64
        )
        cs_ring = s_ring // M
        ce_ring = e_ring // M
        coarse_max_rd = int(np.max(np.abs(cs_ring - ce_ring))) if s_ring.size else 0
        coarse_max_rd = min(coarse_max_rd, nrings_c - 1)
        coarse_mich = Michelogram(
            nrings_c,
            coarse_max_rd,
            span=1,
            segment_order=lor_descriptor.michelogram.segment_order,
        )

        if auto_coarse_radial_trim:
            # Derive the coarse radial trim directly from the fine->coarse map:
            # trim exactly the outer coarse radial bins that would receive *no*
            # non-degenerate fine LOR.  This keeps every fine LOR that has a
            # distinct coarse counterpart (no trimming-induced loss) while leaving
            # no empty peripheral coarse radial bins.  (The only fine LORs still
            # dropped are the most tangential ones whose two endpoints collapse
            # into the *same* coarse virtual detector -- a self-pair with no
            # coarse LOR, which is geometrically unavoidable.)
            coarse_radial_trim = self._auto_coarse_radial_trim(
                lor_descriptor,
                self._coarse_scanner,
                coarse_mich,
                N,
                per_side,
                per_side_c,
            )
        self._coarse_lor_descriptor = RegularPolygonPETLORDescriptor(
            self._coarse_scanner,
            coarse_mich,
            radial_trim=coarse_radial_trim,
            **self._coarse_layout_kwargs(lor_descriptor, N, per_side, per_side_c),
        )
        cdesc = self._coarse_lor_descriptor

        self._R_f = lor_descriptor.num_rad
        self._V_f = lor_descriptor.num_views
        self._P_f = lor_descriptor.num_planes
        self._R_c = cdesc.num_rad
        self._V_c = cdesc.num_views
        self._P_c = cdesc.num_planes
        self._n_t_c = self._R_c * self._V_c

        self._build_index_maps(scanner, cdesc, N, M, per_side, per_side_c, nrings_c)

        spatial_in = tuple(lor_descriptor.spatial_sinogram_shape)
        spatial_out = tuple(cdesc.spatial_sinogram_shape)
        if num_tof_bins is None:
            self._in_shape = spatial_in
            self._out_shape = spatial_out
        else:
            self._in_shape = spatial_in + (int(num_tof_bins),)
            self._out_shape = spatial_out + (int(num_tof_bins),)

    @staticmethod
    def _coarse_layout_kwargs(ld, N, per_side, per_side_c) -> dict:
        """sinogram layout of the coarse descriptor: the fine descriptor's, with
        ``view0_shift`` mapped to the coarse crystal that contains the fine
        anchor crystal."""
        K_f = ld.scanner.num_lor_endpoints_per_ring
        m = ld.view0_shift % K_f
        return dict(
            sinogram_order=ld.sinogram_order,
            zig_zag_order=ld.zig_zag_order,
            view_direction=ld.view_direction,
            radial_direction=ld.radial_direction,
            lor_endpoint_order=ld.lor_endpoint_order,
            view0_shift=(m // per_side) * per_side_c + (m % per_side) // N,
        )

    @staticmethod
    def _auto_coarse_radial_trim(
        ld, coarse_scanner, coarse_mich, N, per_side, per_side_c
    ):
        """Largest symmetric coarse radial trim that keeps every coarse radial bin
        which receives at least one non-degenerate fine LOR.

        A ``radial_trim=0`` coarse descriptor is built to enumerate every coarse
        radial bin; each fine LOR is mapped to its coarse crystal pair (dropping
        degenerate self-pairs whose endpoints share a virtual detector) and hence
        to a coarse radial bin.  Returning ``min(r_min, (num_rad0-1) - r_max)``
        trims as many outer bins as possible without discarding any occupied bin.
        """
        cdesc0 = RegularPolygonPETLORDescriptor(
            coarse_scanner,
            coarse_mich,
            radial_trim=0,
            **SinogramMashingOperator._coarse_layout_kwargs(
                ld, N, per_side, per_side_c
            ),
        )
        K_c = coarse_scanner.num_lor_endpoints_per_ring
        V_c0 = cdesc0.num_views
        R_c0 = cdesc0.num_rad

        def coarse_in_ring(c):
            side = c // per_side
            pos = c % per_side
            return side * per_side_c + (pos // N)

        s_in = np.asarray(to_numpy_array(ld.start_in_ring_index)).astype(np.int64)
        e_in = np.asarray(to_numpy_array(ld.end_in_ring_index)).astype(np.int64)
        cs_in = coarse_in_ring(s_in)
        ce_in = coarse_in_ring(e_in)

        cstart = np.asarray(to_numpy_array(cdesc0.start_in_ring_index)).astype(np.int64)
        cend = np.asarray(to_numpy_array(cdesc0.end_in_ring_index)).astype(np.int64)
        _, r_c = np.meshgrid(np.arange(V_c0), np.arange(R_c0), indexing="ij")
        pair2r = np.full((K_c, K_c), -1, dtype=np.int64)
        pair2r[cstart.ravel(), cend.ravel()] = r_c.ravel()
        pair2r[cend.ravel(), cstart.ravel()] = r_c.ravel()

        nondegen = cs_in != ce_in
        r_map = pair2r[np.clip(cs_in, 0, K_c - 1), np.clip(ce_in, 0, K_c - 1)]
        occ = r_map[nondegen & (r_map >= 0)]
        if occ.size == 0:  # pragma: no cover - defensive: a real sinogram always
            return 0  # has non-degenerate (cross-side) LORs
        return int(min(int(occ.min()), (R_c0 - 1) - int(occ.max())))

    def _build_index_maps(self, scanner, cdesc, N, M, per_side, per_side_c, nrings_c):
        """Build the transaxial (joint view/radial) and axial (plane) fine->coarse
        maps as masked gather indices (for ``_apply``) and scatter targets (for
        ``_adjoint``)."""
        xp = self._xp
        dev = self._dev
        ld = self._lor_descriptor

        # ---- transaxial: fine (view, radial) -> coarse transaxial bin ----
        K_c = self._coarse_scanner.num_lor_endpoints_per_ring

        def coarse_in_ring(c):
            side = c // per_side
            pos = c % per_side
            return side * per_side_c + (pos // N)

        s_in = np.asarray(to_numpy_array(ld.start_in_ring_index)).astype(np.int64)
        e_in = np.asarray(to_numpy_array(ld.end_in_ring_index)).astype(np.int64)
        cs_in = coarse_in_ring(s_in)  # (V_f, R_f)
        ce_in = coarse_in_ring(e_in)

        cstart = np.asarray(to_numpy_array(cdesc.start_in_ring_index)).astype(np.int64)
        cend = np.asarray(to_numpy_array(cdesc.end_in_ring_index)).astype(np.int64)
        v_c, r_c = np.meshgrid(
            np.arange(self._V_c), np.arange(self._R_c), indexing="ij"
        )
        tflat_c = (r_c * self._V_c + v_c).astype(np.int64)  # radial-major flat
        # Every unordered coarse crystal pair occurs exactly once in the coarse
        # descriptor.  ``orient`` records whether a fine LOR's (start, end)
        # crystals map onto the coarse bin's (start, end) crystals (+1, "same"
        # orientation) or onto its (end, start) crystals (-1, "reversed").
        pair2t = np.full((K_c, K_c), -1, dtype=np.int64)
        pair2t[cstart.ravel(), cend.ravel()] = tflat_c.ravel()
        pair2t[cend.ravel(), cstart.ravel()] = tflat_c.ravel()
        orient = np.zeros((K_c, K_c), dtype=np.int8)
        orient[cstart.ravel(), cend.ravel()] = 1
        orient[cend.ravel(), cstart.ravel()] = -1

        degenerate = cs_in == ce_in
        cs_cl = np.clip(cs_in, 0, K_c - 1)
        ce_cl = np.clip(ce_in, 0, K_c - 1)
        t_grid = np.where(degenerate, -1, pair2t[cs_cl, ce_cl])
        o_grid = np.where(degenerate | (t_grid < 0), 0, orient[cs_cl, ce_cl])
        # fine transaxial flat index = radial * V_f + view  -> reorder [v, r] grid
        target_t = t_grid.T.reshape(-1).astype(np.int64)
        o_flat = o_grid.T.reshape(-1)
        target_t_same = np.where(o_flat == 1, target_t, -1)
        target_t_rev = np.where(o_flat == -1, target_t, -1)

        # ---- axial: fine plane -> coarse plane ----
        # The coarse plane follows the coarse LOR's start/end: for the "same"
        # orientation the fine start ring maps to the coarse start ring, for the
        # "reversed" orientation to the coarse end ring.  ``ringpair2plane`` is
        # the (start ring, end ring) -> plane table of the span-1 coarse
        # descriptor (both orders of every ring pair are planes of their own).
        cstart_p = np.asarray(to_numpy_array(cdesc.start_plane_index)).astype(np.int64)
        cend_p = np.asarray(to_numpy_array(cdesc.end_plane_index)).astype(np.int64)
        ringpair2plane = np.full((nrings_c, nrings_c), -1, dtype=np.int64)
        ringpair2plane[cstart_p, cend_p] = np.arange(cstart_p.shape[0])
        s_ring_c = np.clip(
            np.asarray(to_numpy_array(ld.start_plane_index)).astype(np.int64) // M,
            0,
            nrings_c - 1,
        )
        e_ring_c = np.clip(
            np.asarray(to_numpy_array(ld.end_plane_index)).astype(np.int64) // M,
            0,
            nrings_c - 1,
        )
        target_a_same = ringpair2plane[s_ring_c, e_ring_c].astype(np.int64)
        target_a_rev = ringpair2plane[e_ring_c, s_ring_c].astype(np.int64)

        # ---- store everything as xp arrays ----
        def f32(a):
            return xp.asarray(a.astype(np.float32), device=dev)

        def i(a):
            return xp.asarray(a, device=dev)

        groups = []
        mult_t = np.zeros(self._n_t_c, dtype=np.int64)
        mult_a = None
        for tt, ta in ((target_t_same, target_a_same), (target_t_rev, target_a_rev)):
            if not np.any(tt >= 0):
                continue  # e.g. no reversed bins (always the case for N=1)
            idx_t, mask_t, m_t, maxm_t = _grouped_gather_index(tt, self._n_t_c)
            idx_a, mask_a, m_a, maxm_a = _grouped_gather_index(ta, self._P_c)
            if mult_a is None:
                mult_a = m_a
            elif not np.array_equal(mult_a, m_a):  # pragma: no cover
                # cannot happen for a span-1 michelogram (symmetric in the
                # ring difference); guard the separable multiplicity below
                raise RuntimeError("inconsistent axial multiplicities")
            mult_t = mult_t + m_t
            groups.append(
                dict(
                    reversed=tt is target_t_rev,
                    idx_t=i(idx_t.reshape(-1)),
                    mask_t=f32(mask_t),
                    maxm_t=maxm_t,
                    idx_a=i(idx_a.reshape(-1)),
                    mask_a=f32(mask_a),
                    maxm_a=maxm_a,
                    target_t_clamped=i(np.clip(tt, 0, None)),
                    valid_t=f32((tt >= 0).astype(np.float32)),
                    target_a_clamped=i(np.clip(ta, 0, None)),
                    valid_a=f32((ta >= 0).astype(np.float32)),
                )
            )
        if mult_a is None:  # pragma: no cover - defensive
            mult_a = np.zeros(self._P_c, dtype=np.int64)
        self._groups = groups

        # each coarse (transaxial, plane) bin collects mult_t * mult_a fine bins
        inv_t = np.where(mult_t > 0, 1.0 / np.maximum(mult_t, 1), 0.0)
        inv_a = np.where(mult_a > 0, 1.0 / np.maximum(mult_a, 1), 0.0)
        self._inv_t = f32(inv_t)
        self._inv_a = f32(inv_a)
        self._mult_t = mult_t
        self._mult_a = mult_a

        # closed-form norm ingredients (total multiplicity = m_t * m_a)
        self._max_mult = int(mult_t.max() * mult_a.max())
        nz_t = mult_t[mult_t > 0]
        nz_a = mult_a[mult_a > 0]
        self._min_mult = int(nz_t.min() * nz_a.min()) if nz_t.size and nz_a.size else 0

    # ------------------------------------------------------------------
    @property
    def xp(self) -> ModuleType:
        """array module of the operator"""
        return self._xp

    @property
    def dev(self):
        """device of the operator's arrays (``array_api_compat.device``)"""
        return self._dev

    @property
    def in_shape(self) -> tuple[int, ...]:
        """fine spatial sinogram shape (optionally with a trailing TOF axis)."""
        return self._in_shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """coarse spatial sinogram shape (optionally with a trailing TOF axis)."""
        return self._out_shape

    def _canonical_perm(self, has_tof: bool):
        perm = [self._ra, self._va, self._pa]
        if has_tof:
            perm = perm + [3]
        return tuple(perm), tuple(int(j) for j in np.argsort(perm))

    def _average_weights(self, arr: Array) -> Array:
        """multiply a (n_t_c, P_c[, tof]) array by 1 / multiplicity"""
        xp = self._xp
        sh_t = [1] * arr.ndim
        sh_t[0] = self._n_t_c
        sh_a = [1] * arr.ndim
        sh_a[1] = self._P_c
        return (
            arr
            * xp.reshape(self._inv_t, tuple(sh_t))
            * xp.reshape(self._inv_a, tuple(sh_a))
        )

    def _apply(self, x: Array) -> Array:
        xp = self._xp
        has_tof = self._num_tof_bins is not None
        perm, inv_perm = self._canonical_perm(has_tof)
        xc = xp.permute_dims(x, perm)  # (R_f, V_f, P_f[, tof])
        tail = (xc.shape[3],) if has_tof else ()
        xc = xp.reshape(xc, (self._R_f * self._V_f, self._P_f) + tail)

        out = None
        for g in self._groups:
            # transaxial sum along axis 0, then axial sum along axis 1
            t = _masked_gather_sum(
                xp, xc, g["idx_t"], g["mask_t"], self._n_t_c, g["maxm_t"], 0
            )
            a = _masked_gather_sum(
                xp, t, g["idx_a"], g["mask_a"], self._P_c, g["maxm_a"], 1
            )
            if has_tof and g["reversed"]:
                # the coarse LOR runs end -> start of these fine LORs
                a = xp.flip(a, axis=2)
            out = a if out is None else out + a

        if self._mode == "average":
            out = self._average_weights(out)

        out = xp.reshape(out, (self._R_c, self._V_c, self._P_c) + tail)
        return xp.permute_dims(out, inv_perm)

    def _adjoint(self, y: Array) -> Array:
        xp = self._xp
        has_tof = self._num_tof_bins is not None
        perm, inv_perm = self._canonical_perm(has_tof)
        yc = xp.permute_dims(y, perm)  # (R_c, V_c, P_c[, tof])
        tail = (yc.shape[3],) if has_tof else ()
        yc = xp.reshape(yc, (self._n_t_c, self._P_c) + tail)

        if self._mode == "average":
            yc = self._average_weights(yc)

        out = None
        for g in self._groups:
            yg = xp.flip(yc, axis=2) if (has_tof and g["reversed"]) else yc
            # scatter axial (axis 1): coarse plane -> fine plane
            b = _scatter(xp, yg, g["target_a_clamped"], g["valid_a"], 1)
            # scatter transaxial (axis 0): coarse transaxial bin -> fine (view, radial)
            b = _scatter(xp, b, g["target_t_clamped"], g["valid_t"], 0)
            out = b if out is None else out + b

        out = xp.reshape(out, (self._R_f, self._V_f, self._P_f) + tail)
        return xp.permute_dims(out, inv_perm)

    def norm(
        self,
        xp: ModuleType | None = None,
        dev: str | None = None,
        num_iter: int = 30,
        iscomplex: bool = False,
        verbose: bool = False,
    ) -> float:
        """Closed-form operator 2-norm (arguments accepted but ignored).

        ``mode="sum"`` -> ``sqrt(max multiplicity)``;
        ``mode="average"`` -> ``1 / sqrt(min multiplicity)``.
        """
        if self._mode == "sum":
            return float(np.sqrt(self._max_mult))
        return float(1.0 / np.sqrt(self._min_mult))

    @property
    def lor_descriptor(self) -> RegularPolygonPETLORDescriptor:
        """the fine (input) LOR descriptor."""
        return self._lor_descriptor

    @property
    def coarse_lor_descriptor(self) -> RegularPolygonPETLORDescriptor:
        """the mashed (output) LOR descriptor."""
        return self._coarse_lor_descriptor

    @property
    def coarse_scanner(self):
        """the mashed (averaged-endpoint) regular-polygon scanner geometry."""
        return self._coarse_scanner

    @property
    def transaxial_factor(self) -> int:
        """number of within-side crystals mashed together (``N``)."""
        return self._transaxial_factor

    @property
    def axial_factor(self) -> int:
        """number of rings mashed together (``M``)."""
        return self._axial_factor

    @property
    def mode(self) -> str:
        """reduction mode, ``"sum"`` or ``"average"``."""
        return self._mode

    @property
    def num_tof_bins(self) -> int | None:
        """number of TOF bins, or ``None`` for a non-TOF operator."""
        return self._num_tof_bins

    def __str__(self) -> str:
        tof_str = (
            f", {self._num_tof_bins} TOF bins" if self._num_tof_bins is not None else ""
        )
        return (
            f"{self.__class__.__name__}("
            f"transaxial_factor={self._transaxial_factor}, "
            f"axial_factor={self._axial_factor}, mode={self._mode!r}, "
            f"num_LORs: {int(np.prod(self._in_shape))} -> "
            f"{int(np.prod(self._out_shape))}{tof_str})"
        )


class TOFBinMashingOperator(LinearOperator):
    """Linear operator that mashes (groups) neighbouring TOF bins.

    Groups every ``mashing_factor`` (:math:`G`) consecutive TOF bins of a
    TOF-binned data array into a single coarse bin.  The reduction acts only on
    the **trailing** (TOF) axis; all leading (non-TOF) axes -- e.g. the spatial
    sinogram axes, or listmode/block indices -- are passed through unchanged.
    The operator is therefore geometry-agnostic: it works on any array whose
    last axis is the TOF axis (a plain length-``num_tofbins`` vector included).

    With :math:`G` dividing the number of fine TOF bins, the fine bin index
    :math:`t` maps to coarse bin :math:`t // G`, i.e. coarse bin :math:`c`
    collects the fine bins :math:`\\{cG, cG+1, \\dots, cG+G-1\\}`.

    Two reduction modes are supported:

    * ``mode="sum"`` (default) -- the coarse bin is the **sum** of its :math:`G`
      fine bins:

      .. math::

          y_c \\;=\\; \\sum_{g=0}^{G-1} x_{\\,cG+g}
          \\qquad
          \\left(A^T y\\right)_t \\;=\\; y_{\\,t // G}\\,.

      This is the natural reduction for **counts-like** TOF data.  Because a
      TOF-bin weight is a Gaussian integrated over the bin's extent and
      integrals over adjacent bins add exactly to the integral over their
      union, sum-mashing a TOF forward projection is (up to the ``num_sigmas``
      truncation) **identical** to projecting directly onto the coarse TOF grid
      described by :attr:`coarse_tof_parameters`.

    * ``mode="average"`` -- the coarse bin is the **mean** of its :math:`G` fine
      bins:

      .. math::

          y_c \\;=\\; \\frac{1}{G} \\sum_{g=0}^{G-1} x_{\\,cG+g}
          \\qquad
          \\left(A_{\\rm avg}^T y\\right)_t \\;=\\; \\frac{y_{\\,t // G}}{G}\\,.

    The closed-form operator 2-norms follow from :math:`A A^T = G\\,I`
    (``sum``) and :math:`A_{\\rm avg} A_{\\rm avg}^T = (1/G)\\,I`:

    .. math::

        \\|A_{\\rm sum}\\|_2 = \\sqrt{G}\\,, \\qquad
        \\|A_{\\rm avg}\\|_2 = 1 / \\sqrt{G}\\,.

    :meth:`norm` returns these directly without power iteration.

    Parameters
    ----------
    tof_parameters : TOFParameters
        TOF parameters of the fine (input) data.  ``num_tofbins`` sets the fine
        TOF axis length; the mashed parameters are exposed as
        :attr:`coarse_tof_parameters`.
    non_tof_data_shape : tuple of int
        Shape of the leading (non-TOF) axes.  For a standard TOF sinogram pass
        ``lor_descriptor.spatial_sinogram_shape``; pass ``()`` to act on a bare
        length-``num_tofbins`` TOF vector.
    mashing_factor : int, optional
        Number of neighbouring TOF bins grouped together (:math:`G`), default
        ``1`` (identity along the TOF axis).  Must divide
        ``tof_parameters.num_tofbins``.
    mode : {"sum", "average"}, optional
        Reduction mode, default ``"sum"``.

    Notes
    -----
    TOF-bin centring is a matter of convention and is **not** altered by this
    operator: for an odd ``num_tofbins`` the centre is the central bin (the LOR
    midpoint at TOF position 0); for an even ``num_tofbins`` the centre sits
    between the two central bins.  Choose ``num_tofbins`` and ``mashing_factor``
    so the coarse grid keeps the centring you want (e.g. an odd ``num_tofbins``
    with an odd ``mashing_factor`` yields an odd coarse bin count and keeps a
    central bin).

    Examples
    --------
    >>> import array_api_compat.numpy as xp
    >>> import parallelproj.tof as ppt
    >>> import parallelproj.pet_lors as ppl
    >>> tp = ppt.TOFParameters(num_tofbins=27, tofbin_width=25.0, sigma_tof=40.0)
    >>> op = ppl.TOFBinMashingOperator(tp, (5, 8), mashing_factor=3)
    >>> op.in_shape, op.out_shape
    ((5, 8, 27), (5, 8, 9))
    >>> op.coarse_tof_parameters.num_tofbins, op.coarse_tof_parameters.tofbin_width
    (9, 75.0)
    >>> op.adjointness_test(xp, "cpu")
    True
    """

    def __init__(
        self,
        tof_parameters: TOFParameters,
        non_tof_data_shape: tuple[int, ...],
        mashing_factor: int = 1,
        mode: str = "sum",
    ) -> None:
        if not isinstance(tof_parameters, TOFParameters):
            raise TypeError("tof_parameters must be a TOFParameters instance")
        try:
            non_tof_data_shape = tuple(int(s) for s in non_tof_data_shape)
        except TypeError as exc:
            raise TypeError(
                "non_tof_data_shape must be a tuple of ints (use () for a bare "
                "TOF vector)"
            ) from exc
        if any(s < 1 for s in non_tof_data_shape):
            raise ValueError("non_tof_data_shape entries must be positive integers")
        mashing_factor = _int_arg(mashing_factor)
        if not _is_int(mashing_factor) or mashing_factor < 1:
            raise ValueError("mashing_factor must be a positive integer")
        num_tofbins = int(tof_parameters.num_tofbins)
        if num_tofbins % mashing_factor != 0:
            raise ValueError(
                f"mashing_factor ({mashing_factor}) must divide num_tofbins "
                f"({num_tofbins})"
            )
        if mode not in ("sum", "average"):
            raise ValueError(f"mode must be 'sum' or 'average', got {mode!r}")

        super().__init__()

        self._tof_parameters = tof_parameters
        self._non_tof_data_shape = non_tof_data_shape
        self._mashing_factor = int(mashing_factor)
        self._mode = mode
        self._num_tofbins = num_tofbins
        self._num_out = num_tofbins // mashing_factor

        self._in_shape = non_tof_data_shape + (self._num_tofbins,)
        self._out_shape = non_tof_data_shape + (self._num_out,)

    @property
    def in_shape(self) -> tuple[int, ...]:
        """fine data shape ``non_tof_data_shape + (num_tofbins,)``."""
        return self._in_shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """mashed data shape ``non_tof_data_shape + (num_tofbins // G,)``."""
        return self._out_shape

    def _apply(self, x: Array) -> Array:
        xp = array_api_compat.array_namespace(x)
        G = self._mashing_factor
        grouped = xp.reshape(x, self._non_tof_data_shape + (self._num_out, G))
        y = xp.sum(grouped, axis=-1)
        if self._mode == "average":
            y = y / G
        return y

    def _adjoint(self, y: Array) -> Array:
        xp = array_api_compat.array_namespace(y)
        G = self._mashing_factor
        # divide by G on the small coarse array (before replicating) so the
        # scaling touches num_out instead of num_out * G elements
        if self._mode == "average":
            y = y / G
        expanded = xp.reshape(y, self._non_tof_data_shape + (self._num_out, 1))
        replicated = xp.broadcast_to(
            expanded, self._non_tof_data_shape + (self._num_out, G)
        )
        return xp.reshape(replicated, self._in_shape)

    def norm(
        self,
        xp: ModuleType | None = None,
        dev: str | None = None,
        num_iter: int = 30,
        iscomplex: bool = False,
        verbose: bool = False,
    ) -> float:
        """Closed-form operator 2-norm (arguments accepted but ignored).

        ``mode="sum"`` -> ``sqrt(mashing_factor)``;
        ``mode="average"`` -> ``1 / sqrt(mashing_factor)``.
        """
        if self._mode == "sum":
            return float(np.sqrt(self._mashing_factor))
        return float(1.0 / np.sqrt(self._mashing_factor))

    @property
    def coarse_tof_parameters(self) -> TOFParameters:
        """TOF parameters of the mashed grid.

        ``num_tofbins`` is divided by ``mashing_factor`` and ``tofbin_width`` is
        multiplied by it; the TOF kernel (``sigma_tof`` / ``kernel`` and
        ``kernel_scale``, the physical timing resolution), ``num_sigmas`` and
        ``tofcenter_offset`` are unchanged.
        """
        return dataclasses.replace(
            self._tof_parameters,
            num_tofbins=self._num_out,
            tofbin_width=self._tof_parameters.tofbin_width * self._mashing_factor,
        )

    @property
    def tof_parameters(self) -> TOFParameters:
        """the fine (input) TOF parameters."""
        return self._tof_parameters

    @property
    def non_tof_data_shape(self) -> tuple[int, ...]:
        """shape of the leading (non-TOF) axes."""
        return self._non_tof_data_shape

    @property
    def mashing_factor(self) -> int:
        """number of neighbouring TOF bins mashed together (``G``)."""
        return self._mashing_factor

    @property
    def mode(self) -> str:
        """reduction mode, ``"sum"`` or ``"average"``."""
        return self._mode

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}(mashing_factor={self._mashing_factor}, "
            f"mode={self._mode!r}, num_tofbins: {self._num_tofbins} -> "
            f"{self._num_out}, non_tof_data_shape={self._non_tof_data_shape})"
        )


def _get_lor_descriptor_g(
    xp,
    dev,
    *,
    face_to_face_distance_mm: float,
    num_modules: int,
    num_units: int,
    radial_trim: int,
    avg_doi_mm: float = 8.57,
    num_ax_xtals_per_unit: int = 9,
    num_transax_xtals_per_unit: int = 16,
    transax_xtal_width_mm: float = 4.03125,
    ax_xtal_width_mm: float = 5.31556,
    unit_gap_mm: float = 2.8,
    symmetry_axis: int = 2,
    phi0: float = 0.0,
    max_ring_difference: None | int = None,
) -> RegularPolygonPETLORDescriptor:
    """Shared builder for the ``g``-family demo LOR descriptors.

    Builds a cylindrical regular-polygon TOF PET scanner whose rings are stacked
    from ``num_units`` axial detector units (``num_ax_xtals_per_unit`` crystal
    rings each, separated by ``unit_gap_mm`` gaps) and wraps it in a LOR
    descriptor using the mixed cross-plane ("GE-style" / span-2) axial layout
    (:class:`MichelogramLayout` ``GE``) with ``NEGATIVE_FIRST`` segment ordering.

    The three geometry-defining arguments (``face_to_face_distance_mm``,
    ``num_modules``, ``num_units``) are required; the remaining arguments capture
    the conventions shared across the ``g``-family and rarely need changing.

    Parameters
    ----------
    face_to_face_distance_mm : float
        distance between opposing detector faces (bore), in mm.  The effective
        endpoint radius is ``0.5 * face_to_face_distance_mm + avg_doi_mm``.
    num_modules : int
        number of polygon sides (detector modules per ring).
    num_units : int
        number of axial detector units; the scanner has
        ``num_units * num_ax_xtals_per_unit`` crystal rings.
    avg_doi_mm : float, optional
        average depth of interaction added to the geometric radius, by default
        8.57 (appropriate for 25 mm LYSO at 511 keV).
    max_ring_difference : int or None, optional
        maximum ring difference; ``None`` (default) uses ``num_rings - 1``.
    """

    n_rings = num_ax_xtals_per_unit * num_units
    idx: Array = xp.arange(n_rings, device=dev)
    r = xp.astype(idx, xp.float32)
    unit = xp.astype(idx // num_ax_xtals_per_unit, xp.float32)
    ring_positions = r * ax_xtal_width_mm + unit * unit_gap_mm
    ring_positions = ring_positions - xp.mean(ring_positions)  # center at 0

    scanner = RegularPolygonPETScannerGeometry(
        xp,
        dev,
        radius=0.5 * face_to_face_distance_mm
        + avg_doi_mm,  # distance center to endpoint = 0.5*face_to_face + avg_doi
        num_sides=num_modules,
        num_lor_endpoints_per_side=num_transax_xtals_per_unit,
        lor_spacing=transax_xtal_width_mm,
        ring_positions=ring_positions,
        symmetry_axis=symmetry_axis,
        ring_endpoint_ordering=RingEndpointOrdering.CLOCKWISE,
        phi0=phi0,
    )

    if max_ring_difference is None:
        max_ring_difference = scanner.num_rings - 1

    return RegularPolygonPETLORDescriptor(
        scanner,
        Michelogram.ge(
            num_rings=scanner.num_rings,
            max_ring_difference=max_ring_difference,
            segment_order=SegmentOrder.NEGATIVE_FIRST,
        ),
        radial_trim=radial_trim,
        view_direction=ViewDirection.PLUS,
        radial_direction=RadialDirection.MINUS,
        zig_zag_order=SinogramZigZagOrder.START_FIRST,
    )


def get_lor_descriptor_G1(xp, dev, **kwargs) -> RegularPolygonPETLORDescriptor:
    """Demo LOR descriptor **G1**.

    A cylindrical TOF PET scanner with 28 detector modules, a 623.6 mm
    face-to-face (bore) distance and 5 axial units (45 crystal rings), using the
    mixed cross-plane axial layout.  All defaults reproduce the reference
    definition; any of the :func:`_get_lor_descriptor_g` arguments can be
    overridden via keyword (e.g. ``num_units=6``, ``radial_trim=30``).

    Parameters
    ----------
    xp : ModuleType
        array-API module.
    dev : str
        device.
    **kwargs
        overrides forwarded to :func:`_get_lor_descriptor_g`.
    """
    kwargs.setdefault("face_to_face_distance_mm", 623.6)
    kwargs.setdefault("num_modules", 28)
    kwargs.setdefault("num_units", 5)
    kwargs.setdefault("radial_trim", 45)
    return _get_lor_descriptor_g(xp, dev, **kwargs)


def get_lor_descriptor_G2(xp, dev, **kwargs) -> RegularPolygonPETLORDescriptor:
    """Demo LOR descriptor **G2**.

    A cylindrical TOF PET scanner with 34 detector modules, a 744.1 mm
    face-to-face (bore) distance and, by default, 4 axial units (36 crystal
    rings), using the mixed cross-plane axial layout.  It shares the same 25 mm
    LYSO crystals as G1 (hence the same ``avg_doi_mm``).  The axial extent is
    configurable via ``num_units`` (this scanner family also ships in 5- and
    6-unit configurations); any other :func:`_get_lor_descriptor_g` argument can
    likewise be overridden via keyword.

    Parameters
    ----------
    xp : ModuleType
        array-API module.
    dev : str
        device.
    **kwargs
        overrides forwarded to :func:`_get_lor_descriptor_g`.
    """
    kwargs.setdefault("face_to_face_distance_mm", 744.1)
    kwargs.setdefault("num_modules", 34)
    kwargs.setdefault("num_units", 4)
    kwargs.setdefault("radial_trim", 64)
    return _get_lor_descriptor_g(xp, dev, **kwargs)
