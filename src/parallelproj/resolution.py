"""Resolution models of PET scanners.

Helpers to build shift-variant resolution models of the system matrix:

- :func:`doi_radial_kernel`: a shift-variant radial sinogram kernel for the
  depth of interaction (parallax) blurring of a cylindrical scanner without
  DOI measurement, for :class:`.SinogramResolutionOperator`;
- :func:`sinogram_radial_positions`: the signed radial position of every
  radial bin and view of a regular polygon sinogram;
- :func:`mean_interaction_depth`: the mean depth at which photons that enter
  a crystal perpendicularly interact in it (where to put the LOR endpoints).
"""

from __future__ import annotations

import math

import numpy as np

from ._backend import Array, to_numpy_array

__all__ = [
    "doi_radial_kernel",
    "mean_interaction_depth",
    "sinogram_radial_positions",
]


# ---------------------------------------------------------------------------
# resolution models of the scanner
# ---------------------------------------------------------------------------


def mean_interaction_depth(crystal_depth: float, mu: float) -> float:
    """Mean depth (mm) of interaction of photons entering a crystal perpendicularly.

    The depth of the photons that interact in a crystal of depth :math:`L`
    with attenuation coefficient :math:`\\mu` follows a truncated exponential
    distribution with mean

    .. math::

        \\bar d = \\frac{1}{\\mu} - \\frac{L}{e^{\\mu L} - 1}.

    Putting the LOR endpoints of a scanner at this depth (instead of on the
    crystal face) removes most of the shift of off-centre sources towards
    the centre that parallax causes; the remaining blurring is described by
    :func:`doi_radial_kernel`.

    Parameters
    ----------
    crystal_depth : float
        Depth (radial length) :math:`L` of the crystals (mm).
    mu : float
        Linear attenuation coefficient of the crystals at 511 keV (1/mm), e.g.
        0.087 for LYSO.

    Returns
    -------
    float
        :math:`\\bar d` (mm).

    Example
    -------
    >>> from parallelproj.resolution import mean_interaction_depth
    >>> round(mean_interaction_depth(20.0, 0.087), 2)
    7.24
    """
    if crystal_depth <= 0 or mu <= 0:
        raise ValueError("crystal_depth and mu must be positive")
    return 1.0 / mu - crystal_depth / math.expm1(mu * crystal_depth)


def sinogram_radial_positions(lor_descriptor) -> np.ndarray:
    """Signed radial position (mm) of every LOR of a regular polygon sinogram.

    The distance of the (transaxial projection of the) LOR of every view and
    radial bin from the scanner axis, with a sign (the side of the axis).  In
    a polygon, the positions of a radial bin differ slightly between the
    views; their mean over the views (``s.mean(axis=0)``) is a regular grid
    that can be used to set up a radial kernel (e.g. :func:`doi_radial_kernel`)
    for :class:`.SinogramResolutionOperator`.

    Parameters
    ----------
    lor_descriptor : RegularPolygonPETLORDescriptor
        The LOR descriptor of the sinogram.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(num_views, num_rad)`` (float64).
    """
    xp = lor_descriptor.xp
    scanner = lor_descriptor.scanner
    start = lor_descriptor.start_in_ring_index  # (num_views, num_rad)
    end = lor_descriptor.end_in_ring_index
    shape = tuple(start.shape)
    i_s = xp.reshape(start, (-1,))
    i_e = xp.reshape(end, (-1,))
    p1 = to_numpy_array(scanner.get_lor_endpoints(xp.zeros_like(i_s), i_s))
    p2 = to_numpy_array(scanner.get_lor_endpoints(xp.zeros_like(i_e), i_e))
    ax = [a for a in range(3) if a != scanner.symmetry_axis]
    p1 = np.asarray(p1, dtype=np.float64)[:, ax].reshape(shape + (2,))
    p2 = np.asarray(p2, dtype=np.float64)[:, ax].reshape(shape + (2,))
    d = p2 - p1
    return (d[..., 0] * p1[..., 1] - d[..., 1] * p1[..., 0]) / np.linalg.norm(d, axis=-1)


def doi_radial_kernel(
    s: np.ndarray,
    face_radius: float,
    endpoint_radius: float,
    crystal_depth: float,
    mu: float,
    *,
    sigma: float = 0.0,
    num_samples: int = 4000,
    seed: int = 0,
) -> np.ndarray:
    """Radial sinogram kernel of the depth of interaction (parallax) blurring.

    Model of a cylindrical scanner (detector face at radius ``face_radius``)
    with crystals of depth ``crystal_depth`` and no DOI measurement: the
    LORs of the sinogram run between endpoints at ``endpoint_radius`` (e.g.
    the face radius plus :func:`mean_interaction_depth`).  For the LOR at the
    radial position :math:`s_j`, both photons enter the crystals at the angle
    :math:`\\theta` with :math:`\\sin \\theta = s_j / R_\\mathrm{face}` and
    interact at a depth along their path that follows a truncated
    exponential distribution (path length through the crystal
    :math:`L / \\cos \\theta`, so oblique photons interact closer to the
    face).  The interaction points are detected at the angular position of
    the crystal they interacted in, i.e. at the endpoints with the same
    polar angles, and the LOR between them has the radial position :math:`s'`.
    Column :math:`j` of the kernel is the distribution of :math:`s'`, sampled
    with ``num_samples`` photon pairs, convolved with a Gaussian of standard
    deviation ``sigma`` for the shift-invariant effects (e.g. the crystal
    size and acollinearity): every sample contributes a Gaussian evaluated
    at the grid points ``s`` (normalised to one on the grid, also beyond its
    ends).  This adds no extra width for ``sigma`` of about half the grid
    spacing or more.  With ``sigma = 0``, the samples are linearly
    interpolated onto the grid instead, which adds a variance of about
    :math:`\\Delta s^2 / 6` for a grid spacing :math:`\\Delta s`.

    At the centre the kernel is (nearly) the Gaussian alone; towards the edge
    of the field of view it becomes wider and asymmetric (a tail towards
    larger :math:`|s|`).  Columns near the end of the grid sum to less than
    one if part of the response falls outside.

    Parameters
    ----------
    s : numpy.ndarray
        Radial positions (mm) of the radial bins (1D, e.g. the mean over the
        views of :func:`sinogram_radial_positions`).
    face_radius : float
        Radius (mm) of the detector face.
    endpoint_radius : float
        Radius (mm) of the LOR endpoints of the sinogram.
    crystal_depth : float
        Crystal depth (mm).
    mu : float
        Linear attenuation coefficient of the crystals (1/mm), e.g. 0.087 for
        LYSO.
    sigma : float, optional
        Standard deviation (mm) of an additional Gaussian blurring in
        :math:`s` (default 0); it should be at least about half the spacing
        of ``s``, smaller values give a narrower kernel than intended.
    num_samples : int, optional
        Number of sampled photon pairs per radial bin (default 4000).
    seed : int, optional
        Seed of the random number generator (default 0).

    Returns
    -------
    numpy.ndarray
        Kernel matrix ``k[out, in]`` of shape ``(s.size, s.size)`` (float64),
        e.g. for ``radial_kernel`` of :class:`.SinogramResolutionOperator`
        (convert it with ``xp.asarray`` to the array type of the sinogram).

    Example
    -------
    >>> import numpy as np
    >>> from parallelproj.resolution import doi_radial_kernel
    >>> s = np.linspace(-250.0, 250.0, 251)
    >>> k = doi_radial_kernel(s, 400.0, 407.2, 20.0, 0.087, sigma=1.0)
    >>> k.shape
    (251, 251)
    >>> std = lambda j: float(np.sqrt(k[:, j] @ (s - k[:, j] @ s) ** 2))
    >>> std(125) < std(225)  # the centre is sharper than s = 200 mm
    True
    """
    s = np.asarray(s, dtype=np.float64)
    if s.ndim != 1 or s.size < 2:
        raise ValueError("s must be a 1D array of at least two radial positions")
    if np.max(np.abs(s)) >= face_radius:
        raise ValueError("all |s| must be smaller than face_radius")
    if crystal_depth <= 0 or mu <= 0 or sigma < 0 or num_samples < 1:
        raise ValueError("crystal_depth and mu must be positive, sigma >= 0, num_samples >= 1")
    rng = np.random.default_rng(seed)
    n = s.size
    k = np.zeros((n, n))
    order = np.argsort(s)
    s_sorted = s[order]
    if sigma > 0:
        # grid extended beyond its ends (spacing of the end bins), to
        # normalise the Gaussians of samples near the ends
        d = np.diff(s_sorted)
        half = int(math.ceil(5 * sigma / float(np.min(d)))) + 1
        s_ext = np.concatenate(
            [
                s_sorted[0] - d[0] * np.arange(half, 0, -1),
                s_sorted,
                s_sorted[-1] + d[-1] * np.arange(1, half + 1),
            ]
        )
        offsets = np.arange(-half, half + 1)
    for j, sj in enumerate(s):
        h = math.sqrt(face_radius**2 - sj**2)  # LOR along y, entry points (sj, +-h)
        l_max = crystal_depth * face_radius / h  # path length through the crystal
        p_det = -math.expm1(-mu * l_max)
        l1, l2 = -np.log1p(-rng.random((2, num_samples)) * p_det) / mu
        phi1 = np.arctan2(h + l1, sj)  # polar angles of the interaction points
        phi2 = np.arctan2(-(h + l2), sj)
        s_new = endpoint_radius * np.cos(0.5 * (phi1 - phi2))
        if sigma > 0:
            # Gaussian of every sample at the nearby grid points
            idx = np.searchsorted(s_ext, s_new)[:, None] + offsets[None, :]
            idx = np.clip(idx, 0, s_ext.size - 1)
            w = np.exp(-0.5 * ((s_ext[idx] - s_new[:, None]) / sigma) ** 2)
            w /= w.sum(axis=1, keepdims=True)
            idx -= half  # index on the grid s_sorted
            inside = (idx >= 0) & (idx < n)
            col = np.bincount(idx[inside], w[inside], n)
            k[order, j] = col / num_samples
            continue
        i = np.clip(np.searchsorted(s_sorted, s_new) - 1, 0, s.size - 2)
        f = (s_new - s_sorted[i]) / (s_sorted[i + 1] - s_sorted[i])
        inside = (f >= 0) & (f <= 1)  # outside the grid: lost
        col = np.bincount(i[inside], 1 - f[inside], s.size) + np.bincount(
            i[inside] + 1, f[inside], s.size
        )
        k[order, j] = col / num_samples
    return k
