"""Spatial resolution of penalised-likelihood (MAP) reconstruction (WIP).

Work in progress, not part of the parallelproj package (taken out of the
3.0 release, see ``README.md`` in this folder).  Moved from
``parallelproj.resolution``; the scanner resolution models
(:func:`parallelproj.resolution.doi_radial_kernel` & co.) stay in the
package.

Prediction, measurement and design of the resolution of MAP reconstructions
of emission data with a (smoothing) prior:

- :func:`approximate_fisher_diagonal` and :func:`kappa_for_uniform_resolution`:
  spatially variant prior weights :math:`\\kappa` that make the resolution
  (approximately) uniform :footcite:p:`Fessler1996`, for a quadratic prior
  and for the relative difference prior;
- :func:`lir_spectra` and :func:`predicted_resolution`: the local Fourier
  analysis of the local impulse response (LIR)
  :footcite:p:`Fessler1996,Qi2000`, and :func:`beta_for_target_resolution`
  to choose :math:`\\beta` for a target resolution, and
  :func:`post_filter_for_target_resolution` to choose the FWHM of a Gaussian
  post-filter;
- :func:`measured_resolution`: the resolution of a measured response (e.g.
  the difference of two reconstructions with and without a small probe);
- :func:`mtf50_fwhm` and :func:`halfmax_fwhm`: the two resolution measures
  (``measure="mtf50"``, the default, or ``"halfmax"``), see below;
- :func:`axial_weight_for_isotropic_resolution`: the weight of the axial
  prior pairs for the same resolution along z as transaxially;
- :func:`gaussian_filter_transfer`: the transfer function of the Gaussian
  (post-)filter :class:`.GaussianFilterOperator` applies, to predict the
  resolution after post-filtering.

The local impulse response of voxel :math:`j` of the (quadratic
approximation of the) MAP problem is
:math:`l^j = (F + \\beta H)^{-1} F e_j`, with the Fisher information
:math:`F = A^T \\operatorname{diag}(1 / \\bar y) A` at
:math:`\\bar y = A x + s` and the Hessian :math:`H` of the prior.  Near
voxel :math:`j` both act approximately as convolutions, so in the Fourier
domain

.. math::

    \\hat l^j(k) \\approx \\frac{\\hat F_j(k)}{\\hat F_j(k) + \\beta \\hat H_j(k)},

with the Fourier transforms :math:`\\hat F_j`, :math:`\\hat H_j` of the
columns :math:`F e_j`, :math:`H e_j`.

**Resolution measure.**  In (non-TOF) tomography
:math:`\\hat F_j \\sim 1/|k|` (times the squared MTF of a resolution model).  TOF flattens :math:`\\hat F_j` only at low
frequencies, below :math:`k_\\mathrm{TOF} \\approx 2.5 / \\mathrm{CTR}`
(cycles / mm, CTR in ps: 0.0125 cycles / mm at 200 ps), far below the
frequencies that set a resolution of a few mm (:math:`k_{50} \\approx 0.07`
cycles / mm for 6 mm).  A smoothing prior has :math:`\\hat H_j \\sim |k|^2`,
so around :math:`k_{50}`, :math:`\\hat l \\approx 1/(1 + c |k|^3)`: a sharp
peak on wide tails.  Its
FWHM grows only slowly with :math:`\\beta` and underestimates the blur of
structures.  Instead we quote the FWHM of the Gaussian with the same
**MTF50**, i.e. the same frequency :math:`k_{50}` at which the response
drops to one half (where data and prior have equal weight):
:math:`\\mathrm{FWHM} = 2 \\ln 2 / (\\pi k_{50})`.

Where the response is made close to a Gaussian (a MAP reconstruction with a
Gaussian post-filter), the plain full width at half maximum of its profiles
(``measure="halfmax"``) is the better measure: it is the width one sees, and
the two measures can differ a lot for MAP responses (e.g. 6 mm MTF50 and a
9 mm wide axial profile).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from array_api_compat import device as _device
from array_api_compat import get_namespace

from parallelproj import to_numpy_array
from parallelproj._backend import Array
from parallelproj.operators import LinearOperator

__all__ = [
    "approximate_fisher_diagonal",
    "axial_weight_for_isotropic_resolution",
    "beta_for_target_resolution",
    "gaussian_filter_transfer",
    "halfmax_fwhm",
    "kappa_for_uniform_resolution",
    "lir_spectra",
    "measured_resolution",
    "mtf50_fwhm",
    "post_filter_for_target_resolution",
    "predicted_resolution",
]


def _as_lists(projectors, contaminations):
    # a sequence of operators (list, tuple, LinearOperatorSequence) or a single
    # operator; not isinstance(LinearOperator): reloading parallelproj.operators
    # creates a new class
    if not isinstance(projectors, Sequence):
        projectors, contaminations = [projectors], [contaminations]
    projectors, contaminations = list(projectors), list(contaminations)
    if len(projectors) != len(contaminations):
        raise ValueError("projectors and contaminations must have the same length")
    return projectors, contaminations


def _safe_ratio(xp, num, den):
    ok = den > 0
    return xp.where(ok, num / xp.where(ok, den, xp.ones_like(den)), xp.zeros_like(num))


def approximate_fisher_diagonal(
    projectors: LinearOperator | Sequence[LinearOperator],
    contaminations: Array | Sequence[Array],
    x: Array,
) -> Array:
    """Approximate diagonal of the Fisher information of Poisson data.

    .. math::

        F_{jj} \\approx \\left[A^T \\frac{A 1}{\\bar y}\\right]_j,
        \\qquad \\bar y = A x + s,

    the approximation of :footcite:t:`Fessler1996`: one forward and one back
    projection instead of the exact
    :math:`\\sum_i a_{ij}^2 / \\bar y_i`.

    Parameters
    ----------
    projectors : LinearOperator or sequence of LinearOperator
        The system model :math:`A`, or its subsets :math:`A_k` (the result
        is summed over the subsets).
    contaminations : Array or sequence of Array
        The expected contamination :math:`s` (scatter and randoms), or one
        per subset.
    x : Array
        The image at which :math:`F` is evaluated, usually a smooth
        (pilot) image.  Bins with :math:`\\bar y \\leq 0` are ignored.

    Returns
    -------
    Array
        :math:`F_{jj}`, same shape as ``x``.
    """
    xp = get_namespace(x)
    ops, cons = _as_lists(projectors, contaminations)
    ones = xp.ones_like(x)
    return sum(
        A_k.adjoint(_safe_ratio(xp, A_k(ones), A_k(x) + s_k)) for A_k, s_k in zip(ops, cons)
    )


def kappa_for_uniform_resolution(
    fisher_diagonal: Array,
    x_s: Array | None = None,
    *,
    mask: Array | None = None,
    x_floor: float = 0.1,
    rel_clip: float = 0.1,
) -> Array:
    """Spatially variant prior weights :math:`\\kappa` for uniform resolution.

    For a pairwise prior :math:`\\beta \\sum_j \\sum_{k \\in N_j} w_{jk}
    \\kappa_j \\kappa_k \\phi(x_j, x_k)` the local transfer function
    :math:`\\hat F_j / (\\hat F_j + \\beta \\hat H_j)` (see
    this module) is the same everywhere if the prior
    curvature scales like the Fisher information :footcite:p:`Fessler1996`:

    - **quadratic prior** (``x_s=None``): the curvature is
      :math:`\\propto \\kappa_j^2`, so :math:`\\kappa_j^2 = F_{jj}`;
    - **relative difference prior** (``x_s`` given): its curvature at a
      locally flat image of value :math:`u` is :math:`\\propto \\kappa_j^2 / u`,
      so :math:`\\kappa_j^2 = \\max(x_{s,j}, \\delta \\bar x)\\, F_{jj}`,
      with the mean :math:`\\bar x` of :math:`x_s` in ``mask`` and
      :math:`\\delta` = ``x_floor``.  The floor keeps :math:`\\kappa` finite
      where :math:`x_s \\to 0`; it sets the resolution in cold regions (a
      low floor: the target resolution, but little smoothing of noise in
      cold regions and outside the object).

    :math:`\\kappa^2` is clipped from below at ``rel_clip`` times its median
    in ``mask``, to keep some smoothing outside the object.

    With these :math:`\\kappa`, :math:`\\beta` is unit-free: the same
    :math:`\\beta` gives the same resolution at any count level and
    activity scale.  A scalar :math:`\\kappa_j` cannot correct anisotropy
    (different resolution in different directions): it sets the mean
    resolution only :footcite:p:`Stayman2000`.

    Parameters
    ----------
    fisher_diagonal : Array
        :math:`F_{jj}`, e.g. from :func:`approximate_fisher_diagonal`.
    x_s : Array or None, optional
        Smooth pilot image (e.g. post-smoothed OSEM), for the relative
        difference prior.  ``None`` (default): quadratic prior.
    mask : Array or None, optional
        Boolean mask of the object, for :math:`\\bar x` and the median.
        Default: :math:`x_s > 0.1 \\max x_s` (or :math:`F_{jj} > 0` without
        ``x_s``).
    x_floor : float, optional
        :math:`\\delta \\geq 0` (default 0.1).
    rel_clip : float, optional
        Relative lower clip of :math:`\\kappa^2` (default 0.1, 0 disables).

    Returns
    -------
    Array
        :math:`\\kappa`, same shape as ``fisher_diagonal``.
    """
    xp = get_namespace(fisher_diagonal)
    if x_floor < 0 or rel_clip < 0:
        raise ValueError("x_floor and rel_clip must be >= 0")
    if mask is None:
        mask = (x_s > 0.1 * xp.max(x_s)) if x_s is not None else (fisher_diagonal > 0)
    if not bool(xp.any(mask)):
        raise ValueError("mask is empty")
    k2 = xp.clip(fisher_diagonal, 0, None)
    if x_s is not None:
        x_bar = float(xp.mean(x_s[mask]))
        k2 = xp.clip(x_s, x_floor * x_bar, None) * k2
    if rel_clip > 0:
        med = float(np.median(to_numpy_array(k2[mask])))
        k2 = xp.clip(k2, rel_clip * med, None)
    return xp.sqrt(k2)


def gaussian_filter_transfer(
    shape: Sequence[int],
    voxel_size: Sequence[float],
    fwhm_mm: float | Sequence[float],
    *,
    truncate: float = 4.0,
) -> np.ndarray:
    """Transfer function of the Gaussian filter applied by :class:`.GaussianFilterOperator`.

    The filter with ``sigma`` :math:`= \\mathrm{FWHM} / (2 \\sqrt{2 \\ln 2}\\, v)`
    voxels per axis (voxel size :math:`v`) uses a kernel *sampled* on the
    voxel grid (:func:`scipy.ndimage.gaussian_filter`).  For a FWHM of less
    than about 2.5 voxels its transfer function differs noticeably from the
    continuous Gaussian :math:`\\exp(-(\\pi k\\, \\mathrm{FWHM})^2 / (4 \\ln 2))`:
    it is larger at high frequencies, so the filtered image is sharper than
    the continuous Gaussian predicts (e.g. 0.4 mm for a 6 mm filter with 4 mm
    voxels).  Multiply a predicted transfer function (e.g.
    :math:`\\hat F_j / (\\hat F_j + \\beta \\hat H_j)` from
    :func:`lir_spectra`) with this one to predict the resolution after
    post-filtering.

    Parameters
    ----------
    shape : sequence of int
        Image shape.
    voxel_size : sequence of float
        Voxel size (mm) per axis.
    fwhm_mm : float or sequence of float
        FWHM (mm) of the filter, scalar or per axis (0: no filtering along
        that axis).
    truncate : float, optional
        Kernel half width in standard deviations, as in
        :func:`scipy.ndimage.gaussian_filter` (default 4).

    Returns
    -------
    numpy.ndarray
        Real transfer function (float64), shape ``shape``, in FFT order
        (:func:`numpy.fft.fftfreq`): 1 at :math:`k = 0`.
    """
    from scipy.ndimage import gaussian_filter1d

    ndim = len(shape)
    fwhm = [float(fwhm_mm)] * ndim if np.isscalar(fwhm_mm) else [float(f) for f in fwhm_mm]
    out = np.ones(tuple(shape))
    for ax, (n, vs, f) in enumerate(zip(shape, voxel_size, fwhm)):
        if f <= 0:
            continue
        delta = np.zeros(n)
        delta[n // 2] = 1.0
        kernel = gaussian_filter1d(delta, f / (2 * math.sqrt(2 * math.log(2)) * vs), mode="wrap", truncate=truncate)
        tf = np.real(np.fft.fft(np.fft.ifftshift(kernel)))
        out = out * tf.reshape([-1 if a == ax else 1 for a in range(ndim)])
    return out


def _gaussian_window(shape, voxel_size, fwhm_mm):
    """Gaussian of periodic distance from the origin (NumPy float64)."""
    win = np.ones(shape)
    for ax, (n, vs) in enumerate(zip(shape, voxel_size)):
        r = np.minimum(np.arange(n), n - np.arange(n)) * vs
        g = np.exp(-4 * math.log(2) * (r / fwhm_mm) ** 2)
        win = win * g.reshape([-1 if a == ax else 1 for a in range(len(shape))])
    return win


def lir_spectra(
    projectors: LinearOperator | Sequence[LinearOperator],
    contaminations: Array | Sequence[Array],
    x_s: Array,
    prior,
    voxel: tuple[int, ...],
    voxel_size: Sequence[float],
    *,
    window_fwhm_mm: float | None = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Local Fourier spectra of the Fisher information and the prior Hessian.

    The columns :math:`F e_j` (Fisher information
    :math:`A^T \\operatorname{diag}(1/\\bar y) A` at :math:`\\bar y = A x_s +
    s`: one forward and one back projection) and :math:`H e_j` (Hessian of
    ``prior`` at the uniform image of value :math:`x_{s,j}`, i.e. the
    curvature in a locally flat region) for voxel :math:`j` = ``voxel``,
    moved to the origin and Fourier transformed (:math:`F e_j` tapered with
    a Gaussian window).

    **Window.**  Without TOF, :math:`F e_j` falls off slowly (like
    :math:`1/r` in the transaxial plane); its tails reach the edges of the
    object and of the image, and the FFT wraps them around.  With TOF it
    follows :math:`1/r` only up to about the TOF resolution and then decays
    like a Gaussian (FWHM :math:`\\sqrt{2}` times the TOF FWHM along each
    LOR, 42 mm at 200 ps), so the window matters less.  The Gaussian window (FWHM ``window_fwhm_mm``) makes this a
    *local* Fourier analysis.  (:math:`H e_j` of a pairwise prior is
    compact and is not tapered.)  60 mm predicted the measured resolution of a
    TOF PET scanner within 0.2 to 0.4 mm (example
    ``09_map_target_resolution``); ``None`` disables the window.

    Parameters
    ----------
    projectors : LinearOperator or sequence of LinearOperator
        The system model :math:`A`, or its subsets.
    contaminations : Array or sequence of Array
        The expected contamination :math:`s`, or one per subset.
    x_s : Array
        The image at which :math:`F` and :math:`H` are evaluated (a smooth
        pilot image, or the reconstruction).
    prior : C2Function
        The prior, usually with :math:`\\beta = 1` (``H`` then scales with
        :math:`\\beta`, see :func:`predicted_resolution`).
    voxel : tuple of int
        The voxel :math:`j`.
    voxel_size : sequence of float
        Voxel size (mm) per axis.
    window_fwhm_mm : float or None, optional
        FWHM (mm) of the Gaussian window (default 60).

    Returns
    -------
    tuple of numpy.ndarray
        :math:`\\hat F_j` and :math:`\\hat H_j` (real, clipped at 0, float64,
        image shape, frequency :math:`k = 0` at index 0).
    """
    xp = get_namespace(x_s)
    dev = _device(x_s)
    ops, cons = _as_lists(projectors, contaminations)
    shape = tuple(x_s.shape)
    e_np = np.zeros(shape, dtype=np.float32)
    e_np[tuple(voxel)] = 1.0
    e = xp.asarray(e_np, dtype=x_s.dtype, device=dev)
    fisher = sum(
        A_k.adjoint(_safe_ratio(xp, A_k(e), A_k(x_s) + s_k)) for A_k, s_k in zip(ops, cons)
    )
    u = float(x_s[tuple(voxel)])
    flat = xp.full(shape, u, dtype=x_s.dtype, device=dev)
    hess = prior.hessian_vec_prod(flat, e)
    win = (
        np.ones(shape)
        if window_fwhm_mm is None
        else _gaussian_window(shape, voxel_size, window_fwhm_mm)
    )
    shift = [-int(v) for v in voxel]
    axes = tuple(range(len(shape)))
    return tuple(
        np.clip(
            np.fft.fftn(
                w * np.roll(np.asarray(to_numpy_array(k), dtype=np.float64), shift, axes)
            ).real,
            0,
            None,
        )
        for k, w in ((fisher, win), (hess, 1.0))
    )


def mtf50_fwhm(mtf: np.ndarray, axis_length_mm: float) -> float:
    """FWHM (mm) of the Gaussian with the same MTF50 as ``mtf``.

    :math:`\\mathrm{FWHM} = 2 \\ln 2 / (\\pi k_{50})`, with the frequency
    :math:`k_{50}` (cycles / mm, linear interpolation) at which ``mtf``
    first drops below 1/2.  If ``mtf`` stays above 1/2 up to the highest
    frequency, the value for :math:`k_{50}` = the highest frequency (a
    lower bound of the FWHM) is returned: the resolution is finer than the
    grid can show.

    Parameters
    ----------
    mtf : numpy.ndarray
        1D, normalised to 1 at :math:`k = 0`, sampled at
        :math:`k = 0, 1/L, 2/L, \\ldots`
    axis_length_mm : float
        :math:`L`, the length (mm) of the (zero-padded) signal whose Fourier
        transform ``mtf`` is.

    Returns
    -------
    float
    """
    mtf = np.asarray(mtf, dtype=np.float64)
    k = np.arange(mtf.size) / axis_length_mm
    below = np.nonzero(mtf < 0.5)[0]
    if below.size == 0:
        return 2 * math.log(2) / (math.pi * k[-1])
    i = max(int(below[0]), 1)
    k50 = k[i - 1] + (mtf[i - 1] - 0.5) / max(mtf[i - 1] - mtf[i], 1e-30) * (k[i] - k[i - 1])
    return 2 * math.log(2) / (math.pi * k50)


def halfmax_fwhm(profile: np.ndarray, center: int, spacing: float) -> float:
    """Full width (mm) at half maximum of a 1D profile around ``center``.

    The width at half of ``profile[center]``, with cubic-spline
    interpolation between the samples on both sides (linear interpolation
    overestimates the width of a 5 mm Gaussian sampled at 2 mm by 4 %).  NaN if the profile does not drop
    below half within the array (or ``profile[center] <= 0``).

    Parameters
    ----------
    profile : numpy.ndarray
        1D profile, e.g. through the peak of a response.
    center : int
        Index of the peak.
    spacing : float
        Sample spacing (mm).

    Returns
    -------
    float
    """
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq

    p = np.asarray(profile, dtype=np.float64)
    if not p[center] > 0:
        return float("nan")
    h, w = 0.5 * p[center], 0.0
    spline = CubicSpline(np.arange(p.size), p - h)
    for step in (-1, 1):
        i = center
        while 0 <= i + step < p.size and p[i + step] > h:
            i += step
        j = i + step
        if not 0 <= j < p.size:
            return float("nan")
        w += abs(brentq(spline, min(i, j), max(i, j)) - center)
    return float(w * spacing)


def _halfmax_widths(d: np.ndarray, voxel: Sequence[int], voxel_size: Sequence[float]) -> np.ndarray:
    """halfmax_fwhm of the profiles of d through voxel along every axis"""
    out = []
    for ax, vs in enumerate(voxel_size):
        sl = list(voxel)
        sl[ax] = slice(None)
        out.append(halfmax_fwhm(d[tuple(sl)], voxel[ax], vs))
    return np.array(out)


def _check_measure(measure: str) -> None:
    if measure not in ("mtf50", "halfmax"):
        raise ValueError(f"measure must be 'mtf50' or 'halfmax', not {measure!r}")


def predicted_resolution(
    fisher_spectrum: np.ndarray,
    prior_spectrum: np.ndarray,
    beta: float,
    voxel_size: Sequence[float],
    *,
    post_filter: np.ndarray | None = None,
    measure: str = "mtf50",
) -> np.ndarray:
    """Predicted resolution (mm) per axis of the local impulse response.

    The transfer function :math:`T = \\hat F_j / (\\hat F_j + \\beta \\hat
    H_j)` along each frequency axis, and :func:`mtf50_fwhm` of it: the
    resolution of the reconstruction relative to the true activity.  If the
    system model includes the resolution of the scanner, the reconstruction
    undoes it for :math:`\\beta \\to 0`, and the remaining blur is set by the
    prior.

    Parameters
    ----------
    fisher_spectrum, prior_spectrum : numpy.ndarray
        :math:`\\hat F_j`, :math:`\\hat H_j` from :func:`lir_spectra`.
    beta : float
        Prior strength (relative to the prior used in :func:`lir_spectra`).
    voxel_size : sequence of float
        Voxel size (mm) per axis.
    post_filter : numpy.ndarray or None, optional
        Transfer function of a post-filter applied to the reconstruction
        (e.g. :func:`gaussian_filter_transfer`), same shape and FFT order as
        the spectra; default: none.
    measure : {"mtf50", "halfmax"}, optional
        ``"mtf50"`` (default): :func:`mtf50_fwhm` of :math:`T` along each
        frequency axis.  ``"halfmax"``: :func:`halfmax_fwhm` of the profiles
        through the peak of the predicted response (the inverse FFT of
        :math:`T`), i.e. the width one sees in a profile.  The two agree for a
        Gaussian response, but can differ a lot for a MAP response (e.g. a
        response with 6 mm MTF50 and a 9 mm wide axial profile); use
        ``"halfmax"`` for a response made close to a Gaussian with a
        post-filter.

    Returns
    -------
    numpy.ndarray
        FWHM (mm) per axis.
    """
    _check_measure(measure)
    F, H = fisher_spectrum, prior_spectrum
    T = F / np.maximum(F + beta * H, 1e-30 * F.max())
    if post_filter is not None:
        T = T * post_filter
    if measure == "halfmax":
        r = np.fft.fftshift(np.real(np.fft.ifftn(T)))
        return _halfmax_widths(r, [n // 2 for n in r.shape], voxel_size)
    out = []
    for ax, (n, vs) in enumerate(zip(T.shape, voxel_size)):
        line = T[tuple(slice(None) if a == ax else 0 for a in range(T.ndim))]
        out.append(mtf50_fwhm(line[: n // 2 + 1], n * vs))
    return np.array(out)


def beta_for_target_resolution(
    fisher_spectrum: np.ndarray,
    prior_spectrum: np.ndarray,
    voxel_size: Sequence[float],
    target_fwhm_mm: float,
    *,
    axes: Sequence[int] = (0, 1),
    log10_beta_range: tuple[float, float] = (-8.0, 4.0),
    num_iter: int = 40,
    measure: str = "mtf50",
) -> float:
    """:math:`\\beta` whose predicted resolution is ``target_fwhm_mm``.

    Bisection in :math:`\\log \\beta` on the mean of
    :func:`predicted_resolution` over ``axes`` (default: the transaxial
    axes 0 and 1; the axial resolution is often quite different).

    Parameters
    ----------
    fisher_spectrum, prior_spectrum : numpy.ndarray
        :math:`\\hat F_j`, :math:`\\hat H_j` from :func:`lir_spectra`.
    voxel_size : sequence of float
        Voxel size (mm) per axis.
    target_fwhm_mm : float
        Target resolution (mm).
    axes : sequence of int, optional
        Axes over which the resolution is averaged.
    log10_beta_range : tuple of float, optional
        Search range of :math:`\\log_{10} \\beta`.
    num_iter : int, optional
        Number of bisection steps.
    measure : {"mtf50", "halfmax"}, optional
        Resolution measure, see :func:`predicted_resolution`.

    Returns
    -------
    float
    """
    axes = list(axes)
    lo, hi = log10_beta_range
    for _ in range(num_iter):
        mid = 0.5 * (lo + hi)
        f = predicted_resolution(fisher_spectrum, prior_spectrum, 10**mid, voxel_size, measure=measure)
        if f[axes].mean() < target_fwhm_mm:
            lo = mid
        else:
            hi = mid
    return 10 ** (0.5 * (lo + hi))


def post_filter_for_target_resolution(
    fisher_spectrum: np.ndarray,
    prior_spectrum: np.ndarray,
    beta: float,
    voxel_size: Sequence[float],
    target_fwhm_mm: float,
    *,
    axes: Sequence[int] = (0, 1),
    num_iter: int = 30,
    measure: str = "mtf50",
) -> float:
    """FWHM (mm) of the Gaussian post-filter that gives the target resolution.

    Bisection on the FWHM of the filter of :class:`.GaussianFilterOperator`
    (its transfer function :func:`gaussian_filter_transfer`, not the
    continuous Gaussian) such that the mean of :func:`predicted_resolution`
    over ``axes`` is ``target_fwhm_mm`` after post-filtering.  Returns 0 if
    the predicted resolution is already at or above the target without a
    post-filter.

    Parameters
    ----------
    fisher_spectrum, prior_spectrum : numpy.ndarray
        :math:`\\hat F_j`, :math:`\\hat H_j` from :func:`lir_spectra`.
    beta : float
        Prior strength (relative to the prior used in :func:`lir_spectra`).
    voxel_size : sequence of float
        Voxel size (mm) per axis.
    target_fwhm_mm : float
        Target resolution (mm) after post-filtering.
    axes : sequence of int, optional
        Axes over which the resolution is averaged (default: 0 and 1).
    num_iter : int, optional
        Number of bisection steps.
    measure : {"mtf50", "halfmax"}, optional
        Resolution measure, see :func:`predicted_resolution`.

    Returns
    -------
    float
    """
    axes, shape = list(axes), fisher_spectrum.shape

    def res(fwhm):
        G = gaussian_filter_transfer(shape, voxel_size, fwhm)
        return predicted_resolution(fisher_spectrum, prior_spectrum, beta, voxel_size, post_filter=G, measure=measure)[axes].mean()

    if res(0.0) >= target_fwhm_mm:
        return 0.0
    lo, hi = 0.0, 2.0 * target_fwhm_mm
    for _ in range(num_iter):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if res(mid) < target_fwhm_mm else (lo, mid)
    return 0.5 * (lo + hi)


def axial_weight_for_isotropic_resolution(
    fisher_spectrum: np.ndarray,
    transaxial_prior_spectrum: np.ndarray,
    axial_prior_spectrum: np.ndarray,
    beta: float,
    voxel_size: Sequence[float],
    *,
    weight_range: tuple[float, float] = (1e-3, 1e3),
    num_iter: int = 40,
    measure: str = "mtf50",
) -> float:
    """Weight :math:`g_z` of the axial prior that makes the resolution isotropic.

    For a prior :math:`H_{xy} + g_z H_z` (transaxial and axial neighbour
    pairs, axis 2 axial): bisection in :math:`\\log g_z` such that the
    predicted resolution along axis 2 equals the mean along axes 0 and 1 (at
    the same :math:`g_z`).  Warns if the result is at a limit of
    ``weight_range``: then the axial resolution cannot be made equal to the
    transaxial one, e.g. because the voxels are too coarse along z.

    Parameters
    ----------
    fisher_spectrum : numpy.ndarray
        :math:`\\hat F_j` from :func:`lir_spectra`.
    transaxial_prior_spectrum, axial_prior_spectrum : numpy.ndarray
        :math:`\\hat H_j` of the transaxial and the axial pairs alone.
    beta : float
        Prior strength.
    voxel_size : sequence of float
        Voxel size (mm) per axis.
    weight_range : tuple of float, optional
        Search range of :math:`g_z`.
    num_iter : int, optional
        Number of bisection steps.
    measure : {"mtf50", "halfmax"}, optional
        Resolution measure, see :func:`predicted_resolution`.

    Returns
    -------
    float
    """
    import warnings

    def diff(g):
        r = predicted_resolution(
            fisher_spectrum,
            transaxial_prior_spectrum + g * axial_prior_spectrum,
            beta,
            voxel_size,
            measure=measure,
        )
        return r[2] - r[:2].mean()

    lo, hi = (math.log(w) for w in weight_range)
    for _ in range(num_iter):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if diff(math.exp(mid)) < 0 else (lo, mid)
    g = math.exp(0.5 * (lo + hi))
    if g < 1.01 * weight_range[0] or g > weight_range[1] / 1.01:
        warnings.warn(
            f"axial weight {g:.3g} at a limit of {weight_range}: the axial resolution cannot be made"
            " equal to the transaxial one (voxels too coarse along z?)",
            stacklevel=2,
        )
    return g


def measured_resolution(
    response,
    voxel: tuple[int, ...],
    voxel_size: Sequence[float],
    *,
    box: int = 15,
    nfft: int = 256,
    measure: str = "mtf50",
) -> np.ndarray:
    """Resolution (mm) per axis of a measured response centred at ``voxel``.

    Per axis: the line spread function (sum over the other axes in a box of
    :math:`\\pm` ``box`` voxels around ``voxel``), its (zero-padded) Fourier
    transform, normalised at :math:`k = 0`, and :func:`mtf50_fwhm` of it.
    The response is e.g. the difference of the reconstructions of data with
    and without a small probe at ``voxel`` :footcite:p:`Fessler1996`.
    Other probes must be outside the box.

    Parameters
    ----------
    response : Array or numpy.ndarray
        The response (image).
    voxel : tuple of int
        Centre voxel.
    voxel_size : sequence of float
        Voxel size (mm) per axis.
    box : int, optional
        Half width (voxels) of the box (default 15).
    nfft : int, optional
        FFT length (default 256).
    measure : {"mtf50", "halfmax"}, optional
        ``"mtf50"`` (default): as above.  ``"halfmax"``: :func:`halfmax_fwhm`
        of the profiles through ``voxel`` (``box`` and ``nfft`` unused); see
        :func:`predicted_resolution`.

    Returns
    -------
    numpy.ndarray
        FWHM (mm) per axis.
    """
    _check_measure(measure)
    d = np.asarray(to_numpy_array(response), dtype=np.float64)
    if measure == "halfmax":
        return _halfmax_widths(d, voxel, voxel_size)
    sl = tuple(slice(max(c - box, 0), min(c + box + 1, n)) for c, n in zip(voxel, d.shape))
    d = d[sl]
    out = []
    for ax, vs in enumerate(voxel_size):
        lsf = d.sum(axis=tuple(a for a in range(d.ndim) if a != ax))
        T = np.abs(np.fft.rfft(lsf, nfft))
        out.append(mtf50_fwhm(T / T[0], nfft * vs))
    return np.array(out)
