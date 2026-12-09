"""Tests of SinogramResolutionOperator (sinogram-based, shift-variant resolution model)."""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

import parallelproj.pet_lors as ppl
import parallelproj.pet_scanners as pps
from parallelproj import to_numpy_array
from parallelproj.operators import CompositeLinearOperator
from parallelproj.projectors import RegularPolygonPETProjector

from .config import pytestmark

ORDERS = list(ppl.SinogramSpatialAxisOrder)


def _descriptor(xp, dev, order=ppl.SinogramSpatialAxisOrder.RVP, num_rings=4, span=1):
    scanner = pps.RegularPolygonPETScannerGeometry(
        xp,
        dev,
        radius=65.0,
        num_sides=12,
        num_lor_endpoints_per_side=6,
        lor_spacing=4.0,
        ring_positions=xp.asarray(np.linspace(-6, 6, num_rings), device=dev),
        symmetry_axis=2,
    )
    return ppl.RegularPolygonPETLORDescriptor(
        scanner,
        ppl.Michelogram(num_rings, num_rings - 1, span=span),
        radial_trim=3,
        sinogram_order=order,
    )


def _gaussian_matrix(n: int, sigma, shift=0.0) -> np.ndarray:
    """columns: Gaussian of width sigma[j] centred at j + shift[j], normalised"""
    j = np.arange(n)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (n,))
    shift = np.broadcast_to(np.asarray(shift, dtype=float), (n,))
    k = np.exp(-0.5 * ((j[:, None] - j[None, :] - shift[None, :]) / sigma[None, :]) ** 2)
    return k / k.sum(axis=0, keepdims=True)


def _random_matrix(rng, n: int) -> np.ndarray:
    """dense, asymmetric matrix (tests the transposes in the adjoint)"""
    return rng.random((n, n))


def _segment_kernels(rng, desc):
    groups = ppl.SinogramResolutionOperator.plane_groups_from_segments(desc)
    kernels = [_random_matrix(rng, g.stop - g.start) for g in groups]
    kernels[len(kernels) // 2] = None  # a group without axial blurring
    return groups, kernels


def _x(xp, dev, shape, seed=0):
    return xp.asarray(np.random.default_rng(seed).random(shape), device=dev, dtype=xp.float64)


def _np(a) -> np.ndarray:
    return np.asarray(to_numpy_array(a))


# ---------------------------------------------------------------------------
# adjointness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("num_tof_bins", [None, 5])
def test_adjointness(xp: ModuleType, dev: str, order, num_tof_bins) -> None:
    rng = np.random.default_rng(1)
    desc = _descriptor(xp, dev, order)
    groups, ax_k = _segment_kernels(rng, desc)
    num_classes = 3
    rad_k = np.stack([_random_matrix(rng, desc.num_rad) for _ in range(num_classes)])
    classes = np.arange(desc.num_views) % num_classes

    ops = [
        ppl.SinogramResolutionOperator(
            desc, radial_kernels=xp.asarray(rad_k[0], device=dev), num_tof_bins=num_tof_bins
        ),
        ppl.SinogramResolutionOperator(desc, axial_kernels=ax_k, num_tof_bins=num_tof_bins),
        ppl.SinogramResolutionOperator(
            desc,
            radial_kernels=xp.asarray(rad_k, device=dev),
            view_classes=xp.asarray(classes, device=dev),
            axial_kernels=ax_k,
            plane_groups=groups,
            num_tof_bins=num_tof_bins,
        ),
        # view subset (views not sorted by class)
        ppl.SinogramResolutionOperator(
            desc,
            radial_kernels=xp.asarray(rad_k, device=dev),
            view_classes=xp.asarray(classes, device=dev),
            axial_kernels=ax_k,
            views=xp.asarray(np.arange(1, desc.num_views, 4), device=dev),
            num_tof_bins=num_tof_bins,
        ),
    ]
    for op in ops:
        assert op.in_shape == op.out_shape
        assert op.adjointness_test(xp, dev, dtype=xp.float64), str(op)
        # float32 data with float64 kernels
        assert op.apply(_x(xp, dev, op.in_shape)).shape == op.out_shape


def test_adjointness_tabulated_descriptor(xp: ModuleType, dev: str) -> None:
    """TabulatedSinogramLORDescriptor: no segments, plane groups given explicitly"""
    rng = np.random.default_rng(2)
    reg = _descriptor(xp, dev)
    desc = ppl.TabulatedSinogramLORDescriptor.from_lor_descriptor(reg)
    groups = ppl.SinogramResolutionOperator.plane_groups_from_segments(reg)

    with pytest.raises(ValueError, match="no segment information"):
        ppl.SinogramResolutionOperator(
            desc, axial_kernels=[np.eye(g.stop - g.start) for g in groups]
        )

    op = ppl.SinogramResolutionOperator(
        desc,
        radial_kernels=xp.asarray(_random_matrix(rng, desc.num_rad), device=dev),
        axial_kernels=[_random_matrix(rng, g.stop - g.start) for g in groups],
        plane_groups=groups,
    )
    assert op.adjointness_test(xp, dev, dtype=xp.float64)


def test_adjointness_composed_with_projector(xp: ModuleType, dev: str) -> None:
    """A = R_sino P (TOF), as used in a forward model"""
    import parallelproj.tof as tof

    rng = np.random.default_rng(3)
    desc = _descriptor(xp, dev, num_rings=3)
    proj = RegularPolygonPETProjector(desc, img_shape=(20, 20, 3), voxel_size=(2.0, 2.0, 4.0))
    proj.tof_parameters = tof.TOFParameters(num_tofbins=7, tofbin_width=8.0, sigma_tof=10.0)
    res = ppl.SinogramResolutionOperator(
        desc,
        radial_kernels=xp.asarray(_gaussian_matrix(desc.num_rad, 1.5), device=dev),
        axial_kernels=_segment_kernels(rng, desc)[1],
        num_tof_bins=7,
    )
    assert res.in_shape == proj.out_shape
    a = CompositeLinearOperator((res, proj))
    assert a.adjointness_test(xp, dev, dtype=xp.float32)


# ---------------------------------------------------------------------------
# forward results
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
def test_radial_gaussian_matches_scipy(xp: ModuleType, dev: str, order) -> None:
    """shift-invariant Gaussian == scipy.ndimage.gaussian_filter1d along the radial axis"""
    desc = _descriptor(xp, dev, order)
    sigma = 1.7
    radius = int(4.0 * sigma + 0.5)  # scipy's default truncation
    j = np.arange(desc.num_rad)
    d = j[:, None] - j[None, :]
    w = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    w /= w.sum()
    k = np.where(np.abs(d) <= radius, w[np.clip(d + radius, 0, 2 * radius)], 0.0)

    op = ppl.SinogramResolutionOperator(desc, radial_kernels=xp.asarray(k, device=dev))
    x = _x(xp, dev, op.in_shape)
    ref = gaussian_filter1d(_np(x), sigma, axis=desc.radial_axis_num, mode="constant")
    assert np.allclose(_np(op(x)), ref, atol=1e-12)


def test_view_classes_and_subsets(xp: ModuleType, dev: str) -> None:
    """every view gets the kernel of its class; a view subset gives the same
    result as the full operator restricted to the subset"""
    rng = np.random.default_rng(4)
    desc = _descriptor(xp, dev, ppl.SinogramSpatialAxisOrder.PVR)
    num_classes = 4
    rad_k = np.stack([_random_matrix(rng, desc.num_rad) for _ in range(num_classes)])
    classes = rng.integers(0, num_classes, desc.num_views)
    groups, ax_k = _segment_kernels(rng, desc)
    kw = dict(
        radial_kernels=xp.asarray(rad_k, device=dev),
        view_classes=xp.asarray(classes, device=dev),
        axial_kernels=ax_k,
    )
    full = ppl.SinogramResolutionOperator(desc, **kw)
    x = _x(xp, dev, full.in_shape)
    y = _np(full(x))
    vax = desc.view_axis_num

    # reference: radial matmul per view with the kernel of its class, then axial per group
    xn = np.moveaxis(_np(x), (vax, desc.radial_axis_num, desc.plane_axis_num), (0, 1, 2))
    ref = np.einsum("vij,vjp->vip", rad_k[classes], xn)
    ref = np.concatenate(
        [
            ref[:, :, g] if k is None else np.einsum("ij,vrj->vri", k, ref[:, :, g])
            for g, k in zip(groups, ax_k)
        ],
        axis=2,
    )
    ref = np.moveaxis(ref, (0, 1, 2), (vax, desc.radial_axis_num, desc.plane_axis_num))
    assert np.allclose(y, ref)

    for views in [np.arange(0, desc.num_views, 3), np.array([5, 1, 7, 2])]:
        sub = ppl.SinogramResolutionOperator(desc, views=xp.asarray(views, device=dev), **kw)
        x_sub = xp.take(x, xp.asarray(views, device=dev), axis=vax)
        assert sub.in_shape == tuple(x_sub.shape)
        assert np.allclose(_np(sub(x_sub)), np.take(y, views, axis=vax))


def test_segments_are_not_mixed_and_counts(xp: ModuleType, dev: str) -> None:
    """an impulse stays in the planes of its segment; column-normalised kernels
    preserve counts away from the edges"""
    desc = _descriptor(xp, dev, ppl.SinogramSpatialAxisOrder.VRP)
    groups = ppl.SinogramResolutionOperator.plane_groups_from_segments(desc)
    seg = _np(desc.plane_segment)
    for g in groups:
        assert np.unique(seg[g]).size == 1
    op = ppl.SinogramResolutionOperator(
        desc,
        radial_kernels=xp.asarray(_gaussian_matrix(desc.num_rad, 1.0 + 0.05 * np.arange(desc.num_rad), shift=-0.5), device=dev),
        axial_kernels=[_gaussian_matrix(g.stop - g.start, 0.8) for g in groups],
    )
    for g in groups:
        x = np.zeros(op.in_shape)
        p = (g.start + g.stop) // 2
        x[3, desc.num_rad // 2, p] = 1.0
        y = _np(op(xp.asarray(x, device=dev)))
        planes = np.flatnonzero(np.abs(y).sum(axis=(0, 1)) > 0)
        assert planes.min() >= g.start and planes.max() < g.stop
        assert np.isclose(y.sum(), 1.0)  # counts preserved (no edge losses)
        assert np.all(y >= 0)


def test_identity_and_validation(xp: ModuleType, dev: str) -> None:
    desc = _descriptor(xp, dev)
    n = desc.num_rad
    ident = ppl.SinogramResolutionOperator(desc)
    x = _x(xp, dev, ident.in_shape)
    assert np.array_equal(_np(ident(x)), _np(x))
    assert "identity" in str(ident)

    with pytest.raises(TypeError):
        ppl.SinogramResolutionOperator("not a descriptor")
    with pytest.raises(ValueError, match="num_tof_bins"):
        ppl.SinogramResolutionOperator(desc, num_tof_bins=0)
    with pytest.raises(ValueError, match="radial_kernels must have shape"):
        ppl.SinogramResolutionOperator(desc, radial_kernels=np.eye(n + 1))
    with pytest.raises(ValueError, match="view_classes is required"):
        ppl.SinogramResolutionOperator(desc, radial_kernels=np.stack([np.eye(n)] * 2))
    with pytest.raises(ValueError, match="view_classes must have shape"):
        ppl.SinogramResolutionOperator(
            desc, radial_kernels=np.stack([np.eye(n)] * 2), view_classes=np.zeros(3, dtype=int)
        )
    with pytest.raises(ValueError, match="view_classes must be in"):
        ppl.SinogramResolutionOperator(
            desc,
            radial_kernels=np.stack([np.eye(n)] * 2),
            view_classes=np.full(desc.num_views, 2),
        )
    with pytest.raises(ValueError, match="without radial_kernels"):
        ppl.SinogramResolutionOperator(desc, view_classes=np.zeros(desc.num_views, dtype=int))
    with pytest.raises(ValueError, match="views must be"):
        ppl.SinogramResolutionOperator(desc, views=np.array([desc.num_views]))

    groups = ppl.SinogramResolutionOperator.plane_groups_from_segments(desc)
    eyes = [np.eye(g.stop - g.start) for g in groups]
    with pytest.raises(ValueError, match="without axial_kernels"):
        ppl.SinogramResolutionOperator(desc, plane_groups=groups)
    with pytest.raises(ValueError, match="one axial kernel"):
        ppl.SinogramResolutionOperator(desc, axial_kernels=eyes[:-1])
    with pytest.raises(ValueError, match="must have shape"):
        ppl.SinogramResolutionOperator(desc, axial_kernels=[np.eye(1)] * len(groups))
    with pytest.raises(ValueError, match="contiguous"):
        ppl.SinogramResolutionOperator(
            desc, axial_kernels=eyes[::-1], plane_groups=groups[::-1]
        )
    with pytest.raises(ValueError, match="cover"):
        ppl.SinogramResolutionOperator(desc, axial_kernels=eyes[:-1], plane_groups=groups[:-1])

    # identity kernels: operator is the identity
    op = ppl.SinogramResolutionOperator(
        desc, radial_kernels=xp.asarray(np.eye(n), device=dev), axial_kernels=eyes
    )
    assert np.allclose(_np(op(x)), _np(x))
    assert "radial kernel" in str(op) and "axial kernels" in str(op)
    assert [(g.start, g.stop) for g in op.plane_groups] == [(g.start, g.stop) for g in groups]
    assert op.num_tof_bins is None
    assert op.lor_descriptor is desc
    assert op.radial_kernels.shape == (1, n, n)
    assert op.view_classes.shape == (desc.num_views,)
    assert len(op.axial_kernels) == len(groups)
    assert op.views.shape == (desc.num_views,)
    assert op.xp is not None
    assert op.dev == desc.dev


def test_plane_groups_from_non_contiguous_segments(xp: ModuleType, dev: str) -> None:
    from types import SimpleNamespace

    fake = SimpleNamespace(plane_segment=xp.asarray([0, 0, 1, 1, 0], device=dev))
    with pytest.raises(ValueError, match="not contiguous"):
        ppl.SinogramResolutionOperator.plane_groups_from_segments(fake)
