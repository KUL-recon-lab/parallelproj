"""Input handling and validation of the projectors and TOF parameters (#229)."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as onp
import pytest

import parallelproj.pet_lors as ppl
import parallelproj.pet_scanners as pps
import parallelproj.projectors as ppp
import parallelproj.tof as ppt

from .config import pytestmark

IMG_SHAPE = (20, 20, 5)
VOXEL_SIZE = (4.0, 4.0, 2.66)


def _polygon_projector(xp, dev) -> ppp.RegularPolygonPETProjector:
    scanner = pps.DemoPETScannerGeometry(
        xp, dev, num_rings=3, num_sides=16, radius=180, symmetry_axis=2
    )
    lor_desc = ppl.RegularPolygonPETLORDescriptor(
        scanner, ppl.Michelogram(3, 1, span=1), radial_trim=51
    )
    return ppp.RegularPolygonPETProjector(lor_desc, IMG_SHAPE, VOXEL_SIZE)


def _close(xp, a, b) -> bool:
    """back projections use atomic adds (summation order not deterministic)"""
    return float(xp.max(xp.abs(a - b))) <= 1e-5 * float(xp.max(xp.abs(b)))


def _tof_params() -> ppt.TOFParameters:
    return ppt.TOFParameters(num_tofbins=11, tofbin_width=30.0, sigma_tof=20.0)


def _block_projector(xp, dev, **kwargs) -> ppp.EqualBlockPETProjector:
    blocks = []
    for sign in (1, -1):
        aff = xp.eye(4, device=dev, dtype=xp.float32)
        aff[1, -1] = sign * 10.0
        blocks.append(
            pps.BlockPETScannerModule(
                xp, dev, (2, 2, 2), (4.0, 3.0, 2.0), affine_transformation_matrix=aff
            )
        )
    scanner = pps.ModularizedPETScannerGeometry(blocks)
    lor_desc = ppl.EqualBlockPETLORDescriptor(scanner, xp.asarray([[0, 1]], device=dev))
    return ppp.EqualBlockPETProjector(lor_desc, (14, 10, 3), (1.0, 1.0, 1.0), **kwargs)


def _listmode_projector(xp, dev) -> ppp.ListmodePETProjector:
    proj = _polygon_projector(xp, dev)
    proj.tof_parameters = _tof_params()
    sino = xp.ones(proj.out_shape, dtype=xp.int16, device=dev)
    xs, xe, tb = proj.convert_sinogram_to_listmode(sino)
    # float64 event coordinates are accepted (cast to float32)
    lm = ppp.ListmodePETProjector(
        xp.astype(xs, xp.float64), xp.astype(xe, xp.float64), IMG_SHAPE, VOXEL_SIZE
    )
    lm.tof_parameters = proj.tof_parameters
    lm.event_tofbins = xp.astype(tb, xp.int64)
    lm.tof = True
    return lm


def _parallel_projectors(xp, dev):
    radial = xp.asarray([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=xp.float32, device=dev)
    angles = xp.asarray([0.0, 0.7, 1.4], dtype=xp.float32, device=dev)
    rings = xp.asarray([-1.0, 0.0, 1.0], dtype=xp.float32, device=dev)
    p2 = ppp.ParallelViewProjector2D(
        (4, 4), radial, angles, 6.0, (-1.5, -1.5), (1.0, 1.0)
    )
    p3 = ppp.ParallelViewProjector3D(
        (4, 4, 3),
        radial,
        angles,
        6.0,
        (-1.5, -1.5, -1.0),
        (1.0, 1.0, 1.0),
        rings,
        michelogram=ppl.Michelogram(num_rings=3, max_ring_difference=1, span=1),
    )
    return p2, p3


def _all_projectors(xp, dev):
    poly = _polygon_projector(xp, dev)
    poly_tof = _polygon_projector(xp, dev)
    poly_tof.tof_parameters = _tof_params()
    block = _block_projector(xp, dev, num_chunks=2)
    p2, p3 = _parallel_projectors(xp, dev)
    return {
        "parallel2d": p2,
        "parallel3d": p3,
        "polygon": poly,
        "polygon_tof": poly_tof,
        "block": block,
        "listmode_tof": _listmode_projector(xp, dev),
    }


# ---------------------------------------------------------------------------
# projector inputs


def test_tof_toggle_updates_out_shape(xp, dev) -> None:
    proj = _polygon_projector(xp, dev)
    spatial = proj.out_shape
    proj.tof_parameters = _tof_params()
    assert proj.out_shape == spatial + (11,)

    x = xp.ones(IMG_SHAPE, dtype=xp.float32, device=dev)

    proj.tof = False
    assert proj.out_shape == spatial
    y = proj(x)
    assert tuple(y.shape) == spatial
    assert tuple(proj.adjoint(y).shape) == IMG_SHAPE

    proj.tof = True
    assert proj.out_shape == spatial + (11,)
    y_tof = proj(x)
    assert tuple(y_tof.shape) == spatial + (11,)
    # the TOF bins of a LOR sum to its non-TOF projection (kernel inside FOV)
    assert float(xp.max(xp.abs(xp.sum(y_tof, axis=-1) - y))) < 1e-3 * float(xp.max(y))


def test_projectors_expose_device(xp, dev) -> None:
    """Every projector exposes the device of its arrays as ``dev`` (used by
    the defaults of ``adjointness_test()`` / ``norm()``)."""
    import array_api_compat

    expected = array_api_compat.device(xp.zeros(1, device=dev))
    for name, proj in _all_projectors(xp, dev).items():
        assert hasattr(proj, "dev"), name
        # a device string or object, usable as ``device=``
        assert array_api_compat.device(xp.zeros(1, device=proj.dev)) == expected, name


def test_default_adjointness_test_and_norm(xp, dev) -> None:
    """``adjointness_test()`` / ``norm()`` use float64 by default, which the
    projectors cast to float32."""
    for name, proj in _all_projectors(xp, dev).items():
        assert proj.adjointness_test(rtol=1e-4), name
        n64 = proj.norm(num_iter=10)
        n32 = proj.norm(num_iter=10, dtype=xp.float32)
        assert n64 > 0, name
        assert abs(n64 - n32) <= 1e-2 * n64, name


def test_input_cast_and_contiguous(xp, dev) -> None:
    """float64 and non-contiguous inputs give the same projections as
    C-contiguous float32 inputs."""
    for name, proj in _all_projectors(xp, dev).items():
        rng = onp.random.default_rng(1)
        x_np = rng.random(proj.in_shape).astype(onp.float32)
        y_np = rng.random(proj.out_shape).astype(onp.float32)
        x = xp.asarray(x_np, device=dev)
        y = xp.asarray(y_np, device=dev)

        ref_fwd = proj(x)
        ref_back = proj.adjoint(y)

        assert _close(xp, proj(xp.astype(x, xp.float64)), ref_fwd), name
        assert _close(xp, proj.adjoint(xp.astype(y, xp.float64)), ref_back), name

        # non-contiguous views (transpose of a transposed copy)
        nd = len(proj.in_shape)
        perm = tuple(reversed(range(nd)))
        x_t = xp.permute_dims(
            xp.asarray(onp.ascontiguousarray(onp.transpose(x_np, perm)), device=dev), perm
        )
        assert _close(xp, proj(x_t), ref_fwd), name
        if len(proj.out_shape) > 1:
            md = len(proj.out_shape)
            permy = tuple(reversed(range(md)))
            y_t = xp.permute_dims(
                xp.asarray(onp.ascontiguousarray(onp.transpose(y_np, permy)), device=dev),
                permy,
            )
            assert _close(xp, proj.adjoint(y_t), ref_back), name


def test_input_shape_and_dtype_errors(xp, dev) -> None:
    for name, proj in _all_projectors(xp, dev).items():
        bad_in = tuple(s + 1 for s in proj.in_shape)
        bad_out = tuple(s + 1 for s in proj.out_shape)
        with pytest.raises(ValueError, match="must have shape"):
            proj(xp.ones(bad_in, dtype=xp.float32, device=dev))
        with pytest.raises(ValueError, match="must have shape"):
            proj.adjoint(xp.ones(bad_out, dtype=xp.float32, device=dev))
        with pytest.raises(TypeError, match="must be real"):
            proj(xp.ones(proj.in_shape, dtype=xp.complex64, device=dev))


def test_listmode_event_tofbins(xp, dev) -> None:
    lm = _listmode_projector(xp, dev)
    assert lm.event_tofbins.dtype == xp.int16
    assert lm.event_start_coordinates.dtype == xp.float32
    tb = lm.event_tofbins

    with pytest.raises(TypeError, match="integer dtype"):
        lm.event_tofbins = xp.astype(tb, xp.float32)
    with pytest.raises(ValueError, match="must have shape"):
        lm.event_tofbins = tb[:-1]
    big = xp.astype(tb, xp.int32)
    big[0] = 40000
    with pytest.raises(ValueError, match="int16"):
        lm.event_tofbins = big

    with pytest.raises(ValueError, match=r"\(num_events, 3\)"):
        ppp.ListmodePETProjector(
            xp.ones((4, 2), dtype=xp.float32, device=dev),
            xp.ones((4, 2), dtype=xp.float32, device=dev),
            IMG_SHAPE,
            VOXEL_SIZE,
        )


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2"])
def test_block_num_chunks_validation(xp, dev, bad) -> None:
    with pytest.raises(ValueError, match="num_chunks"):
        _block_projector(xp, dev, num_chunks=bad)
    proj = _block_projector(xp, dev)
    with pytest.raises(ValueError, match="num_chunks"):
        proj.num_chunks = bad


def test_block_num_chunks_results(xp, dev) -> None:
    x = xp.ones((14, 10, 3), dtype=xp.float32, device=dev)
    ref = _block_projector(xp, dev)(x)
    for n in (2, onp.int64(3), 100):
        proj = _block_projector(xp, dev, num_chunks=n)
        assert proj.num_chunks == int(n)
        assert float(xp.max(xp.abs(proj(x) - ref))) < 1e-5


# ---------------------------------------------------------------------------
# TOFParameters


def test_tof_parameters_num_tofbins_is_int(xp, dev) -> None:
    for v in (27, 27.0, onp.int64(27), onp.float32(27.0)):
        p = ppt.TOFParameters(num_tofbins=v, tofbin_width=5.0, sigma_tof=2.0)
        assert p.num_tofbins == 27 and type(p.num_tofbins) is int
    for bad in (27.5, 0, -3, True, float("inf"), float("nan"), "27"):
        with pytest.raises(ValueError, match="num_tofbins"):
            ppt.TOFParameters(num_tofbins=bad, tofbin_width=5.0, sigma_tof=2.0)


@pytest.mark.parametrize("field", ["tofbin_width", "num_sigmas"])
@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 0.0, -1.0, True])
def test_tof_parameters_finite_positive(xp, dev, field, bad) -> None:
    kwargs = dict(num_tofbins=5, tofbin_width=5.0, sigma_tof=2.0)
    kwargs[field] = bad
    with pytest.raises(ValueError, match=field):
        ppt.TOFParameters(**kwargs)


def test_tof_parameters_equality_and_frozen(xp, dev) -> None:
    shape = (3, 4)
    sig = xp.full(shape, 2.0, dtype=xp.float32, device=dev)
    p1 = ppt.TOFParameters(num_tofbins=5, tofbin_width=5.0, sigma_tof=sig)
    p2 = ppt.TOFParameters(
        num_tofbins=5.0, tofbin_width=5, sigma_tof=xp.full(shape, 2.0, dtype=xp.float32, device=dev)
    )
    p3 = ppt.TOFParameters(
        num_tofbins=5, tofbin_width=5.0, sigma_tof=xp.full(shape, 2.5, dtype=xp.float32, device=dev)
    )
    p4 = ppt.TOFParameters(num_tofbins=5, tofbin_width=5.0, sigma_tof=2.0)
    assert p1 == p1
    assert p1 == p2
    assert p1 != p3
    assert p1 != p4
    assert p4 == ppt.TOFParameters(num_tofbins=5, tofbin_width=5.0, sigma_tof=2.0)

    k = ppt.TOFKernel.gaussian(3.0)
    pk = ppt.TOFParameters(num_tofbins=5, tofbin_width=5.0, kernel=k, kernel_scale=2.0)
    assert pk == ppt.TOFParameters(
        num_tofbins=5, tofbin_width=5.0, kernel=ppt.TOFKernel.gaussian(3.0), kernel_scale=2.0
    )
    assert pk != ppt.TOFParameters(
        num_tofbins=5, tofbin_width=5.0, kernel=ppt.TOFKernel.gaussian(2.0), kernel_scale=2.0
    )
    # tabulated kernel vs. Gaussian sigma_tof, and comparison with other types
    assert pk != p4
    assert p4 != pk
    assert p4 != "not TOF parameters"
    assert p4.__eq__(None) is NotImplemented

    with pytest.raises(dataclasses.FrozenInstanceError):
        p4.num_tofbins = 7
    assert dataclasses.replace(p4, num_tofbins=7).num_tofbins == 7


def test_tof_parameters_demo_with_kernel(xp, dev) -> None:
    k = ppt.TOFKernel.gaussian(3.0)
    for fn, nb in ((ppt.get_tof_parameters_G1, 27), (ppt.get_tof_parameters_G2, 29)):
        p = fn(kernel=k, kernel_scale=20.0)
        assert p.sigma_tof is None
        assert p.kernel is k
        assert p.scale == 20.0
        assert p.num_tofbins == nb


def test_tof_window_warning(xp, dev) -> None:
    nmax = ppt.tof_max_window_bins()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = ppt.get_tof_parameters_G1()
        assert p.tof_window_bins <= nmax

    # support 2 * 3 * 20 mm = 120 mm, 1 mm bins -> 122 bins
    with pytest.warns(UserWarning, match="truncated and renormalized"):
        p = ppt.TOFParameters(num_tofbins=200, tofbin_width=1.0, sigma_tof=20.0)
    assert p.tof_window_bins == 122

    # fewer TOF bins than the window: no truncation
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = ppt.TOFParameters(num_tofbins=50, tofbin_width=1.0, sigma_tof=20.0)
    assert p.tof_window_bins == 50

    # per-LOR scales: the largest scale counts
    s = xp.asarray([1.0, 20.0], dtype=xp.float32, device=dev)
    with pytest.warns(UserWarning, match="truncated and renormalized"):
        ppt.TOFParameters(num_tofbins=200, tofbin_width=1.0, sigma_tof=s)


def test_tof_max_window_bins_without_backend(xp, dev, monkeypatch) -> None:
    """the documented default is used if the backend cannot be imported"""
    import sys

    assert ppt.tof_max_window_bins() == 64
    monkeypatch.setitem(sys.modules, "parallelproj_core", None)  # import fails
    assert ppt.tof_max_window_bins() == ppt._DEFAULT_TOF_MAX_WINDOW_BINS == 64
