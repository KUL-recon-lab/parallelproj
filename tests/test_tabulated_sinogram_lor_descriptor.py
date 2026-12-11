"""TabulatedSinogramLORDescriptor: tabulated (separable) sinogram LORs (#208).

The descriptor tabulated from a RegularPolygonPETLORDescriptor must reproduce
its LORs bin by bin (all sinogram orders, symmetry axes, view subsets, span > 1)
and give identical non-TOF / TOF projections with the RegularPolygonPETProjector.
"""

from __future__ import annotations

from copy import copy
from types import ModuleType

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import parallelproj.pet_lors as ppl  # noqa: E402
import parallelproj.pet_scanners as pps  # noqa: E402
import parallelproj.projectors as ppp  # noqa: E402
import parallelproj.tof as ppt  # noqa: E402
from parallelproj import to_numpy_array  # noqa: E402

from .config import pytestmark  # noqa: E402, F401

# the odd-sided (17) test scanner is intentional (generic geometry); silence
# the descriptor's warning about the asymmetric radial range
pytestmark = [
    pytestmark,
    pytest.mark.filterwarnings("ignore:the scanner has an odd number of sides"),
]

ORDERS = list(ppl.SinogramSpatialAxisOrder)


def _regular_descriptor(xp, dev, symmetry_axis=2, sinogram_order=ppl.SinogramSpatialAxisOrder.RVP, span=3):
    scanner = pps.DemoPETScannerGeometry(xp, dev, num_rings=5, num_sides=17, radius=180, symmetry_axis=symmetry_axis)
    return ppl.RegularPolygonPETLORDescriptor(
        scanner,
        ppl.Michelogram(scanner.num_rings, 3, span=span),
        radial_trim=51,
        sinogram_order=sinogram_order,
    )


def _image_geometry(symmetry_axis):
    shape = [37, 37, 37]
    vox = [4.0, 4.0, 4.0]
    shape[symmetry_axis], vox[symmetry_axis] = 9, 2.66
    return tuple(shape), tuple(vox)


@pytest.mark.parametrize("symmetry_axis", [0, 1, 2])
@pytest.mark.parametrize("sinogram_order", ORDERS)
def test_from_lor_descriptor_reproduces_lors(xp: ModuleType, dev: str, symmetry_axis, sinogram_order) -> None:
    reg = _regular_descriptor(xp, dev, symmetry_axis, sinogram_order)
    tab = ppl.TabulatedSinogramLORDescriptor.from_lor_descriptor(reg)

    assert tab.sinogram_order is sinogram_order
    assert tab.symmetry_axis == symmetry_axis
    assert tab.spatial_sinogram_shape == reg.spatial_sinogram_shape
    assert (tab.num_views, tab.num_rad, tab.num_planes) == (reg.num_views, reg.num_rad, reg.num_planes)
    assert tab.scanner is None
    assert isinstance(str(tab), str)

    for views in (None, xp.asarray([0, 3, 7], device=dev)):
        for a, b in zip(reg.get_lor_coordinates(views), tab.get_lor_coordinates(views)):
            assert a.shape == b.shape
            np.testing.assert_allclose(to_numpy_array(b), to_numpy_array(a), rtol=0, atol=1e-4)


@pytest.mark.parametrize("target_order", [ppl.SinogramSpatialAxisOrder.VRP, ppl.SinogramSpatialAxisOrder.PVR])
def test_other_sinogram_order_is_a_permutation(xp: ModuleType, dev: str, target_order) -> None:
    reg = _regular_descriptor(xp, dev, sinogram_order=ppl.SinogramSpatialAxisOrder.RVP)
    tab = ppl.TabulatedSinogramLORDescriptor.from_lor_descriptor(reg, sinogram_order=target_order)
    xs_reg, _ = reg.get_lor_coordinates()
    xs_tab, _ = tab.get_lor_coordinates()
    perm = tuple("RVP".index(c) for c in target_order.name) + (3,)
    np.testing.assert_allclose(
        to_numpy_array(xs_tab), np.transpose(to_numpy_array(xs_reg), perm), rtol=0, atol=1e-4
    )


@pytest.mark.parametrize("symmetry_axis", [0, 2])
@pytest.mark.parametrize("tof", [False, True])
def test_projections_equal_regular_polygon(xp: ModuleType, dev: str, symmetry_axis, tof) -> None:
    reg = _regular_descriptor(xp, dev, symmetry_axis, ppl.SinogramSpatialAxisOrder.RVP)
    tab = ppl.TabulatedSinogramLORDescriptor.from_lor_descriptor(reg)
    img_shape, vox = _image_geometry(symmetry_axis)

    proj_reg = ppp.RegularPolygonPETProjector(reg, img_shape, vox)
    proj_tab = ppp.RegularPolygonPETProjector(tab, img_shape, vox)
    if tof:
        tp = ppt.TOFParameters(num_tofbins=7, tofbin_width=20.0, sigma_tof=15.0)
        proj_reg.tof_parameters = tp
        proj_tab.tof_parameters = tp
    assert proj_tab.out_shape == proj_reg.out_shape

    rng = np.random.default_rng(1)
    x = xp.asarray(rng.random(img_shape), dtype=xp.float32, device=dev)
    y = xp.asarray(rng.random(proj_reg.out_shape), dtype=xp.float32, device=dev)

    for p_reg, p_tab in ((proj_reg, proj_tab), (copy(proj_reg), copy(proj_tab))):
        if p_reg is not proj_reg:  # view subset
            p_reg.views = xp.asarray([1, 4, 9], device=dev)
            p_tab.views = xp.asarray([1, 4, 9], device=dev)
            y = xp.asarray(rng.random(p_reg.out_shape), dtype=xp.float32, device=dev)
        fr, ft = to_numpy_array(p_reg(x)), to_numpy_array(p_tab(x))
        np.testing.assert_allclose(ft, fr, rtol=1e-4, atol=1e-4 * np.abs(fr).max())
        br, bt = to_numpy_array(p_reg.adjoint(y)), to_numpy_array(p_tab.adjoint(y))
        np.testing.assert_allclose(bt, br, rtol=1e-4, atol=1e-4 * np.abs(br).max())

        # adjointness of the tabulated projector
        lhs = float(np.sum(to_numpy_array(p_tab(x)) * to_numpy_array(y)))
        rhs = float(np.sum(to_numpy_array(x) * to_numpy_array(p_tab.adjoint(y))))
        assert lhs == pytest.approx(rhs, rel=1e-4)

    assert np.array_equal(to_numpy_array(proj_tab.fov_mask()), to_numpy_array(proj_reg.fov_mask()))


def test_view_subsets_and_layout(xp: ModuleType, dev: str) -> None:
    reg = _regular_descriptor(xp, dev, sinogram_order=ppl.SinogramSpatialAxisOrder.VRP)
    tab = ppl.TabulatedSinogramLORDescriptor.from_lor_descriptor(reg)
    for num_dim in (3, 4):
        v_reg, s_reg = reg.get_distributed_views_and_slices(4, num_dim)
        v_tab, s_tab = tab.get_distributed_views_and_slices(4, num_dim)
        assert s_tab == s_reg
        for a, b in zip(v_reg, v_tab):
            assert np.array_equal(to_numpy_array(a), to_numpy_array(b))
    assert (tab.view_axis_num, tab.radial_axis_num, tab.plane_axis_num) == (0, 1, 2)


def test_tabulated_tables_and_defaults(xp: ModuleType, dev: str) -> None:
    # two views, three radial bins, two planes, symmetry axis 2
    ts = np.zeros((2, 3, 2), dtype=np.float32)
    te = np.zeros((2, 3, 2), dtype=np.float32)
    ts[..., 0], te[..., 0] = -100.0, 100.0
    ts[..., 1] = te[..., 1] = np.arange(3)[None, :] * 2.0 + np.arange(2)[:, None] * 10.0
    tab = ppl.TabulatedSinogramLORDescriptor(
        xp, dev, ts, te, plane_start_z=[0.0, -1.0], plane_end_z=[0.0, 1.0]
    )
    assert tab.sinogram_order is ppl.SinogramSpatialAxisOrder.VRP  # default
    assert tab.spatial_sinogram_shape == (2, 3, 2)
    xs, xe = tab.get_lor_coordinates()
    xs, xe = to_numpy_array(xs), to_numpy_array(xe)
    # bin (view 1, radial 2, plane 1)
    np.testing.assert_allclose(xs[1, 2, 1], [-100.0, 14.0, -1.0])
    np.testing.assert_allclose(xe[1, 2, 1], [100.0, 14.0, 1.0])
    # symmetry axis 0: the transaxial coordinates go to axes 1 and 2
    tab0 = ppl.TabulatedSinogramLORDescriptor(
        xp, dev, ts, te, plane_start_z=[0.0, -1.0], plane_end_z=[0.0, 1.0], symmetry_axis=0
    )
    xs0, _ = tab0.get_lor_coordinates()
    np.testing.assert_allclose(to_numpy_array(xs0)[1, 2, 1], [-1.0, -100.0, 14.0])


def test_invalid_input(xp: ModuleType, dev: str) -> None:
    ts = np.zeros((2, 3, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        ppl.TabulatedSinogramLORDescriptor(xp, dev, ts[..., 0], ts[..., 0], [0.0], [0.0])
    with pytest.raises(ValueError):
        ppl.TabulatedSinogramLORDescriptor(xp, dev, ts, ts[:1], [0.0], [0.0])
    with pytest.raises(ValueError):
        ppl.TabulatedSinogramLORDescriptor(xp, dev, ts, ts, [0.0, 1.0], [0.0])
    with pytest.raises(ValueError):
        ppl.TabulatedSinogramLORDescriptor(xp, dev, ts, ts, [0.0], [0.0], symmetry_axis=3)
    with pytest.raises(TypeError):
        ppl.TabulatedSinogramLORDescriptor(xp, dev, ts, ts, [0.0], [0.0], sinogram_order="VRP")


def test_regular_polygon_only_methods_and_plotting(xp: ModuleType, dev: str) -> None:
    reg = _regular_descriptor(xp, dev, span=1)
    tab = ppl.TabulatedSinogramLORDescriptor.from_lor_descriptor(reg)
    img_shape, vox = _image_geometry(2)
    proj = ppp.RegularPolygonPETProjector(tab, img_shape, vox)
    sino = xp.ones(proj.out_shape, dtype=xp.int32, device=dev)
    with pytest.raises(NotImplementedError):
        proj.convert_sinogram_to_crystal_index_events(sino)
    with pytest.raises(NotImplementedError):
        proj.convert_sinogram_to_listmode(sino)

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    tab.show_lor_endpoints(ax, views=xp.asarray([0, 1], device=dev))
    proj.show_geometry(ax)
    plt.close(fig)


def test_table_accessors(xp: ModuleType, dev: str) -> None:
    reg = _regular_descriptor(xp, dev, sinogram_order=ppl.SinogramSpatialAxisOrder.RVP)
    tab = ppl.TabulatedSinogramLORDescriptor.from_lor_descriptor(reg)
    assert tuple(tab.transaxial_start.shape) == (reg.num_views, reg.num_rad, 2)
    assert tuple(tab.transaxial_end.shape) == (reg.num_views, reg.num_rad, 2)
    np.testing.assert_allclose(to_numpy_array(tab.plane_start_z), to_numpy_array(reg.start_plane_z), atol=1e-4)
    np.testing.assert_allclose(to_numpy_array(tab.plane_end_z), to_numpy_array(reg.end_plane_z), atol=1e-4)
    # the transaxial tables are the in-plane coordinates of plane 0 (symmetry axis 2: axes 0 and 1)
    xs, xe = reg.get_lor_coordinates()  # RVP: (radial, view, plane, 3)
    np.testing.assert_allclose(
        to_numpy_array(tab.transaxial_start), np.transpose(to_numpy_array(xs)[:, :, 0, :2], (1, 0, 2)), atol=1e-4
    )
    np.testing.assert_allclose(
        to_numpy_array(tab.transaxial_end), np.transpose(to_numpy_array(xe)[:, :, 0, :2], (1, 0, 2)), atol=1e-4
    )
