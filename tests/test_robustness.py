"""Edge cases found in the review before 3.0 (#244)."""

from __future__ import annotations

import warnings
from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
import pytest

import parallelproj.functions as ppf
import parallelproj.operators as ppo
import parallelproj.pet_lors as ppl
import parallelproj.pet_scanners as pps
import parallelproj.projectors as ppp
import parallelproj.tof as pptof
from parallelproj import to_numpy_array

from .config import pytestmark


def test_scale_numpy_complex(xp: ModuleType, dev) -> None:
    """numpy complex scalars keep their imaginary part"""
    A = ppo.MatrixOperator(xp.asarray(np.eye(2), device=dev))
    for value in (np.complex64(1 + 2j), np.complex128(1 + 2j), 1 + 2j):
        A.scale = value
        assert isinstance(A.scale, complex) and A.scale == 1 + 2j
    for value in (np.float32(3.0), np.int64(3), 3):
        A.scale = value
        assert isinstance(A.scale, float) and A.scale == 3.0


def test_vstack_output_dtype(xp: ModuleType, dev) -> None:
    """the stacked output has the common dtype of the pieces"""
    rng = np.random.default_rng(0)
    Mc = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    Mr = rng.normal(size=(2, 4))
    A = ppo.MatrixOperator(xp.asarray(Mc, device=dev))
    B = ppo.MatrixOperator(xp.asarray(Mr, device=dev))
    V = ppo.VstackOperator((A, B))

    x_np = rng.normal(size=4)
    y = to_numpy_array(V(xp.asarray(x_np, device=dev)))
    assert np.iscomplexobj(y)
    assert np.allclose(y, np.concatenate((Mc @ x_np, Mr @ x_np)))

    # adjoint of a real array through the complex operator
    y_np = rng.normal(size=5)
    x = to_numpy_array(V.adjoint(xp.asarray(y_np, device=dev)))
    assert np.allclose(x, Mc.conj().T @ y_np[:3] + Mr.T @ y_np[3:])

    # a complex scale on a real operator
    B.scale = 2j
    y = to_numpy_array(ppo.VstackOperator((B, B))(xp.asarray(x_np, device=dev)))
    assert np.allclose(y, np.concatenate((2j * Mr @ x_np, 2j * Mr @ x_np)))

    # real operators of different precision: float32 input stays float32
    C = ppo.MatrixOperator(xp.asarray(Mr.astype(np.float32), device=dev))
    W = ppo.VstackOperator((C, C))
    x32 = xp.asarray(x_np.astype(np.float32), device=dev)
    assert W(x32).dtype == xp.float32
    assert W.adjoint(W(x32)).dtype == xp.float32
    assert W.abs_apply(x32).dtype == xp.float32
    assert W.abs_adjoint(W(x32)).dtype == xp.float32
    assert W.abs_sq_adjoint(W(x32)).dtype == xp.float32
    assert W.adjointness_test(xp, dev)


def test_norm_degenerate(xp: ModuleType, dev) -> None:
    """a zero operator has norm 0; num_iter must be positive"""
    Z = ppo.MatrixOperator(xp.zeros((3, 3), dtype=xp.float64, device=dev))
    assert Z.norm(xp, dev) == 0.0
    with pytest.raises(ValueError, match="num_iter"):
        Z.norm(xp, dev, num_iter=0)


def test_show_views_off_centre_extent(xp: ModuleType, dev) -> None:
    """the image is drawn where the projector has it"""
    r = xp.linspace(-30, 30, 21, device=dev, dtype=xp.float32)
    phi = xp.linspace(0, 3.0, 4, device=dev, dtype=xp.float32)
    proj = ppp.ParallelViewProjector2D(
        (8, 16), r, phi, 50.0, (0.0, 10.0), (2.0, 3.0)
    )
    img = xp.ones((8, 16), dtype=xp.float32, device=dev)
    fig = proj.show_views(image=img)
    extent = fig.axes[0].get_images()[0].get_extent()
    assert np.allclose(extent, [-1.0, 15.0, 8.5, 56.5])
    plt.close(fig)


def test_show_lor_endpoints_labels(xp: ModuleType, dev) -> None:
    """endpoint labels are plain integers for every array namespace"""
    mod = pps.RegularPolygonPETScannerModule(
        xp, dev, radius=10.0, num_sides=4, num_lor_endpoints_per_side=1,
        lor_spacing=1.0,
    )
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    mod.show_lor_endpoints(ax, annotation_fontsize=4, annotation_offset=10)
    assert sorted(t.get_text() for t in ax.texts) == ["10", "11", "12", "13"]
    plt.close(fig)


def test_listmode_strided_input(xp: ModuleType, dev) -> None:
    """strided 1D arrays work for every array namespace"""
    rng = np.random.default_rng(0)
    n = 12
    xs = rng.uniform(-30, 30, size=(n, 3)).astype(np.float32)
    xe = rng.uniform(-30, 30, size=(n, 3)).astype(np.float32)
    proj = ppp.ListmodePETProjector(
        xp.asarray(xs, device=dev), xp.asarray(xe, device=dev), (6, 6, 6), (5.0, 5.0, 5.0)
    )
    y_np = rng.uniform(size=2 * n).astype(np.float32)
    y_full = xp.asarray(y_np, device=dev)
    ref = to_numpy_array(proj.adjoint(xp.asarray(y_np[::2].copy(), device=dev)))
    assert np.allclose(to_numpy_array(proj.adjoint(y_full[::2])), ref)


def _lm_objective(xp, dev, n, eps):
    rng = np.random.default_rng(0)
    xs = rng.uniform(-30, 30, size=(n, 3)).astype(np.float32)
    xe = rng.uniform(-30, 30, size=(n, 3)).astype(np.float32)
    proj = ppp.ListmodePETProjector(
        xp.asarray(xs, device=dev), xp.asarray(xe, device=dev), (4, 4, 4), (5.0, 5.0, 5.0)
    )
    sens = xp.ones((4, 4, 4), dtype=xp.float32, device=dev)
    contam = xp.full((n,), 0.5, dtype=xp.float32, device=dev)
    return ppf.NegPoissonLogLListmode(proj, sens, contam, 3.0, eps=eps)


@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_listmode_objective_without_events(xp: ModuleType, dev, eps) -> None:
    """an empty event list (empty subset) gives <sens, x> + c"""
    f = _lm_objective(xp, dev, 0, eps)
    x = xp.full((4, 4, 4), 2.0, dtype=xp.float32, device=dev)
    assert f(x) == pytest.approx(2.0 * 64 + 3.0)
    assert np.allclose(to_numpy_array(f.gradient(x)), 1.0)
    assert np.allclose(to_numpy_array(f.hessian_vec_prod(x, x)), 0.0)


def test_listmode_projector_without_events(xp: ModuleType, dev) -> None:
    """zero events: empty forward projection, zero back projection (also TOF)"""
    empty = xp.zeros((0, 3), dtype=xp.float32, device=dev)
    proj = ppp.ListmodePETProjector(empty, empty, (4, 4, 4), (5.0, 5.0, 5.0))
    x = xp.ones((4, 4, 4), dtype=xp.float32, device=dev)
    for tof in (False, True):
        if tof:
            proj.tof_parameters = pptof.TOFParameters(9, 25.0, 24.0)
            proj.event_tofbins = xp.zeros((0,), dtype=xp.int16, device=dev)
            proj.tof = True
        y = proj(x)
        assert tuple(y.shape) == (0,)
        assert float(xp.max(xp.abs(proj.adjoint(y)))) == 0.0


def test_affine_majorizer_cache_follows_dtype(xp: ModuleType, dev) -> None:
    """the cached |A| 1 does not pin the dtype of the first call"""
    rng = np.random.default_rng(0)
    M = rng.uniform(size=(5, 4))
    x_np = rng.uniform(0.5, 1.5, size=4)
    out = {}
    for first in ("float64", "float32"):
        f = ppf.C2AffineObjective(
            ppf.HalfSquaredL2Deviation(),
            ppo.MatrixOperator(xp.asarray(M, device=dev)),
        )
        for name in (first, "float32", "float64"):
            A = ppo.MatrixOperator(xp.asarray(M.astype(name), device=dev))
            f._op = A
            c = f.separable_majorizer_curvature(xp.asarray(x_np.astype(name), device=dev))
            assert str(c.dtype).endswith(name)
            out[name] = to_numpy_array(c)
    assert np.allclose(out["float32"], out["float64"], rtol=1e-5)
    assert np.allclose(out["float64"], np.abs(M).T @ np.abs(M).sum(axis=1))


def test_diagonal_em_preconditioner_rejects_c1_function(xp: ModuleType, dev) -> None:
    """a C1Function without majorizer is not silently called as c(x)"""

    class Linear(ppf.C1Function):
        def _call(self, x):
            return 5.0

        def _gradient(self, x):
            return xp.ones_like(x)

    x = xp.ones((4,), dtype=xp.float64, device=dev)
    with pytest.raises(TypeError, match="C2Function"):
        ppf.diagonal_em_preconditioner(x, x, Linear())
    # a plain callable is still fine
    d = ppf.diagonal_em_preconditioner(x, x, lambda z: 3.0 * xp.ones_like(z))
    assert np.allclose(to_numpy_array(d), 0.25)


def test_rdp_majorizer_non_finite_input(xp: ModuleType, dev) -> None:
    """diverged iterates (inf) do not raise in the table lookup"""
    prior = ppf.RelativeDifferencePrior((4,), eps=1e-3, gamma=2.0, lut_nodes=9)
    x = xp.asarray([1.0, float("inf"), float("inf"), 2.0], dtype=xp.float64, device=dev)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # inf / inf
        c = to_numpy_array(prior.separable_majorizer_curvature(x))
    assert c.shape == (4,)


def test_numpy_integer_arguments(xp: ModuleType, dev) -> None:
    """numpy integers are accepted like Python ints; bool is not an integer"""
    i = np.int64
    mich = ppl.Michelogram(i(4), i(3), span=i(1))
    assert repr(mich) == repr(ppl.Michelogram(4, 3, span=1))
    assert type(mich.num_rings) is int

    scanner = pps.RegularPolygonPETScannerGeometry(
        xp, dev, radius=100.0, num_sides=6, num_lor_endpoints_per_side=4,
        lor_spacing=4.0,
        ring_positions=xp.asarray([0.0, 10.0, 20.0, 30.0], dtype=xp.float32, device=dev),
        symmetry_axis=2,
    )
    fine = ppl.RegularPolygonPETLORDescriptor(
        scanner, mich, radial_trim=i(0), view0_shift=i(1)
    )
    ref = ppl.RegularPolygonPETLORDescriptor(scanner, mich, radial_trim=0, view0_shift=1)

    comp = ppl.SinogramAxialCompressionOperator(fine, i(3), num_tof_bins=i(3))
    assert comp.out_shape == ppl.SinogramAxialCompressionOperator(
        ref, 3, num_tof_bins=3
    ).out_shape
    assert all(type(n) is int for n in comp.out_shape)

    mash = ppl.SinogramMashingOperator(
        fine, i(2), i(2), coarse_radial_trim=i(0), num_tof_bins=i(3)
    )
    assert mash.out_shape == ppl.SinogramMashingOperator(
        ref, 2, 2, coarse_radial_trim=0, num_tof_bins=3
    ).out_shape
    assert all(type(n) is int for n in mash.out_shape)

    sel = ppl.SinogramSegmentSelectionOperator(fine, [0], num_tof_bins=i(3))
    assert all(type(n) is int for n in sel.in_shape)
    tofm = ppl.TOFBinMashingOperator(
        pptof.TOFParameters(9, 25.0, 24.0), (5, 4), i(3)
    )
    assert all(type(n) is int for n in tofm.out_shape)
    assert mich.compression_index_maps(i(3))[0].shape == (mich.num_planes,)

    with pytest.raises(ValueError, match="num_rings"):
        ppl.Michelogram(True, 0)
    with pytest.raises(ValueError, match="view0_shift"):
        ppl.RegularPolygonPETLORDescriptor(scanner, mich, view0_shift=True)
    with pytest.raises(ValueError, match="transaxial_factor"):
        ppl.SinogramMashingOperator(ref, True, 1)
