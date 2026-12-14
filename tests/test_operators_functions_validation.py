"""Regression tests for operator / objective fixes (#230)."""

from __future__ import annotations

import math
import warnings

import numpy as onp
import pytest

import parallelproj.functions as ppf
import parallelproj.operators as ppo
from parallelproj import to_numpy_array

from .config import pytestmark


def _asarray(xp, dev, a, dtype=None):
    return xp.asarray(onp.asarray(a), device=dev, dtype=dtype)


# ---------------------------------------------------------------------------
# GaussianFilterOperator


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"mode": "reflect"},
        {"mode": "grid-mirror"},
        {"mode": "constant"},
        {"mode": "grid-constant"},
        {"mode": "wrap"},
        {"mode": "grid-wrap"},
        {"mode": ["wrap", "constant", "reflect"]},
        {"truncate": 2.0, "order": 0, "cval": 0.0},
        {"radius": 2},
        {"axes": (0, 2), "sigma": (1.3, 2.1)},
    ],
)
def test_gaussian_filter_self_adjoint_modes(xp, dev, kwargs) -> None:
    kwargs = {"sigma": (1.3, 0.7, 2.1), **kwargs}
    op = ppo.GaussianFilterOperator((7, 5, 6), **kwargs)
    assert op.adjointness_test(xp, dev, rtol=1e-10)


@pytest.mark.parametrize(
    "kwargs, err",
    [
        ({"mode": "nearest"}, ValueError),
        ({"mode": "mirror"}, ValueError),
        ({"mode": ["wrap", "nearest"]}, ValueError),
        ({"order": 1}, ValueError),
        ({"order": [0, 2]}, ValueError),
        ({"cval": 1.0}, ValueError),
        ({"output": "float32"}, TypeError),
    ],
)
def test_gaussian_filter_rejects_non_self_adjoint(xp, dev, kwargs, err) -> None:
    with pytest.raises(err):
        ppo.GaussianFilterOperator((7, 5), sigma=1.0, **kwargs)


def test_gaussian_filter_requires_sigma(xp, dev) -> None:
    with pytest.raises(TypeError, match="sigma"):
        ppo.GaussianFilterOperator((7, 5))


# ---------------------------------------------------------------------------
# C2AffineObjective.hessian_diag and is_separable


def test_is_separable_flags(xp, dev) -> None:
    data = _asarray(xp, dev, [1.0, 2.0, 0.0])
    assert ppf.NegPoissonLogL(data).is_separable
    assert ppf.HalfSquaredL2Deviation().is_separable
    assert ppf.LogCosh().is_separable
    prior = ppf.PairwisePrior(ppf.QuadraticPotential(), (6,))
    assert not prior.is_separable
    assert (ppf.HalfSquaredL2Deviation() + ppf.LogCosh()).is_separable
    assert not (ppf.HalfSquaredL2Deviation() + prior).is_separable
    A = ppo.MatrixOperator(_asarray(xp, dev, onp.ones((3, 4))))
    assert not ppf.C2AffineObjective(ppf.HalfSquaredL2Deviation(), A).is_separable


def test_affine_hessian_diag_separable_loss(xp, dev) -> None:
    rng = onp.random.default_rng(0)
    A_np = rng.random((6, 4))
    A = ppo.MatrixOperator(_asarray(xp, dev, A_np))
    data = _asarray(xp, dev, rng.integers(0, 5, 6).astype(onp.float64))
    f = ppf.C2AffineObjective(ppf.NegPoissonLogL(data), A, _asarray(xp, dev, onp.full(6, 0.1)))
    x = _asarray(xp, dev, rng.random(4) + 0.5)
    d = to_numpy_array(f.hessian_diag(x))
    # reference: diagonal from Hessian-vector products with unit vectors
    ref = onp.array(
        [
            float(to_numpy_array(f.hessian_vec_prod(x, _asarray(xp, dev, onp.eye(4)[i])))[i])
            for i in range(4)
        ]
    )
    assert onp.allclose(d, ref, rtol=1e-6)


def test_affine_hessian_diag_non_separable_loss_raises(xp, dev) -> None:
    rng = onp.random.default_rng(0)
    A = ppo.MatrixOperator(_asarray(xp, dev, rng.random((6, 4))))
    x = _asarray(xp, dev, onp.ones(4))
    prior = ppf.PairwisePrior(ppf.QuadraticPotential(), (6,))
    f = ppf.C2AffineObjective(prior, A)
    with pytest.raises(NotImplementedError, match="separable"):
        f.hessian_diag(x)
    # also inside a sum
    with pytest.raises(NotImplementedError, match="separable"):
        (f + ppf.HalfSquaredL2Deviation()).hessian_diag(x)
    # Hessian-vector products and the majorizer curvature stay available
    assert tuple(f.hessian_vec_prod(x, x).shape) == (4,)
    assert tuple(f.separable_majorizer_curvature(x).shape) == (4,)


# ---------------------------------------------------------------------------
# NeighbourDifference with offsets larger than the image


@pytest.mark.parametrize("in_shape", [(2, 8), (1, 8), (3, 2, 5)])
def test_neighbour_difference_large_offsets(xp, dev, in_shape) -> None:
    D = ppo.NeighbourDifference(in_shape, "radius", radius=3)
    x = _asarray(xp, dev, onp.random.default_rng(1).random(in_shape), dtype=xp.float64)
    y = D(x)
    assert tuple(y.shape) == D.out_shape
    assert D.adjointness_test(xp, dev, rtol=1e-10)

    # reference: explicit loop over all pairs inside the image
    x_np = to_numpy_array(x)
    y_np = to_numpy_array(y)
    ref = onp.zeros(D.out_shape)
    for k, o in enumerate(D.offsets):
        for idx in onp.ndindex(*in_shape):
            j = tuple(i + v for i, v in zip(idx, o))
            if all(0 <= a < n for a, n in zip(j, in_shape)):
                ref[(k,) + idx] = x_np[j] - x_np[idx]
    assert onp.allclose(y_np, ref)

    # an offset longer than the image along an axis has no pairs
    for k, o in enumerate(D.offsets):
        if any(abs(v) >= n for v, n in zip(o, in_shape)):
            assert onp.all(y_np[k] == 0)

    # the prior on a thin image works
    prior = ppf.PairwisePrior(ppf.QuadraticPotential(), neighbourhood=D)
    assert math.isfinite(prior(x))


# ---------------------------------------------------------------------------
# NegPoissonLogL with integer counts


@pytest.mark.parametrize("exact", [False, True])
def test_negpoissonlogl_integer_counts(xp, dev, exact) -> None:
    counts = onp.array([0, 1, 3, 2, 0, 7])
    x = _asarray(xp, dev, [0.5, 1.0, 2.0, 2.0, 0.1, 6.0], dtype=xp.float32)
    f_int = ppf.NegPoissonLogL(_asarray(xp, dev, counts, dtype=xp.int32), exact=exact)
    f_flt = ppf.NegPoissonLogL(_asarray(xp, dev, counts, dtype=xp.float32), exact=exact)
    assert xp.isdtype(f_int._data.dtype, "real floating")
    assert math.isclose(f_int(x), f_flt(x), rel_tol=1e-6)
    for a, b in (
        (f_int.gradient(x), f_flt.gradient(x)),
        (f_int.hessian_diag(x), f_flt.hessian_diag(x)),
    ):
        assert onp.allclose(to_numpy_array(a), to_numpy_array(b), rtol=1e-6)
    y = _asarray(xp, dev, [0.2, -0.3, 0.1, 0.4, 0.0, 0.5], dtype=xp.float32)
    assert onp.allclose(
        to_numpy_array(f_int.prox_convex_conj(y, 0.5)),
        to_numpy_array(f_flt.prox_convex_conj(y, 0.5)),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.filterwarnings("ignore:divide by zero")  # log(0): value +inf on purpose
def test_negpoissonlogl_extra_checks_exact_zero_bins(xp, dev) -> None:
    data = _asarray(xp, dev, [0.0, 2.0], dtype=xp.float64)
    f = ppf.NegPoissonLogL(data, exact=True, enable_extra_checks=True)
    with pytest.warns(RuntimeWarning, match="negative values at bins with zero"):
        f(_asarray(xp, dev, [-0.5, 1.0], dtype=xp.float64))
    with pytest.warns(RuntimeWarning, match="positive measured data"):
        f(_asarray(xp, dev, [0.5, 0.0], dtype=xp.float64))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f(_asarray(xp, dev, [0.0, 1.0], dtype=xp.float64))


# ---------------------------------------------------------------------------
# log-cosh accuracy


def test_logcosh_float32_accuracy(xp, dev) -> None:
    n = 10**6
    x = xp.full((n,), 1e-3, dtype=xp.float32, device=dev)
    ref = n * math.log(math.cosh(1e-3))
    assert abs(ppf.LogCosh()(x) - ref) <= 1e-5 * ref
    # weighted and with delta
    w = xp.full((n,), 2.0, dtype=xp.float32, device=dev)
    ref_w = 2 * 0.1 * n * math.log(math.cosh(1e-2))
    assert abs(ppf.LogCosh(delta=0.1, weights=w)(x) - ref_w) <= 1e-5 * ref_w


def test_logcosh_value_range(xp, dev) -> None:
    z = onp.array([0.0, 1e-4, 0.3, 0.999999, 1.0, 1.000001, 3.0, 40.0, 1e4])
    vals = [ppf.LogCosh()(_asarray(xp, dev, [v], dtype=xp.float64)) for v in z]
    ref = [abs(v) + math.log1p(math.exp(-2 * abs(v))) - math.log(2) for v in z]
    # |z| < 1: Taylor series z^2/2 - z^4/12 + z^6/45 - 17 z^8/2520 (+ O(z^10))
    ref[0] = 0.0
    ref[1] = 1e-8 / 2 - 1e-16 / 12 + 1e-24 / 45
    ref[2:4] = [math.log(math.cosh(v)) for v in z[2:4]]  # no cancellation here
    for a, b in zip(vals, ref):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-300)

    pot = ppf.LogCoshPotential(delta=2.0)
    t = _asarray(xp, dev, [-1e-3, 0.0, 1.5, 300.0], dtype=xp.float32)
    phi = to_numpy_array(pot.phi(xp, t))
    ref = 2.0 * onp.log(onp.cosh(onp.array([-1e-3, 0.0, 1.5, 0.0]) / 2.0))
    ref[3] = 2.0 * (150.0 - math.log(2.0))
    assert onp.allclose(phi, ref, rtol=1e-6, atol=0)


def test_logcosh_derivatives_accuracy(xp, dev) -> None:
    """gradient tanh(z), Hessian sech^2(z) and majorizer curvature tanh(z)/z
    keep their relative accuracy for large |z| (1 - tanh^2 is 0 in float32
    from |z| ~ 9)"""
    z = onp.array([-25.0, -9.0, -3.0, -1e-6, 0.0, 1e-3, 0.5, 2.0, 9.0, 12.0, 30.0])
    ref_sech2 = 1.0 / onp.cosh(z) ** 2  # accurate in float64 for these z
    ref_tanh = onp.tanh(z)
    ref_omega = onp.where(z == 0, 1.0, onp.tanh(z) / onp.where(z == 0, 1.0, z))
    delta = 2.0
    for dtype, rtol in ((xp.float32, 2e-5), (xp.float64, 1e-12)):
        x = _asarray(xp, dev, delta * z, dtype=dtype)
        f = ppf.LogCosh(delta=delta)
        assert onp.allclose(to_numpy_array(f.gradient(x)), ref_tanh, rtol=rtol, atol=0)
        hd = to_numpy_array(f.hessian_diag(x))
        assert onp.all(hd > 0)
        assert onp.allclose(hd, ref_sech2 / delta, rtol=rtol, atol=0)
        assert onp.allclose(
            to_numpy_array(f.separable_majorizer_curvature(x)),
            ref_omega / delta,
            rtol=rtol,
            atol=0,
        )
        pot = ppf.LogCoshPotential(delta=delta)
        assert onp.allclose(
            to_numpy_array(pot.d2phi(xp, x)), ref_sech2 / delta, rtol=rtol, atol=0
        )



_GAUSS_SCIPY_CASES = [
    {"sigma": (1.3, 0.7, 2.1)},
    {"sigma": 1.1, "mode": "grid-mirror"},
    {"sigma": 1.1, "mode": "constant"},
    {"sigma": 1.1, "mode": "grid-constant"},
    {"sigma": 1.1, "mode": "wrap"},
    {"sigma": 1.1, "mode": "grid-wrap"},
    {"sigma": (1.3, 0.7, 2.1), "mode": ["wrap", "grid-constant", "reflect"]},
    {"sigma": 1.7, "truncate": 2.0},
    {"sigma": 1.7, "radius": 2},
    {"sigma": (1.7, 0.9), "radius": (1, 3), "axes": (0, 1)},
    {"sigma": (1.3, 2.1), "axes": (0, 2)},
    {"sigma": 1.3, "axes": (-1,), "mode": "grid-constant"},
    {"sigma": (1.3, 0.0, 2.1)},
    {"sigma": 0.0},
]


@pytest.mark.parametrize("kwargs", _GAUSS_SCIPY_CASES)
@pytest.mark.parametrize("dtype", [onp.float32, onp.float64])
def test_separable_gaussian_filter_matches_scipy(xp, dev, kwargs, dtype) -> None:
    # the CuPy code path of GaussianFilterOperator, run on CPU with scipy's
    # correlate1d plugged in (backend independent, so only run once)
    import scipy.ndimage as ndi

    if xp.__name__ != "array_api_compat.numpy":
        pytest.skip("backend-independent check, run for numpy only")
    x = onp.random.default_rng(0).random((7, 5, 6)).astype(dtype)
    ref = ndi.gaussian_filter(x, **kwargs)
    y = ppo._separable_gaussian_filter(x, kwargs, ndi.correlate1d, onp.asarray)
    assert y.dtype == x.dtype
    assert y is not x
    tol = 1e-6 if dtype == onp.float32 else 1e-12
    onp.testing.assert_allclose(y, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("kwargs", _GAUSS_SCIPY_CASES)
def test_gaussian_filter_matches_scipy(xp, dev, kwargs) -> None:
    # every backend (incl. CuPy / PyTorch CUDA) against scipy on the host
    import scipy.ndimage as ndi

    x_np = onp.random.default_rng(1).random((7, 5, 6))
    op = ppo.GaussianFilterOperator(x_np.shape, **kwargs)
    y = op(xp.asarray(x_np, device=dev))
    onp.testing.assert_allclose(
        to_numpy_array(y), ndi.gaussian_filter(x_np, **kwargs), rtol=1e-6, atol=1e-6
    )
