"""NeighbourDifference operator and its use in the priors (#194).

* the operator: offsets of the neighbourhoods (axis, full, radius, explicit,
  restricted axes), "axis" equals FiniteForwardDifference, adjoint and the
  |D| methods agree with the dense matrix, distance weights for
  non-isotropic voxels,
* RelativeDifferencePrior with the full neighbourhood, distance and kappa
  weights: the value equals STIR's 1/2 sum_j sum_{k in N_j} w_jk f(x_j, x_k),
  derivatives, Hessian diagonal and majorizer,
* weighted LogCosh / HalfSquaredL2Deviation priors of neighbour differences.
"""

from __future__ import annotations

import itertools
from types import ModuleType

import numpy as np
import pytest

import parallelproj.functions as ppf
import parallelproj.operators as ppo
from parallelproj import to_numpy_array

from .config import pytestmark

NODES = 9


def _arr(xp, dev, a):
    return xp.asarray(np.asarray(a, dtype=np.float64), device=dev, dtype=xp.float64)


def _np(x) -> np.ndarray:
    return np.asarray(to_numpy_array(x), dtype=np.float64)


def _dense(op, xp, dev) -> np.ndarray:
    n = int(np.prod(op.in_shape))
    cols = []
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        cols.append(_np(op(_arr(xp, dev, e.reshape(op.in_shape)))).ravel())
    return np.stack(cols, axis=1)


# ---------------------------------------------------------------------------
# operator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(5,), (4, 3), (3, 4, 2), (2, 3, 2, 3)])
def test_axis_equals_finite_forward_difference(xp: ModuleType, dev, shape) -> None:
    D = ppo.NeighbourDifference(shape, "axis")
    G = ppo.FiniteForwardDifference(shape)
    rng = np.random.default_rng(0)
    x = _arr(xp, dev, rng.standard_normal(shape))
    assert D.out_shape == G.out_shape
    assert np.allclose(_np(D(x)), _np(G(x)))
    # the adjoint of G ignores the last difference along every axis (always 0)
    assert np.allclose(_np(D.adjoint(D(x))), _np(G.adjoint(G(x))))
    assert np.allclose(_np(D.abs_apply(x)), _np(G.abs_apply(x)))
    assert np.allclose(_np(D.abs_adjoint(G.abs_apply(x))), _np(G.abs_adjoint(G.abs_apply(x))))


@pytest.mark.parametrize("shape", [(5,), (4, 3), (3, 4, 2), (2, 3, 2, 3)])
def test_full_neighbourhood_dense(xp: ModuleType, dev, shape) -> None:
    D = ppo.NeighbourDifference(shape, "full")
    assert D.out_shape[0] == (3 ** len(shape) - 1) // 2
    D.scale = -1.5
    M = _dense(D, xp, dev)
    rng = np.random.default_rng(1)
    x = rng.standard_normal(shape)
    y = rng.standard_normal(D.out_shape)
    assert np.allclose(_np(D.adjoint(_arr(xp, dev, y))).ravel(), M.T @ y.ravel())
    A = np.abs(M)
    assert np.allclose(_np(D.abs_apply(_arr(xp, dev, x))).ravel(), A @ x.ravel())
    assert np.allclose(_np(D.abs_adjoint(_arr(xp, dev, y))).ravel(), A.T @ y.ravel())
    assert np.allclose(_np(D.abs_sq_adjoint(_arr(xp, dev, y))).ravel(), (A**2).T @ y.ravel())
    # every row: x[j + o] - x[j] or 0 outside the image
    D.scale = 1.0
    for k, o in enumerate(D.offsets):
        Dx = _np(D(_arr(xp, dev, x)))[k]
        for j in itertools.product(*map(range, shape)):
            nb = tuple(a + b for a, b in zip(j, o))
            inside = all(0 <= v < n for v, n in zip(nb, shape))
            assert np.isclose(Dx[j], x[nb] - x[j] if inside else 0.0)


def test_neighbourhood_definitions(xp: ModuleType, dev) -> None:
    # radius with non-isotropic voxels
    D = ppo.NeighbourDifference((6, 6), "radius", voxel_size=(1.0, 2.0), radius=2.3)
    assert set(D.offsets) == {(1, 0), (2, 0), (0, 1), (1, 1), (1, -1)}
    assert np.allclose(sorted(D.distances), [1, 2, 2, np.sqrt(5), np.sqrt(5)])
    # explicit offsets: canonical sign, duplicates removed
    E = ppo.NeighbourDifference((4, 4), [(0, -1), (0, 1), (-1, -1), (2, 0)])
    assert set(E.offsets) == {(0, 1), (1, 1), (2, 0)}
    # restricted axes (in-plane neighbours of a 3D image)
    F = ppo.NeighbourDifference((3, 4, 5), "full", axes=(1, 2))
    assert len(F.offsets) == 4 and all(o[0] == 0 for o in F.offsets)
    for bad in (dict(neighbourhood="nope"), dict(neighbourhood="radius"), dict(neighbourhood=[(1,)]),
                dict(voxel_size=(1.0,)), dict(distance_weighting="nope"), dict(neighbourhood=[(0, 0)])):
        with pytest.raises(ValueError):
            ppo.NeighbourDifference((3, 3), **bad)
    with pytest.raises(ValueError):
        ppo.NeighbourDifference((2, 2, 2, 2, 2))


def test_distance_weights(xp: ModuleType, dev) -> None:
    vs = (2.0, 2.0, 3.0)
    for kind, p in (("inverse", 1), ("inverse_squared", 2)):
        D = ppo.NeighbourDifference((3, 4, 5), "full", voxel_size=vs, distance_weighting=kind)
        assert D.ndim == 3 and D.voxel_size == vs
        for o, d, w in zip(D.offsets, D.distances, D.offset_weights):
            assert np.isclose(d, np.linalg.norm(np.asarray(o) * vs))
            assert np.isclose(w, (2.0 / d) ** p)
        x = _arr(xp, dev, np.ones((3, 4, 5)))
        W = _np(D.pair_weights(x))
        mask = _np(D.abs_apply(x)) > 0
        assert W.shape == D.out_shape
        assert np.all(W[~mask] == 0)
        for k, w in enumerate(D.offset_weights):
            assert np.allclose(W[k][mask[k]], w)
    assert ppo.NeighbourDifference((3, 3), "full").offset_weights == (1.0,) * 4


# ---------------------------------------------------------------------------
# priors
# ---------------------------------------------------------------------------


def _stir_rdp(x, gamma, eps, vs, kappa, beta):
    """STIR's RDP: 1/2 sum_j sum_{k in N_j} (d0/d_jk) kappa_j kappa_k f(x_j, x_k), full neighbourhood"""
    d0 = min(vs)
    tot = 0.0
    for j in itertools.product(*map(range, x.shape)):
        for o in itertools.product((-1, 0, 1), repeat=x.ndim):
            if not any(o):
                continue
            k = tuple(a + b for a, b in zip(j, o))
            if not all(0 <= v < n for v, n in zip(k, x.shape)):
                continue
            w = d0 / np.linalg.norm(np.asarray(o) * vs) * kappa[j] * kappa[k]
            a, b = x[j], x[k]
            tot += 0.5 * w * (a - b) ** 2 / (a + b + gamma * abs(a - b) + eps)
    return beta * tot


@pytest.mark.parametrize("gamma", [2.0, 20.0])
def test_rdp_full_neighbourhood(xp: ModuleType, dev, gamma) -> None:
    shape, vs = (4, 3, 3), (2.0, 2.0, 3.0)
    rng = np.random.default_rng(2)
    x = rng.uniform(0.0, 2.0, shape)
    x[0, 0, :] = 0.0
    kappa = rng.uniform(0.5, 1.5, shape)
    D = ppo.NeighbourDifference(shape, "full", voxel_size=vs, distance_weighting="inverse")
    P = ppf.RelativeDifferencePrior(diff_op=D, gamma=gamma, eps=1e-2, beta=1.3, lut_nodes=NODES)
    P.weights = P.kappa_weights(_arr(xp, dev, kappa))
    xa = _arr(xp, dev, x)
    assert np.isclose(P(xa), _stir_rdp(x, gamma, 1e-2, vs, kappa, 1.3), rtol=1e-12)
    # gradient, Hessian-vector product, Hessian diagonal
    v = rng.standard_normal(shape)
    xp_ = rng.uniform(0.2, 2.0, shape)  # no ties
    h = 1e-6
    g = _np(P.gradient(_arr(xp, dev, xp_)))
    fd = np.array([(P(_arr(xp, dev, xp_ + h * e.reshape(shape))) - P(_arr(xp, dev, xp_ - h * e.reshape(shape)))) / (2 * h)
                   for e in np.eye(xp_.size)]).reshape(shape)
    assert np.allclose(g, fd, rtol=1e-5, atol=1e-6 * np.abs(fd).max())
    hv = _np(P.hessian_vec_prod(_arr(xp, dev, xp_), _arr(xp, dev, v)))
    fdh = (_np(P.gradient(_arr(xp, dev, xp_ + h * v))) - _np(P.gradient(_arr(xp, dev, xp_ - h * v)))) / (2 * h)
    assert np.allclose(hv, fdh, rtol=1e-5, atol=1e-6 * np.abs(fdh).max())
    diag = _np(P.hessian_diag(_arr(xp, dev, xp_)))
    ref = np.array([np.sum(e.reshape(shape) * _np(P.hessian_vec_prod(_arr(xp, dev, xp_), _arr(xp, dev, e.reshape(shape)))))
                    for e in np.eye(xp_.size)]).reshape(shape)
    assert np.allclose(diag, ref, rtol=1e-10)
    # majorizer
    fx, gx = P.call_and_gradient(xa)
    gx = _np(gx)
    c = _np(P.separable_majorizer_curvature(xa))
    worst = np.inf
    for _ in range(300):
        z = np.maximum(x + rng.standard_normal(shape) * 10 ** rng.uniform(-3, 0.5), 0)
        d = z - x
        surr = fx + np.sum(gx * d) + 0.5 * np.sum(c * d**2)
        worst = min(worst, (surr - P(_arr(xp, dev, z))) / abs(surr))
    assert worst >= -1e-10


def test_weighted_logcosh_and_quadratic(xp: ModuleType, dev) -> None:
    shape, vs = (4, 5), (1.0, 2.0)
    rng = np.random.default_rng(3)
    D = ppo.NeighbourDifference(shape, "full", voxel_size=vs, distance_weighting="inverse_squared")
    x_np = rng.uniform(0, 3, shape)
    x = _arr(xp, dev, x_np)
    W = D.pair_weights(x)
    Wn = _np(W)
    Dx = _np(D(x))
    # log-cosh: value, derivatives, majorizer
    delta = 0.3
    lc = ppf.LogCosh(delta=delta, beta=0.7, weights=W)
    prior = ppf.C2AffineObjective(lc, D)
    ref = 0.7 * delta * np.sum(Wn * np.log(np.cosh(Dx / delta)))
    assert np.isclose(prior(x), ref, rtol=1e-10)
    v = rng.standard_normal(shape)
    h = 1e-6
    fd = np.array([(prior(_arr(xp, dev, x_np + h * e.reshape(shape))) - prior(_arr(xp, dev, x_np - h * e.reshape(shape)))) / (2 * h)
                   for e in np.eye(x_np.size)]).reshape(shape)
    assert np.allclose(_np(prior.gradient(x)), fd, rtol=1e-5, atol=1e-7)
    fdh = (_np(prior.gradient(_arr(xp, dev, x_np + h * v))) - _np(prior.gradient(_arr(xp, dev, x_np - h * v)))) / (2 * h)
    assert np.allclose(_np(prior.hessian_vec_prod(x, _arr(xp, dev, v))), fdh, rtol=1e-5, atol=1e-7)
    diag = _np(prior.hessian_diag(x))
    ref_d = np.array([np.sum(e.reshape(shape) * _np(prior.hessian_vec_prod(x, _arr(xp, dev, e.reshape(shape)))))
                      for e in np.eye(x_np.size)]).reshape(shape)
    assert np.allclose(diag, ref_d, rtol=1e-10)
    fx, gx = prior.call_and_gradient(x)
    c = _np(prior.separable_majorizer_curvature(x))
    assert np.all(c >= diag * (1 - 1e-12))
    for _ in range(200):
        z = x_np + rng.standard_normal(shape) * 10 ** rng.uniform(-3, 1)
        d = z - x_np
        assert prior(_arr(xp, dev, z)) <= fx + np.sum(_np(gx) * d) + 0.5 * np.sum(c * d**2) + 1e-10 * abs(fx)
    # quadratic with the same weights
    q = ppf.C2AffineObjective(ppf.HalfSquaredL2Deviation(_arr(xp, dev, np.zeros(D.out_shape)), weights=W), D)
    assert np.isclose(q(x), 0.5 * np.sum(Wn * Dx**2), rtol=1e-12)
