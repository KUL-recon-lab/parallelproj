"""Relative difference prior and its separable majorizer (#192).

* value, gradient, Hessian-vector product and Hessian diagonal of
  :class:`RelativeDifferencePrior` agree with a brute-force loop over the
  neighbour pairs / finite differences (with pair weights and ``beta``),
* ``separable_majorizer_curvature`` majorizes the prior for random points and
  steps (also at exact zeros, for small eps and large gamma) and dominates the
  Hessian diagonal, while :math:`2\\,\\mathrm{diag}(H)` does not majorize,
* MAP-EM with the majorizer decreases the objective monotonically,
* :func:`diagonal_em_preconditioner`: floor, mask, curvature arguments.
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

SHAPE = (5, 4)
NODES = 9  # small tables keep the tests fast (the margin adapts)


def _arr(xp, dev, a):
    return xp.asarray(np.asarray(a, dtype=np.float64), device=dev, dtype=xp.float64)


def _np(x) -> np.ndarray:
    return np.asarray(to_numpy_array(x), dtype=np.float64)


def _pairs(shape):
    """all axis-neighbour pairs (k, j) with k = j + e_d, as (d, j, k) index tuples"""
    for d in range(len(shape)):
        for j in itertools.product(*map(range, shape)):
            k = list(j)
            k[d] += 1
            if k[d] < shape[d]:
                yield d, j, tuple(k)


def _rdp_brute(x, gamma, eps, w, beta):
    s = 0.0
    for d, j, k in _pairs(x.shape):
        a, b = x[k], x[j]
        s += w[(d,) + j] * (a - b) ** 2 / (a + b + gamma * abs(a - b) + eps)
    return beta * s


def _image(rng, zeros=True):
    x = rng.uniform(0.0, 2.0, SHAPE)
    if zeros:
        x[0, :2] = 0.0  # a pair of zeros
        x[3, 2] = 0.0  # an isolated zero
        x[2, 1] = 6.0  # a hot voxel
    return x


@pytest.mark.parametrize("gamma", [0.0, 2.0, 20.0])
def test_value_gradient(xp: ModuleType, dev, gamma) -> None:
    rng = np.random.default_rng(0)
    w = rng.uniform(0.5, 2.0, (2,) + SHAPE)
    eps, beta = 1e-2, 1.7
    P = ppf.RelativeDifferencePrior(SHAPE, gamma=gamma, eps=eps, weights=_arr(xp, dev, w), beta=beta, lut_nodes=NODES)
    x = _image(rng)
    assert np.isclose(P(_arr(xp, dev, x)), _rdp_brute(x, gamma, eps, w, beta), rtol=1e-12)
    # gradient: central differences of the brute-force value (no ties are crossed for h << eps)
    h = 1e-7
    fd = np.zeros(SHAPE)
    for i in np.ndindex(SHAPE):
        e = np.zeros(SHAPE)
        e[i] = h
        fd[i] = (_rdp_brute(x + e, gamma, eps, w, beta) - _rdp_brute(np.maximum(x - e, 0), gamma, eps, w, beta)) / (
            h + min(h, x[i])
        )
    v, g = P.call_and_gradient(_arr(xp, dev, x))
    assert np.isclose(v, P(_arr(xp, dev, x)))
    # one-sided differences at the zero voxels: error ~ h f'' ~ h / eps
    assert np.allclose(_np(g), fd, rtol=1e-5, atol=1e-4 * np.abs(fd).max())
    assert np.allclose(_np(P.gradient(_arr(xp, dev, x))), _np(g))


@pytest.mark.parametrize("gamma", [0.0, 2.0, 20.0])
def test_hessian(xp: ModuleType, dev, gamma) -> None:
    rng = np.random.default_rng(1)
    w = rng.uniform(0.5, 2.0, (2,) + SHAPE)
    P = ppf.RelativeDifferencePrior(SHAPE, gamma=gamma, eps=1e-2, weights=_arr(xp, dev, w), beta=0.8, lut_nodes=NODES)
    x = rng.uniform(0.1, 2.0, SHAPE)  # no ties: the Hessian is continuous there
    v = rng.standard_normal(SHAPE)
    hv = _np(P.hessian_vec_prod(_arr(xp, dev, x), _arr(xp, dev, v)))
    h = 1e-6
    fd = (_np(P.gradient(_arr(xp, dev, x + h * v))) - _np(P.gradient(_arr(xp, dev, x - h * v)))) / (2 * h)
    assert np.allclose(hv, fd, rtol=1e-6, atol=1e-7 * np.abs(fd).max())
    diag = _np(P.hessian_diag(_arr(xp, dev, x)))
    ref = np.array(
        [
            np.sum(e.reshape(SHAPE) * _np(P.hessian_vec_prod(_arr(xp, dev, x), _arr(xp, dev, e.reshape(SHAPE)))))
            for e in np.eye(x.size)
        ]
    ).reshape(SHAPE)
    assert np.allclose(diag, ref, rtol=1e-10)
    assert np.all(diag >= 0)


@pytest.mark.parametrize("gamma,eps", [(0.0, 1e-3), (2.0, 1e-3), (2.0, 1e-6), (20.0, 1e-4)])
def test_majorizer(xp: ModuleType, dev, gamma, eps) -> None:
    rng = np.random.default_rng(2)
    w = rng.uniform(0.0, 2.0, (2,) + SHAPE)
    P = ppf.RelativeDifferencePrior(SHAPE, gamma=gamma, eps=eps, weights=_arr(xp, dev, w), beta=1.3, lut_nodes=NODES)
    for trial in range(4):
        x = _image(rng, zeros=trial % 2 == 0) * 10 ** rng.uniform(-2, 2)
        xa = _arr(xp, dev, x)
        fx, gx = P.call_and_gradient(xa)
        gx = _np(gx)
        c = _np(P.separable_majorizer_curvature(xa))
        assert np.all(c >= _np(P.hessian_diag(xa)) * (1 - 1e-12))
        worst = np.inf
        for _ in range(300):
            z = np.maximum(x + rng.standard_normal(SHAPE) * x.mean() * 10 ** rng.uniform(-4, 1), 0)
            if rng.uniform() < 0.3:
                z[rng.uniform(size=SHAPE) < 0.3] = 0.0  # steps to exact zeros
            d = z - x
            surr = fx + np.sum(gx * d) + 0.5 * np.sum(c * d**2)
            worst = min(worst, (surr - P(_arr(xp, dev, z))) / max(abs(surr), 1e-300))
        assert worst >= -1e-10, worst


def test_two_hessian_diag_is_not_a_majorizer(xp: ModuleType, dev) -> None:
    """a hot voxel next to a zero: 2 diag(H) is ~0 there, the prior is not majorized"""
    P = ppf.RelativeDifferencePrior((3,), gamma=2.0, eps=1e-4, lut_nodes=NODES)
    x = np.array([0.0, 1.0, 0.0])
    xa = _arr(xp, dev, x)
    fx, g = P.call_and_gradient(xa)
    c2 = 2 * _np(P.hessian_diag(xa))
    c = _np(P.separable_majorizer_curvature(xa))
    assert c2[1] < 1e-6 * c[1]
    # step of the hot voxel towards its neighbours
    z = np.array([0.0, 0.2, 0.0])
    d = z - x
    rz = P(_arr(xp, dev, z))
    assert rz > fx + np.sum(_np(g) * d) + 0.5 * np.sum(c2 * d**2)
    assert rz <= fx + np.sum(_np(g) * d) + 0.5 * np.sum(c * d**2)


def test_map_em_monotone(xp: ModuleType, dev) -> None:
    """MAP-EM (De Pierro) with the majorizer never increases the objective"""
    rng = np.random.default_rng(3)
    shape = (8, 7)
    x_true = np.zeros(shape)
    x_true[1:-1, 1:-1] = 1.0
    x_true[3:5, 2:4] = 6.0
    sens = np.linspace(0.05, 1.0, shape[0])[:, None] * np.ones(shape)
    A = ppo.ElementwiseMultiplicationOperator(_arr(xp, dev, 3.0 * sens))
    s = 0.2 * 3.0 * sens
    y = rng.poisson(3.0 * sens * x_true + s).astype(float)
    data = ppf.C2AffineObjective(ppf.NegPoissonLogL(_arr(xp, dev, y)), A, _arr(xp, dev, s))
    prior = ppf.RelativeDifferencePrior(shape, gamma=20.0, eps=1e-4, beta=30.0, lut_nodes=NODES)
    sens_img = A.adjoint(xp.ones(shape, dtype=xp.float64, device=dev))
    x = _arr(xp, dev, np.maximum(y - s, 0.0) / (3.0 * sens) + 1e-3)  # noisy start
    obj = [data(x) + prior(x)]
    for _ in range(30):
        x_em = x * (sens_img - data.gradient(x)) / sens_img
        c = prior.separable_majorizer_curvature(x)
        b = sens_img + prior.gradient(x) - c * x
        sq = xp.sqrt(b**2 + 4 * c * sens_img * x_em)
        x = xp.where(b > 0, 2 * sens_img * x_em / (b + sq), (sq - b) / (2 * c))
        obj.append(data(x) + prior(x))
    obj = np.array(obj)
    assert np.all(np.diff(obj) <= 1e-12 * np.abs(obj[1:]))


def test_kappa_weights_and_validation(xp: ModuleType, dev) -> None:
    rng = np.random.default_rng(4)
    kappa = rng.uniform(0.5, 2.0, SHAPE)
    P = ppf.RelativeDifferencePrior(SHAPE, eps=1e-3, lut_nodes=NODES)
    w = _np(P.kappa_weights(_arr(xp, dev, kappa)))
    ref = np.zeros((2,) + SHAPE)
    for d, j, k in _pairs(SHAPE):
        ref[(d,) + j] = kappa[j] * kappa[k]
    assert np.allclose(w, ref)
    x = _arr(xp, dev, rng.uniform(0, 1, SHAPE))
    v0 = P(x)
    P.weights = P.kappa_weights(_arr(xp, dev, kappa))
    assert np.isclose(P(x), _rdp_brute(_np(x), 2.0, 1e-3, ref, 1.0))
    assert not np.isclose(P(x), v0)
    with pytest.raises(ValueError):
        P.weights = _arr(xp, dev, np.ones(SHAPE))
    with pytest.raises(ValueError):
        ppf.RelativeDifferencePrior(SHAPE, eps=0.0)
    with pytest.raises(ValueError):
        ppf.RelativeDifferencePrior(SHAPE, eps=1e-3, gamma=-1.0)
    with pytest.raises(ValueError):
        ppf.RelativeDifferencePrior(eps=1e-3)
    G = ppo.FiniteForwardDifference(SHAPE)
    G.scale = 2.0
    with pytest.raises(ValueError):
        ppf.RelativeDifferencePrior(diff_op=G, eps=1e-3)
    with pytest.raises(ValueError):
        ppf.RelativeDifferencePrior((3, 3), diff_op=ppo.FiniteForwardDifference(SHAPE), eps=1e-3)
    assert P.in_shape == SHAPE and P.gamma == 2.0 and P.eps == 1e-3 and P.lut_margin >= 0.015


def test_diagonal_em_preconditioner(xp: ModuleType, dev) -> None:
    rng = np.random.default_rng(5)
    x = rng.uniform(0.0, 2.0, SHAPE)
    x[1, 1] = 0.0
    sens = rng.uniform(0.5, 1.0, SHAPE)
    sens[0, 0] = 0.0  # no data
    P = ppf.RelativeDifferencePrior(SHAPE, eps=1e-3, beta=2.0, lut_nodes=NODES)
    xa, sa = _arr(xp, dev, x), _arr(xp, dev, sens)
    mask = sens > 0
    xf = np.maximum(x, 1e-2 * x[mask].mean())
    D = _np(ppf.diagonal_em_preconditioner(xa, sa, P, rel_floor=1e-2))
    c = _np(P.separable_majorizer_curvature(_arr(xp, dev, xf)))
    ref = np.where(mask, xf / np.where(mask, sens + c * xf, 1), 0)
    assert np.allclose(D, ref)
    assert D[1, 1] > 0 and D[0, 0] == 0
    # callable curvature, no floor, no prior, explicit mask
    D2 = _np(ppf.diagonal_em_preconditioner(xa, sa, lambda z: 2 * P.hessian_diag(z), rel_floor=0.0))
    c2 = 2 * _np(P.hessian_diag(xa))
    assert np.allclose(D2, np.where(mask, x / np.where(mask, sens + c2 * x, 1), 0))
    assert D2[1, 1] == 0
    D3 = _np(ppf.diagonal_em_preconditioner(xa, sa, rel_floor=0.0))
    assert np.allclose(D3, np.where(mask, x / np.where(mask, sens, 1), 0))
    m = np.ones(SHAPE, dtype=bool)
    m[2, :] = False
    D4 = _np(ppf.diagonal_em_preconditioner(xa, sa, P, mask=_arr(xp, dev, m) > 0.5))
    assert np.all(D4[2] == 0)
    with pytest.raises(ValueError):
        ppf.diagonal_em_preconditioner(xa, sa, rel_floor=-1.0)
