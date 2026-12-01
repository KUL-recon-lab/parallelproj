"""PairwisePrior with quadratic, log-cosh and relative difference potentials (#198, #196).

* the quadratic and log-cosh potentials give the same value, gradient,
  Hessian-vector product, Hessian diagonal and majorizer curvature as
  ``C2AffineObjective(HalfSquaredL2Deviation / LogCosh(weights=...), D)``, for
  the full neighbourhood with distance, kappa and per-pair weights,
* ``kappa`` (voxel map) is equivalent to the per-pair ``kappa_weights``,
* the majorizer of a generic potential majorizes,
* argument validation,
* the peak memory does not grow with the number of neighbour offsets.
"""

from __future__ import annotations

import tracemalloc
from types import ModuleType

import array_api_compat
import numpy as np
import pytest

import parallelproj.functions as ppf
import parallelproj.operators as ppo
from parallelproj import to_numpy_array

from .config import pytestmark

SHAPE = (4, 5, 3)
VS = (2.0, 2.0, 3.0)


def _arr(xp, dev, a):
    return xp.asarray(np.asarray(a, dtype=np.float64), device=dev, dtype=xp.float64)


def _np(x) -> np.ndarray:
    return np.asarray(to_numpy_array(x), dtype=np.float64)


def _setup(xp, dev, seed=0):
    rng = np.random.default_rng(seed)
    D = ppo.NeighbourDifference(SHAPE, "full", voxel_size=VS, distance_weighting="inverse")
    kappa = rng.uniform(0.5, 1.5, SHAPE)
    pw = rng.uniform(0.0, 2.0, D.out_shape)
    x = rng.uniform(0.0, 3.0, SHAPE)
    return rng, D, kappa, pw, x


@pytest.mark.parametrize("kind", ["quadratic", "logcosh"])
def test_difference_potentials_match_affine_objective(xp: ModuleType, dev, kind) -> None:
    rng, D, kappa, pw, x_np = _setup(xp, dev)
    x = _arr(xp, dev, x_np)
    pot = ppf.QuadraticPotential() if kind == "quadratic" else ppf.LogCoshPotential(delta=0.4)
    prior = ppf.PairwisePrior(pot, neighbourhood=D, kappa=_arr(xp, dev, kappa),
                              weights=_arr(xp, dev, pw), beta=1.7)
    # reference: weights = distance * kappa_j kappa_k * per-pair
    W = D.pair_weights(x) * prior.kappa_weights(_arr(xp, dev, kappa)) * _arr(xp, dev, pw)
    if kind == "quadratic":
        psi = ppf.HalfSquaredL2Deviation(_arr(xp, dev, np.zeros(D.out_shape)), weights=W, beta=1.7)
    else:
        psi = ppf.LogCosh(delta=0.4, weights=W, beta=1.7)
    ref = ppf.C2AffineObjective(psi, D)
    v = _arr(xp, dev, rng.standard_normal(SHAPE))
    assert np.isclose(prior(x), ref(x), rtol=1e-12)
    for got, exp in (
        (prior.gradient(x), ref.gradient(x)),
        (prior.call_and_gradient(x)[1], ref.gradient(x)),
        (prior.hessian_vec_prod(x, v), ref.hessian_vec_prod(x, v)),
        (prior.hessian_diag(x), ref.hessian_diag(x)),
        (prior.separable_majorizer_curvature(x), ref.separable_majorizer_curvature(x)),
    ):
        assert np.allclose(_np(got), _np(exp), rtol=1e-10, atol=1e-12)


def test_kappa_equals_kappa_weights(xp: ModuleType, dev) -> None:
    rng, D, kappa, pw, x_np = _setup(xp, dev, 1)
    x = _arr(xp, dev, x_np)
    a = ppf.RelativeDifferencePrior(diff_op=D, eps=1e-2, lut_nodes=9, kappa=_arr(xp, dev, kappa))
    b = ppf.RelativeDifferencePrior(diff_op=D, eps=1e-2, lut_nodes=9)
    b.weights = b.kappa_weights(_arr(xp, dev, kappa))
    v = _arr(xp, dev, rng.standard_normal(SHAPE))
    assert np.isclose(a(x), b(x), rtol=1e-12)
    for fa, fb in ((a.gradient, b.gradient), (a.hessian_diag, b.hessian_diag),
                   (a.separable_majorizer_curvature, b.separable_majorizer_curvature)):
        assert np.allclose(_np(fa(x)), _np(fb(x)), rtol=1e-12)
    assert np.allclose(_np(a.hessian_vec_prod(x, v)), _np(b.hessian_vec_prod(x, v)), rtol=1e-12)
    pm = _np(a.pair_majorizer_curvature(x))
    assert pm.shape == D.out_shape and np.all(pm >= 0)


def test_logcosh_majorizer(xp: ModuleType, dev) -> None:
    rng, D, kappa, pw, x_np = _setup(xp, dev, 2)
    prior = ppf.PairwisePrior(ppf.LogCoshPotential(0.05), neighbourhood=D, kappa=_arr(xp, dev, kappa), beta=3.0)
    x = _arr(xp, dev, x_np)
    fx, g = prior.call_and_gradient(x)
    c = _np(prior.separable_majorizer_curvature(x))
    assert np.all(c >= _np(prior.hessian_diag(x)) * (1 - 1e-12))
    for _ in range(200):
        z = x_np + rng.standard_normal(SHAPE) * 10 ** rng.uniform(-3, 1)
        d = z - x_np
        assert prior(_arr(xp, dev, z)) <= fx + np.sum(_np(g) * d) + 0.5 * np.sum(c * d**2) + 1e-10 * abs(fx)


def test_validation(xp: ModuleType, dev) -> None:
    D = ppo.NeighbourDifference(SHAPE, "axis")
    pot = ppf.QuadraticPotential()
    with pytest.raises(TypeError):
        ppf.PairwisePrior("quadratic", SHAPE)
    with pytest.raises(TypeError):
        ppf.PairwisePrior(pot, neighbourhood=ppo.GaussianFilterOperator(SHAPE, sigma=1.0))
    with pytest.raises(ValueError):
        ppf.PairwisePrior(pot)
    with pytest.raises(ValueError):
        ppf.PairwisePrior(pot, (2, 2), neighbourhood=D)
    with pytest.raises(ValueError):
        ppf.PairwisePrior(pot, neighbourhood=D, kappa=_arr(xp, dev, np.ones((2, 2))))
    D2 = ppo.NeighbourDifference(SHAPE, "axis")
    D2.scale = 2.0
    with pytest.raises(ValueError):
        ppf.PairwisePrior(pot, neighbourhood=D2)
    with pytest.raises(ValueError):
        ppf.LogCoshPotential(0.0)
    p = ppf.PairwisePrior(pot, SHAPE)
    assert p.potential is pot and p.in_shape == SHAPE and p.kappa is None and p.weights is None
    assert ppf.LogCoshPotential(0.3).delta == 0.3
    # FiniteForwardDifference is replaced by the axis neighbourhood
    q = ppf.PairwisePrior(pot, neighbourhood=ppo.FiniteForwardDifference(SHAPE))
    assert q.neighbourhood.offsets == D.offsets


def test_memory_independent_of_neighbourhood(xp: ModuleType, dev) -> None:
    """#196: the peak memory of the RDP methods is a few images, also for 13 offsets"""
    if not array_api_compat.is_numpy_namespace(xp):
        pytest.skip("tracemalloc measures NumPy allocations")
    shape = (48, 48, 24)
    x = np.random.default_rng(3).uniform(0, 2, shape).astype(np.float32)
    kappa = np.ones(shape, dtype=np.float32)
    for nb in ("axis", "full"):
        D = ppo.NeighbourDifference(shape, nb, distance_weighting="inverse")
        P = ppf.RelativeDifferencePrior(diff_op=D, eps=1e-3, lut_nodes=9, kappa=kappa)
        for fn in (P, P.gradient, P.hessian_diag, P.separable_majorizer_curvature,
                   lambda z: P.hessian_vec_prod(z, z)):
            fn(x)
            tracemalloc.start()
            tracemalloc.reset_peak()
            fn(x)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            assert peak < 20 * x.nbytes, (nb, peak / x.nbytes)
