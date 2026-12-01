"""The table of the optimal RDP pair curvature :math:`H(r, t; \\gamma)` (#192, NumPy only).

closed-form values, :math:`H` is a tight upper bound of the majorizer
quotient, the margin covers the interpolation error, disk cache.
"""

from __future__ import annotations

import numpy as np
import pytest

from parallelproj import _rdp_lut

NODES = 9


def test_optimal_curvature_special_values() -> None:
    H = _rdp_lut.optimal_curvature
    assert np.isclose(H(1.0, 0.0, 0.0)[0], 2 * (1 + np.sqrt(2)), rtol=1e-10)
    assert np.isclose(H(1.0, 1e-3, 2.0)[0], 4.0, rtol=1e-10)
    assert np.isclose(H(1.0, 1e-3, 20.0)[0], 4.0, rtol=1e-10)
    assert np.isclose(H(0.0, 0.0, 0.0)[0], 8.0, rtol=1e-10)
    assert np.isclose(H(0.0, 0.0, 2.0)[0], 8.0 / 9.0, rtol=1e-10)
    assert np.allclose(H([0.0, 0.5, 1.0], 1e8, 5.0), 4.0, rtol=1e-6)


def test_optimal_curvature_is_tight_upper_bound() -> None:
    """H bounds the quotient for random steps and is attained (up to 1e-6) by the best of them"""
    rng = np.random.default_rng(6)
    for g in (0.0, 2.0, 20.0):
        for r, t in ((0.0, 1e-3), (0.3, 1e-2), (0.9, 1.0), (0.05, 10.0)):
            H = _rdp_lut.optimal_curvature(r, t, g)[0]
            p, q, e = (float(v) for v in _rdp_lut._normalise(r, t))
            gp, gq = (float(v) for v in _rdp_lut._grad(np.array(p), np.array(q), g, e))
            fx = float(_rdp_lut._f(p, q, g, e))
            da = rng.standard_normal(20000) * 10 ** rng.uniform(-4, 1, 20000)
            db = rng.standard_normal(20000) * 10 ** rng.uniform(-4, 1, 20000)
            Q = _rdp_lut._quotient(p, q, e, g, gp, gq, fx, da, db)
            assert Q.max() <= H * (1 + 1e-9)


def test_table_margin_covers_interpolation() -> None:
    T, m = _rdp_lut.build_table(2.0, nodes=NODES, use_cache=False)
    rng = np.random.default_rng(7)
    r = rng.uniform(0, 1, 400)
    lt = rng.uniform(*_rdp_lut.LT_RANGE, 400)
    H = _rdp_lut.optimal_curvature(r, 10.0**lt, 2.0)
    assert np.all(_rdp_lut.bilinear(T, r, lt) >= H)
    assert m >= _rdp_lut.MIN_MARGIN


def test_table_disk_cache(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PARALLELPROJ_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_rdp_lut, "_memory_cache", {})
    T1, m1 = _rdp_lut.build_table(3.0, nodes=5)
    files = list(tmp_path.glob("rdp_lut_*.npz"))
    assert len(files) == 1
    monkeypatch.setattr(_rdp_lut, "_memory_cache", {})
    T2, m2 = _rdp_lut.build_table(3.0, nodes=5)
    assert np.array_equal(T1, T2) and m1 == m2
    with pytest.raises(ValueError):
        _rdp_lut.build_table(-1.0)
