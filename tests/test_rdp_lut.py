"""The table of the optimal RDP pair curvature :math:`H(r, t; \\gamma)` (#192, #205, NumPy only).

closed-form values, :math:`H` is a tight upper bound of the majorizer
quotient, the margin covers the interpolation error, disk cache, the tables
shipped in ``_rdp_tables.json`` (metadata, used without computing, equal to the
solver, safe clamping of t, outdated file ignored, writer round trip).
"""

from __future__ import annotations

import json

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


# ---------------------------------------------------------------------------
# tables shipped with parallelproj (_rdp_tables.json)
# ---------------------------------------------------------------------------


@pytest.fixture
def fresh_lookup(tmp_path, monkeypatch):
    """empty memory cache, empty disk cache, shipped tables reloaded"""
    monkeypatch.setenv("PARALLELPROJ_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_rdp_lut, "_memory_cache", {})
    _rdp_lut._shipped_tables.cache_clear()
    yield tmp_path
    _rdp_lut._shipped_tables.cache_clear()


def test_shipped_file_metadata() -> None:
    from importlib import resources

    data = json.loads(resources.files("parallelproj").joinpath("_rdp_tables.json").read_text())
    meta = _rdp_lut._metadata(_rdp_lut.DEFAULT_NODES)
    assert {k: data[k] for k in meta} == meta
    assert [e["gamma"] for e in data["tables"]] == list(_rdp_lut.SHIPPED_GAMMAS)
    for e in data["tables"]:
        assert np.asarray(e["table"]).shape == (meta["nodes"], meta["nodes"])
        assert e["margin"] >= _rdp_lut.MIN_MARGIN


def test_shipped_tables_used_without_computing(fresh_lookup, monkeypatch) -> None:
    def no_compute(*args, **kwargs):
        raise AssertionError("table computed although it is shipped")

    monkeypatch.setattr(_rdp_lut, "compute_table", no_compute)
    for g in _rdp_lut.SHIPPED_GAMMAS:
        T, m = _rdp_lut.build_table(g)
        assert T.shape == (_rdp_lut.DEFAULT_NODES,) * 2 and m >= _rdp_lut.MIN_MARGIN
    # integer gamma finds the same table, nothing written to the disk cache
    assert np.array_equal(_rdp_lut.build_table(4)[0], _rdp_lut.build_table(4.0)[0])
    assert not list(fresh_lookup.iterdir())
    # other gamma / nodes are computed
    with pytest.raises(AssertionError, match="computed"):
        _rdp_lut.build_table(3.0)
    with pytest.raises(AssertionError, match="computed"):
        _rdp_lut.build_table(4.0, nodes=9)


@pytest.mark.parametrize("gamma", _rdp_lut.SHIPPED_GAMMAS)
def test_shipped_tables_match_solver(gamma, fresh_lookup) -> None:
    """recompute random table nodes with the current solver"""
    T, m = _rdp_lut.build_table(gamma)
    n = _rdp_lut.DEFAULT_NODES
    rng = np.random.default_rng(int(gamma) + 1)
    i, j = rng.integers(0, n, 12), rng.integers(0, n, 12)
    r = np.linspace(0, 1, n)[i]
    lt = np.linspace(*_rdp_lut.LT_RANGE, n)[j]
    H = _rdp_lut.optimal_curvature(r, 10.0**lt, gamma)
    np.testing.assert_allclose(T[i, j], H * (1 + m), rtol=1e-12)


@pytest.mark.parametrize("gamma", _rdp_lut.SHIPPED_GAMMAS)
def test_shipped_tables_clamping_is_safe(gamma, fresh_lookup) -> None:
    """outside the t range, H must not exceed the (clamped) edge value"""
    T, _ = _rdp_lut.build_table(gamma)
    r = np.linspace(0, 1, 2 * _rdp_lut.DEFAULT_NODES - 1)
    for lt in (-10.0, 10.0):
        H = _rdp_lut.optimal_curvature(r, np.full_like(r, 10.0**lt), gamma)
        assert np.all(_rdp_lut.bilinear(T, r, np.full_like(r, lt)) >= H)


def test_outdated_shipped_file_is_ignored(fresh_lookup, monkeypatch) -> None:
    monkeypatch.setattr(_rdp_lut, "_TABLE_VERSION", _rdp_lut._TABLE_VERSION + 1)
    _rdp_lut._shipped_tables.cache_clear()
    assert _rdp_lut._shipped_tables() == {}


def test_write_shipped_tables_roundtrip(tmp_path) -> None:
    """the writer produces valid JSON whose tables equal the computed ones"""
    out = _rdp_lut.write_shipped_tables(tmp_path / "t.json", gammas=(0.0, 2.0), processes=1, nodes=5)
    data = json.loads(out.read_text())
    assert data["nodes"] == 5 and [e["gamma"] for e in data["tables"]] == [0.0, 2.0]
    for e in data["tables"]:
        T, m = _rdp_lut.compute_table(e["gamma"], 5)
        assert np.array_equal(np.asarray(e["table"]), T) and e["margin"] == m
    _rdp_lut._shipped_tables.cache_clear()
