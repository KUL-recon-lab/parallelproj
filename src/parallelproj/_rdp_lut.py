"""Lookup table of the optimal separable curvature of the relative difference prior.

Private helper of :class:`parallelproj.functions.RelativeDifferencePrior`.

For one pair term

.. math::

    f(a, b) = \\frac{(a - b)^2}{a + b + \\gamma |a - b| + \\varepsilon},
    \\qquad a, b \\geq 0,

the smallest curvature :math:`c` of an isotropic quadratic majorizer at
:math:`\\bar x = (\\bar a, \\bar b)`,

.. math::

    c^* = \\sup_{z \\geq 0} \\frac{2\\,[f(z) - f(\\bar x) - \\nabla f(\\bar x)^T
    (z - \\bar x)]}{\\|z - \\bar x\\|^2},

follows from the 1-homogeneity of :math:`f` in :math:`(a, b, \\varepsilon)`:

.. math::

    c^* = \\frac{H(r, t; \\gamma)}{\\bar a + \\bar b + \\varepsilon}, \\qquad
    r = \\frac{\\min(\\bar a, \\bar b)}{\\max(\\bar a, \\bar b)} \\in [0, 1],
    \\qquad t = \\frac{\\varepsilon}{\\bar a + \\bar b}.

:math:`H` does not depend on :math:`\\varepsilon` (only through :math:`t`), so
one table per :math:`\\gamma` suffices.  It is tabulated on a regular grid in
(:math:`r`, :math:`\\log_{10} t`), :math:`r \\in [0, 1]`,
:math:`\\log_{10} t \\in [-6, 6]` (``t`` is clamped outside), and multiplied by
:math:`1 + m`, where the margin :math:`m` is measured when the table is built:
:math:`H` is also evaluated on a 2x refined grid and :math:`m` is the largest
relative underestimate of the bilinear interpolant there (times 1.25, at least
1.5 %).

The sup is evaluated numerically (vectorised search over directions and
log-radii around :math:`\\bar x` with zoom refinement, the Hessian limit
:math:`\\rho \\to 0`, and a separate search along the two edges of the
quadrant, where the sup is often attained).  The Taylor remainder is evaluated
without cancellation.  Against a 50-80 digit multistart search the solver
agrees to about 1e-13 (relative).

Precomputed tables for :data:`SHIPPED_GAMMAS` (and the default number of nodes)
are shipped with parallelproj in ``_rdp_tables.json``, a language-neutral JSON
file with the tables and their metadata (see :func:`write_shipped_tables`).
Other values of :math:`\\gamma` are computed on first use (about 20 s) and
cached on disk.

Special values: :math:`H(1, 0; 0) = 2(1 + \\sqrt 2)`, :math:`H(1, t; \\gamma \\ge 1/4) = 4`,
:math:`H(0, 0; 0) = 8`, :math:`H(0, 0; 2) = 8/9`, :math:`H \\to 4` for
:math:`t \\to \\infty`.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from importlib import resources
from pathlib import Path

import numpy as np

LT_RANGE = (-6.0, 6.0)
DEFAULT_NODES = 33
MIN_MARGIN = 0.015
_TABLE_VERSION = 1
_SOLVER = dict(nth=192, nrho=128, nzoom=10, ntop=6)
_CHUNK = 64

#: values of gamma whose tables (default number of nodes) ship with parallelproj
SHIPPED_GAMMAS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
_SHIPPED_FILE = "_rdp_tables.json"

_memory_cache: dict = {}

# ---------------------------------------------------------------------------
# pair term and its derivatives
# ---------------------------------------------------------------------------


def _f(a, b, g, e):
    u = np.abs(a - b)
    D = a + b + g * u + e
    with np.errstate(invalid="ignore", divide="ignore"):
        r = u * u / D
    return np.where(u == 0, 0.0, r)


def _grad(p, q, g, e):
    u = p - q
    au = np.abs(u)
    D2 = (p + q + g * au + e) ** 2
    return u * (p + 3 * q + g * au + 2 * e) / D2, -u * (3 * p + q + g * au + 2 * e) / D2


def _hess_hi_lo(hi, lo, g, e):
    """Hessian (f_aa, f_ab, f_bb) of f at (a, b) = (hi, lo), hi >= lo"""
    D3 = (hi + lo + g * (hi - lo) + e) ** 3
    return (2 * (2 * lo + e) ** 2 / D3, -2 * (2 * hi + e) * (2 * lo + e) / D3, 2 * (2 * hi + e) ** 2 / D3)


def _normalise(r, t):
    """(r = min/max, t = eps/(a+b)) -> (max, min, eps) with max + min + eps = 1"""
    r = np.asarray(r, dtype=float)
    t = np.asarray(t, dtype=float)
    hi = 1.0 / (1.0 + r)
    lo = r / (1.0 + r)
    s = 1.0 + t
    return hi / s, lo / s, t / s


def _remainder(p, q, e, g, gp, gq, fx, da, db):
    """f(x + d) - f(x) - grad f(x) . d without cancellation on the branch of x.

    On the branch sigma = sign(p - q), f = w^2 / D with w = a - b and
    D = a + b + gamma sigma w + eps both affine; the Bregman remainder of the
    perspective w^2 / D is (dw D_x - w_x dD)^2 / (D_x^2 D_z).
    """
    sig = np.where(p >= q, 1.0, -1.0)
    wx = p - q
    Dx = p + q + g * np.abs(wx) + e
    dw = da - db
    dD = da + db + g * sig * dw
    Dz = Dx + dD
    same = sig * (wx + dw) >= 0
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        Rs = (dw * Dx - wx * dD) ** 2 / (Dx * Dx * Dz)
        Rd = _f(p + da, q + db, g, e) - fx - gp * da - gq * db
    return np.where(same, Rs, Rd)


def _quotient(p, q, e, g, gp, gq, fx, da, db):
    d2 = da * da + db * db
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        Q = 2.0 * _remainder(p, q, e, g, gp, gq, fx, da, db) / d2
    ok = (d2 > 0) & (p + da >= 0) & (q + db >= 0)
    return np.where(ok, np.nan_to_num(Q, nan=-np.inf), -np.inf)


def _rho_max(p, q, th):
    c, s = np.cos(th), np.sin(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        ra = np.where(c < -1e-15, p / np.maximum(-c, 1e-300), np.inf)
        rb = np.where(s < -1e-15, q / np.maximum(-s, 1e-300), np.inf)
    return np.minimum(ra, rb)


def _hessian_limit(p, q, e, g, th):
    c, s = np.cos(th), np.sin(th)
    use_hi_a = np.where(p > q, True, np.where(p < q, False, c >= s))
    haa, hab, hbb = _hess_hi_lo(np.maximum(p, q), np.minimum(p, q), g, e)
    da = np.where(use_hi_a, c, s)
    db = np.where(use_hi_a, s, c)
    return haa * da * da + 2 * hab * da * db + hbb * db * db


def _boundary_sup(p, q, e, g, gp, gq, fx, n=256, nzoom=12):
    """sup of the quotient on the quadrant edges {z_b = 0} and {z_a = 0}"""
    best = np.full(p.shape, -np.inf)
    P = p.size
    pc, qc, ec, gpc, gqc, fxc = p[:, None], q[:, None], e[:, None], gp[:, None], gq[:, None], fx[:, None]
    for edge in (0, 1):
        own, other = (p, q) if edge == 0 else (q, p)
        fixed = -other[:, None]
        for sgn in (1.0, -1.0):
            lo = np.log(np.maximum(1e-9 * np.maximum(own, other), 1e-300))
            hi = np.log(1e4) * np.ones_like(own) if sgn > 0 else np.log(np.maximum(own, 1e-300))

            def ev(L, sgn=sgn, edge=edge, fixed=fixed):
                free = sgn * np.exp(L)
                fx_ = fixed + 0 * free
                da, db = (free, fx_) if edge == 0 else (fx_, free)
                return _quotient(pc, qc, ec, g, gpc, gqc, fxc, da, db)

            # offset 0 of the free coordinate
            z0 = np.zeros((P, 1))
            da0, db0 = (z0, fixed) if edge == 0 else (fixed, z0)
            best = np.maximum(best, _quotient(pc, qc, ec, g, gpc, gqc, fxc, da0, db0)[:, 0])
            L = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, n)[None, :]
            V = ev(L)
            best = np.maximum(best, V.max(axis=1))
            lc = L[np.arange(P), V.argmax(axis=1)]
            dl = (hi - lo) / (n - 1)
            for _ in range(nzoom):
                Lz = np.minimum(lc[:, None] + dl[:, None] * np.linspace(-1, 1, 9)[None, :], hi[:, None])
                Vz = ev(Lz)
                lc = Lz[np.arange(P), Vz.argmax(axis=1)]
                best = np.maximum(best, Vz.max(axis=1))
                dl = dl / 3
    return best


def _H_chunk(r, t, g, nth, nrho, nzoom, ntop, rho_inf=1e4):
    p, q, e = _normalise(r, t)
    P = p.size
    gp, gq = _grad(p, q, g, e)
    fx = _f(p, q, g, e)
    p3, q3, e3 = p[:, None, None], q[:, None, None], e[:, None, None]
    gp3, gq3, fx3 = gp[:, None, None], gq[:, None, None], fx[:, None, None]

    thf = np.linspace(0, 2 * np.pi, 2048, endpoint=False)[None, :]
    best = np.max(_hessian_limit(p[:, None], q[:, None], e[:, None], g, thf), axis=1)

    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)[None, :, None] + np.zeros((P, 1, 1))
    rhi = np.minimum(_rho_max(p3, q3, th), rho_inf)
    dead = rhi <= 0
    rhi = np.where(dead, 1.0, rhi)
    scale = np.maximum(np.minimum(p3, q3), 1e-9 * np.maximum(p3, q3))
    rlo = np.minimum(1e-3 * scale, 1e-3 * rhi)
    lrho = np.log(rlo) + np.linspace(0, 1, nrho)[None, None, :] * (np.log(rhi) - np.log(rlo))
    rho = np.exp(lrho)
    Qv = _quotient(p3, q3, e3, g, gp3, gq3, fx3, rho * np.cos(th), rho * np.sin(th))
    Qv = np.where(dead, -np.inf, Qv)
    flat = Qv.reshape(P, -1)
    best = np.maximum(best, flat.max(axis=1))

    idx = np.argsort(flat, axis=1)[:, -ntop:]
    dl0 = (np.log(rhi) - np.log(rlo))[:, :, 0] / (nrho - 1)
    o = np.linspace(-1, 1, 9)
    ar = np.arange(P)
    for k in range(ntop):
        it, ir = np.unravel_index(idx[:, k], (nth, nrho))
        th_c = th[ar, it, 0]
        l_c = lrho[ar, it, ir]
        dth = (2 * np.pi / nth) * np.ones(P)
        dl = dl0[ar, it]
        for _ in range(nzoom):
            TH = th_c[:, None, None] + dth[:, None, None] * o[None, :, None]
            rm = np.minimum(_rho_max(p3, q3, TH), rho_inf)
            L = l_c[:, None, None] + dl[:, None, None] * o[None, None, :]
            with np.errstate(divide="ignore"):
                L = np.minimum(L, np.log(rm))
            R = np.exp(L)
            Qz = _quotient(p3, q3, e3, g, gp3, gq3, fx3, R * np.cos(TH), R * np.sin(TH))
            Qz = np.where(np.isfinite(L), Qz, -np.inf).reshape(P, -1)
            jt, jr = np.unravel_index(Qz.argmax(axis=1), (9, 9))
            th_c = TH[ar, jt, 0]
            l_c = np.broadcast_to(L, (P, 9, 9))[ar, jt, jr]
            best = np.maximum(best, Qz.max(axis=1))
            dth, dl = dth / 3, dl / 3
    return np.maximum(best, _boundary_sup(p, q, e, g, gp, gq, fx))


def optimal_curvature(r, t, gamma: float, **solver) -> np.ndarray:
    """H(r, t; gamma): c* (x_j + x_k + eps) for 1D arrays r = min/max, t = eps / (x_j + x_k)"""
    kw = {**_SOLVER, **solver}
    r = np.atleast_1d(np.asarray(r, dtype=float))
    t = np.atleast_1d(np.asarray(t, dtype=float))
    r, t = np.broadcast_arrays(r, t)
    shape = r.shape
    r, t = r.ravel(), t.ravel()
    out = np.concatenate(
        [_H_chunk(r[i : i + _CHUNK], t[i : i + _CHUNK], float(gamma), **kw) for i in range(0, r.size, _CHUNK)]
    )
    return out.reshape(shape)


def bilinear(table: np.ndarray, r, lt, lt_range=LT_RANGE) -> np.ndarray:
    """bilinear interpolation (NumPy) of a table on r in [0, 1] x log10 t in lt_range (clamped)"""
    n = table.shape[0]
    x = np.clip(r, 0.0, 1.0) * (n - 1)
    y = (np.clip(lt, *lt_range) - lt_range[0]) / (lt_range[1] - lt_range[0]) * (n - 1)
    i = np.clip(np.floor(x).astype(int), 0, n - 2)
    j = np.clip(np.floor(y).astype(int), 0, n - 2)
    fx, fy = x - i, y - j
    return (table[i, j] * (1 - fx) * (1 - fy) + table[i + 1, j] * fx * (1 - fy)
            + table[i, j + 1] * (1 - fx) * fy + table[i + 1, j + 1] * fx * fy)


def _cache_dir() -> Path | None:
    d = os.environ.get("PARALLELPROJ_CACHE_DIR")
    if d is None:
        base = os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache"))
        d = os.path.join(base, "parallelproj")
    return Path(d)


def _cache_file(gamma: float, nodes: int) -> Path | None:
    d = _cache_dir()
    key = f"v{_TABLE_VERSION}_g{float(gamma)!r}_n{nodes}_lt{LT_RANGE}_{sorted(_SOLVER.items())}"
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    return None if d is None else d / f"rdp_lut_{h}.npz"


def _metadata(nodes: int) -> dict:
    """everything a table depends on, apart from gamma"""
    return {
        "table_version": _TABLE_VERSION,
        "nodes": int(nodes),
        "r_range": [0.0, 1.0],
        "log10_t_range": [float(LT_RANGE[0]), float(LT_RANGE[1])],
        "min_margin": MIN_MARGIN,
        "solver": dict(sorted(_SOLVER.items())),
    }


@functools.lru_cache(maxsize=1)
def _shipped_tables() -> dict[float, tuple[np.ndarray, float]]:
    """tables shipped with parallelproj; empty if missing or out of date"""
    try:
        text = resources.files("parallelproj").joinpath(_SHIPPED_FILE).read_text()
        data = json.loads(text)
    except (OSError, ValueError):
        return {}
    meta = {k: data.get(k) for k in _metadata(DEFAULT_NODES)}
    if meta != _metadata(DEFAULT_NODES):  # stale file: never use it silently
        return {}
    out = {}
    for entry in data.get("tables", []):
        table = np.asarray(entry["table"], dtype=np.float64)
        if table.shape == (DEFAULT_NODES, DEFAULT_NODES):
            out[float(entry["gamma"])] = (table, float(entry["margin"]))
    return out


def compute_table(gamma: float, nodes: int = DEFAULT_NODES) -> tuple[np.ndarray, float]:
    """compute the table of H(r, t; gamma) (margin included) and the margin

    The solver is evaluated on a 2x refined grid (whose every 2nd node is a
    table node); the margin is 1.25 x the largest relative underestimate of
    the bilinear interpolant on the refined grid, but at least 1.5 %.
    No caching (see :func:`build_table`).
    """
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    if nodes < 2:
        raise ValueError("nodes must be >= 2")
    nf = 2 * nodes - 1
    r = np.linspace(0.0, 1.0, nf)
    lt = np.linspace(*LT_RANGE, nf)
    R, LT = np.meshgrid(r, lt, indexing="ij")
    Hf = optimal_curvature(R.ravel(), 10.0 ** LT.ravel(), gamma).reshape(nf, nf)
    table = Hf[::2, ::2].copy()
    under = 1.0 - bilinear(table, R, LT) / Hf
    margin = max(MIN_MARGIN, 1.25 * float(under.max()))
    return table * (1.0 + margin), margin


def build_table(gamma: float, nodes: int = DEFAULT_NODES, use_cache: bool = True) -> tuple[np.ndarray, float]:
    """table of H(r, t; gamma) (nodes x nodes, margin included) and the margin

    Looked up in this order: memory, the tables shipped with parallelproj
    (:data:`SHIPPED_GAMMAS`, default ``nodes``), the disk cache in
    ``$PARALLELPROJ_CACHE_DIR`` or ``~/.cache/parallelproj`` (if
    ``use_cache``); otherwise computed with :func:`compute_table` (about 20 s)
    and stored in memory and (if ``use_cache``) on disk.
    """
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    if nodes < 2:
        raise ValueError("nodes must be >= 2")
    key = (float(gamma), int(nodes))
    if key in _memory_cache:
        return _memory_cache[key]

    if use_cache and int(nodes) == DEFAULT_NODES and float(gamma) in _shipped_tables():
        table, margin = _shipped_tables()[float(gamma)]
        res = (table.copy(), margin)
        _memory_cache[key] = res
        return res

    f = _cache_file(gamma, nodes) if use_cache else None
    if f is not None and f.exists():
        try:
            with np.load(f) as z:
                res = (np.array(z["table"]), float(z["margin"]))
            _memory_cache[key] = res
            return res
        except Exception:  # noqa: BLE001 -- a broken cache file is rebuilt
            pass

    res = compute_table(gamma, nodes)
    _memory_cache[key] = res

    if f is not None:
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez(tmp, table=res[0], margin=res[1], gamma=gamma, nodes=nodes)
            os.replace(tmp, f)
        except OSError:  # read-only file system etc.: keep the in-memory table
            pass
    return res


def write_shipped_tables(
    path: str | os.PathLike | None = None,
    gammas=SHIPPED_GAMMAS,
    processes: int | None = None,
    nodes: int = DEFAULT_NODES,
) -> Path:
    """compute the tables for ``gammas`` and write them as JSON

    Used to (re)generate ``src/parallelproj/_rdp_tables.json`` (``path=None``)
    whenever the solver, the grid or the margin rule change (bump
    ``_TABLE_VERSION`` then).  The tables are computed from scratch in
    ``processes`` parallel processes.  The JSON file is meant to be readable
    from any language: metadata, the index layout, and one table per gamma
    (one row of the table per line; floats are written with the shortest
    representation that reads back to the same float64).
    """
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    gammas = [float(g) for g in gammas]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=processes, mp_context=ctx) as ex:
        results = list(ex.map(compute_table, gammas, [int(nodes)] * len(gammas)))

    meta = _metadata(nodes)
    head = {
        "description": (
            "Optimal curvature H(r, t; gamma) of an isotropic quadratic majorizer of the relative "
            "difference prior pair term f(a, b) = (a - b)^2 / (a + b + gamma |a - b| + eps), "
            "a, b >= 0, safety margin included. Curvature of the pair at (a, b): "
            "c* = H(r, t; gamma) / (a + b + eps), r = min(a, b) / max(a, b), t = eps / (a + b). "
            "Generated by parallelproj._rdp_lut.write_shipped_tables."
        ),
        "layout": (
            "table[i][j]: r = r_range[0] + i * (r_range[1] - r_range[0]) / (nodes - 1), "
            "log10 t = log10_t_range[0] + j * (log10_t_range[1] - log10_t_range[0]) / (nodes - 1); "
            "bilinear interpolation in (r, log10 t); log10 t outside log10_t_range is clamped"
        ),
        **meta,
    }
    lines = ["{"]
    for k, v in head.items():
        lines.append(f"  {json.dumps(k)}: {json.dumps(v)},")
    lines.append('  "tables": [')
    for n, (g, (table, margin)) in enumerate(zip(gammas, results)):
        lines.append(f'    {{"gamma": {json.dumps(g)}, "margin": {json.dumps(margin)}, "table": [')
        rows = [f"      {json.dumps(row)}" for row in table.tolist()]
        lines.append(",\n".join(rows))
        lines.append("    ]}" + ("," if n < len(gammas) - 1 else ""))
    lines.append("  ]")
    lines.append("}")

    out = Path(path) if path is not None else Path(__file__).with_name(_SHIPPED_FILE)
    out.write_text("\n".join(lines) + "\n")
    json.loads(out.read_text())  # sanity check
    _shipped_tables.cache_clear()
    return out
