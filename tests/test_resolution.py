"""Tests of ``parallelproj.resolution``: resolution models of the scanner
(depth of interaction)."""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest

import parallelproj.resolution as ppr

from .config import pytestmark


def _np(x) -> np.ndarray:
    import parallelproj

    return np.asarray(parallelproj.to_numpy_array(x), dtype=np.float64)


# --- resolution models of the scanner ---------------------------------------


def test_mean_interaction_depth(xp: ModuleType, dev) -> None:
    L, mu = 20.0, 0.087
    d = np.linspace(0, L, 200001)
    pdf = np.exp(-mu * d)
    assert ppr.mean_interaction_depth(L, mu) == pytest.approx(
        float(np.sum(d * pdf) / np.sum(pdf)), rel=1e-4
    )
    # thin crystal: half the depth; thick crystal: 1 / mu
    assert ppr.mean_interaction_depth(0.01, mu) == pytest.approx(0.005, rel=1e-3)
    assert ppr.mean_interaction_depth(1e3, mu) == pytest.approx(1 / mu, rel=1e-6)
    with pytest.raises(ValueError):
        ppr.mean_interaction_depth(0.0, mu)


def _kernel_moments(k, s):
    w = k.sum(axis=0)
    mean = (k.T @ s) / w
    std = np.sqrt((k.T @ s**2) / w - mean**2)
    return w, mean, std


def test_doi_radial_kernel(xp: ModuleType, dev) -> None:
    s = np.linspace(-300.0, 300.0, 301)  # 2 mm bins
    R, L, mu = 400.0, 20.0, 0.087
    r_ep = R + ppr.mean_interaction_depth(L, mu)
    k = ppr.doi_radial_kernel(s, R, r_ep, L, mu, num_samples=20000)
    assert k.shape == (s.size, s.size)
    assert np.all(k >= 0)
    w, mean, std = _kernel_moments(k, s)
    inner = np.abs(s) < 250
    np.testing.assert_allclose(w[inner], 1.0, atol=1e-12)  # counts preserved
    c = s.size // 2
    assert std[c] < 0.3 and abs(mean[c]) < 0.05  # centre: (nearly) a delta
    # wider towards the edge, the same on both sides (mirror symmetry)
    j100, j200 = np.argmin(np.abs(s - 100)), np.argmin(np.abs(s - 200))
    assert std[c] < std[j100] < std[j200]
    assert std[s.size - 1 - j200] == pytest.approx(std[j200], rel=0.05)
    assert mean[s.size - 1 - j200] == pytest.approx(-mean[j200], abs=0.1)
    # endpoints at the mean depth: small shift; on the face: shift inwards
    assert abs(mean[j200] - s[j200]) < 0.5
    k_face = ppr.doi_radial_kernel(s, R, R, L, mu, num_samples=20000)
    _, mean_face, _ = _kernel_moments(k_face, s)
    assert mean_face[j200] - s[j200] < -2.0
    # a Gaussian adds its variance (without the interpolation variance
    # (bin width)^2 / 6 of the linear interpolation for sigma = 0)
    sig = 1.5
    k_g = ppr.doi_radial_kernel(s, R, r_ep, L, mu, sigma=sig, num_samples=20000)
    w_g, _, std_g = _kernel_moments(k_g, s)
    np.testing.assert_allclose(w_g[inner], 1.0, atol=1e-9)
    assert std_g[c] == pytest.approx(sig, rel=0.02)
    assert std_g[j200] ** 2 == pytest.approx(std[j200] ** 2 - 2.0**2 / 6 + sig**2, rel=0.05)
    # reproducible with the seed
    np.testing.assert_array_equal(k, ppr.doi_radial_kernel(s, R, r_ep, L, mu, num_samples=20000))
    with pytest.raises(ValueError):
        ppr.doi_radial_kernel(s, 250.0, r_ep, L, mu)
    with pytest.raises(ValueError):
        ppr.doi_radial_kernel(s[:1], R, r_ep, L, mu)
    with pytest.raises(ValueError):
        ppr.doi_radial_kernel(s, R, r_ep, L, mu, sigma=-1.0)


def test_sinogram_radial_positions(xp: ModuleType, dev) -> None:
    import parallelproj.pet_lors as ppl
    import parallelproj.pet_scanners as pps

    R = 300.0
    for sym_axis in (2, 0):
        scanner = pps.RegularPolygonPETScannerGeometry(
            xp,
            dev,
            radius=R,
            num_sides=24,
            num_lor_endpoints_per_side=8,
            lor_spacing=9.0,
            ring_positions=xp.asarray([-5.0, 5.0], device=dev),
            symmetry_axis=sym_axis,
        )
        for order in ppl.SinogramSpatialAxisOrder:
            desc = ppl.RegularPolygonPETLORDescriptor(
                scanner, ppl.Michelogram(2, 1), radial_trim=20, sinogram_order=order
            )
            s = ppr.sinogram_radial_positions(desc)
            assert s.shape == (desc.num_views, desc.num_rad)
            # compare with the LOR coordinates (first plane)
            xs, xe = desc.get_lor_coordinates()
            xs, xe = _np(xs), _np(xe)
            idx = [slice(None)] * 4
            idx[desc.plane_axis_num] = 0
            xs, xe = xs[tuple(idx)], xe[tuple(idx)]
            if desc.view_axis_num > desc.radial_axis_num:
                xs, xe = np.swapaxes(xs, 0, 1), np.swapaxes(xe, 0, 1)
            ax = [a for a in range(3) if a != sym_axis]
            p1, d = xs[..., ax], xe[..., ax] - xs[..., ax]
            dist = np.abs(d[..., 0] * p1[..., 1] - d[..., 1] * p1[..., 0]) / np.linalg.norm(d, axis=-1)
            np.testing.assert_allclose(np.abs(s), dist, atol=1e-3)
            # signed: monotonic along the radial axis in every view
            assert np.all(np.diff(s, axis=1) > 0) or np.all(np.diff(s, axis=1) < 0)
            assert np.max(np.abs(s)) < R
