"""Tests of ``parallelproj.resolution``: resolution prediction, measurement
and kappa design for MAP reconstruction."""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest

import parallelproj.functions as ppf
import parallelproj.operators as ppo
import parallelproj.resolution as ppr

from .config import pytestmark


def _arr(xp, dev, a, dtype=None):
    dtype = xp.float64 if dtype is None else dtype
    return xp.asarray(np.asarray(a, dtype=np.float64), device=dev, dtype=dtype)


def _np(x) -> np.ndarray:
    import parallelproj

    return np.asarray(parallelproj.to_numpy_array(x), dtype=np.float64)


def _gaussian_mtf(k, fwhm):
    return np.exp(-((math.pi * k * fwhm) ** 2) / (4 * math.log(2)))


def test_mtf50_fwhm_gaussian(xp: ModuleType, dev) -> None:
    L = 512.0  # mm
    k = np.arange(257) / L
    for fwhm in (3.0, 6.0, 10.0):
        assert ppr.mtf50_fwhm(_gaussian_mtf(k, fwhm), L) == pytest.approx(fwhm, rel=1e-3)
    # never below 1/2: lower bound from the highest frequency
    assert ppr.mtf50_fwhm(np.ones(5), 8.0) == pytest.approx(2 * math.log(2) / (math.pi * 0.5))


def test_measured_resolution_gaussian_blob(xp: ModuleType, dev) -> None:
    shape, vs, fwhm = (41, 41, 31), (2.0, 2.5, 1.5), (6.0, 8.0, 4.0)
    centre = (20, 21, 14)
    grids = np.meshgrid(*[(np.arange(n) - c) * v for n, c, v in zip(shape, centre, vs)], indexing="ij")
    blob = np.exp(-4 * math.log(2) * sum((g / f) ** 2 for g, f in zip(grids, fwhm)))
    res = ppr.measured_resolution(_arr(xp, dev, blob), centre, vs)
    np.testing.assert_allclose(res, fwhm, rtol=0.03)


def test_predicted_resolution_and_beta(xp: ModuleType, dev) -> None:
    # F = 1, H = (2 pi |k|)^2: T = 1 / (1 + beta (2 pi k)^2), T = 1/2 at
    # k50 = 1 / (2 pi sqrt(beta))
    shape, vs = (64, 64, 32), (2.0, 2.0, 2.0)
    ks = np.meshgrid(*[np.fft.fftfreq(n, d=v) for n, v in zip(shape, vs)], indexing="ij")
    H = (2 * math.pi) ** 2 * sum(k**2 for k in ks)
    F = np.ones(shape)
    beta = 4.0
    k50 = 1 / (2 * math.pi * math.sqrt(beta))
    expected = 2 * math.log(2) / (math.pi * k50)
    np.testing.assert_allclose(ppr.predicted_resolution(F, H, beta, vs), expected, rtol=0.02)
    b = ppr.beta_for_target_resolution(F, H, vs, expected)
    assert b == pytest.approx(beta, rel=0.05)


def _subset_setup(xp, dev):
    rng = np.random.default_rng(0)
    A_np = rng.uniform(0.0, 1.0, size=(12, 5))
    s_np = rng.uniform(0.1, 0.5, size=12)
    x_np = rng.uniform(0.5, 2.0, size=5)
    return A_np, s_np, x_np


def test_approximate_fisher_diagonal(xp: ModuleType, dev) -> None:
    A_np, s_np, x_np = _subset_setup(xp, dev)
    ybar = A_np @ x_np + s_np
    expected = A_np.T @ (A_np @ np.ones(5) / ybar)
    A = ppo.MatrixOperator(_arr(xp, dev, A_np))
    x = _arr(xp, dev, x_np)
    F = ppr.approximate_fisher_diagonal(A, _arr(xp, dev, s_np), x)
    np.testing.assert_allclose(_np(F), expected, rtol=1e-10)
    # subsets: same result
    subs = [slice(0, 5), slice(5, 12)]
    F_sub = ppr.approximate_fisher_diagonal(
        [ppo.MatrixOperator(_arr(xp, dev, A_np[sl])) for sl in subs],
        [_arr(xp, dev, s_np[sl]) for sl in subs],
        x,
    )
    np.testing.assert_allclose(_np(F_sub), expected, rtol=1e-10)
    with pytest.raises(ValueError):
        ppr.approximate_fisher_diagonal([A], [], x)


def test_kappa_for_uniform_resolution(xp: ModuleType, dev) -> None:
    F_np = np.array([4.0, 1.0, 0.01, 9.0, 0.0])
    x_np = np.array([2.0, 1.0, 0.05, 3.0, 0.0])
    F, x_s = _arr(xp, dev, F_np), _arr(xp, dev, x_np)
    # quadratic, no clipping: kappa^2 = F
    k = ppr.kappa_for_uniform_resolution(F, rel_clip=0)
    np.testing.assert_allclose(_np(k) ** 2, F_np, rtol=1e-12)
    # quadratic, clipping at 0.1 median of F > 0 (median 2.5)
    k = ppr.kappa_for_uniform_resolution(F)
    np.testing.assert_allclose(_np(k) ** 2, np.maximum(F_np, 0.25), rtol=1e-12)
    # RDP: kappa^2 = max(x_s, 0.1 mean_mask x_s) F, mask x_s > 0.1 max = 0.3
    k = ppr.kappa_for_uniform_resolution(F, x_s, rel_clip=0)
    x_bar = np.mean(x_np[x_np > 0.3])
    np.testing.assert_allclose(_np(k) ** 2, np.maximum(x_np, 0.1 * x_bar) * F_np, rtol=1e-12)
    # explicit mask: median and mean over the first three voxels
    m_np = np.array([True, True, True, False, False])
    k = ppr.kappa_for_uniform_resolution(F, x_s, mask=xp.asarray(m_np, device=dev))
    k2 = np.maximum(x_np, 0.1 * np.mean(x_np[m_np])) * F_np
    k2 = np.maximum(k2, 0.1 * np.median(k2[m_np]))
    np.testing.assert_allclose(_np(k) ** 2, k2, rtol=1e-12)
    with pytest.raises(ValueError):
        ppr.kappa_for_uniform_resolution(F, x_floor=-1)
    with pytest.raises(ValueError):
        ppr.kappa_for_uniform_resolution(F, mask=xp.asarray(np.zeros(5, dtype=bool), device=dev))


def test_lir_spectra_identity(xp: ModuleType, dev) -> None:
    # A = identity, s = 0: F e_j = e_j / u, so the Fisher spectrum is 1 / u
    # everywhere (the window is 1 at the origin); the spectrum of a
    # quadratic prior is 0 at k = 0 and positive elsewhere, and the
    # prediction follows beta.
    shape, vs = (16, 16, 8), (2.0, 2.0, 2.0)
    u = 3.0
    x_s = xp.full(shape, u, dtype=xp.float64, device=dev)
    A = ppo.ElementwiseMultiplicationOperator(xp.ones(shape, dtype=xp.float64, device=dev))
    s = xp.zeros(shape, dtype=xp.float64, device=dev)
    nb = ppo.NeighbourDifference(shape, "full", voxel_size=vs, distance_weighting="inverse")
    prior = ppf.PairwisePrior(ppf.QuadraticPotential(), neighbourhood=nb, beta=1.0)
    voxel = (5, 9, 3)
    F, H = ppr.lir_spectra(A, s, x_s, prior, voxel, vs)
    np.testing.assert_allclose(F, 1 / u, rtol=1e-6)
    assert H[0, 0, 0] == pytest.approx(0.0, abs=1e-8)
    assert H[1, 0, 0] > 0 and H[8, 8, 4] > H[1, 0, 0]
    r1 = ppr.predicted_resolution(F, H, 0.1, vs)
    r2 = ppr.predicted_resolution(F, H, 1.0, vs)
    assert np.all(r2 > r1)
    # no window, another interior voxel: same spectra
    F0, H0 = ppr.lir_spectra(A, s, x_s, prior, (8, 4, 5), vs, window_fwhm_mm=None)
    np.testing.assert_allclose(F0, 1 / u, rtol=1e-6)
    np.testing.assert_allclose(H0, H, atol=1e-10 * H.max())


def test_rdp_kappa_gives_count_independent_resolution(xp: ModuleType, dev) -> None:
    # A = identity: F_jj = 1 / u.  With the designed kappa, the RDP gives the
    # same predicted resolution at any activity level u.
    shape, vs = (16, 16, 8), (2.0, 2.0, 2.0)
    A = ppo.ElementwiseMultiplicationOperator(xp.ones(shape, dtype=xp.float64, device=dev))
    s = xp.zeros(shape, dtype=xp.float64, device=dev)
    nb = ppo.NeighbourDifference(shape, "full", voxel_size=vs, distance_weighting="inverse")
    res = []
    for u in (0.5, 50.0):
        x_s = xp.full(shape, u, dtype=xp.float64, device=dev)
        F = ppr.approximate_fisher_diagonal(A, s, x_s)
        kappa = ppr.kappa_for_uniform_resolution(F, x_s, rel_clip=0)
        prior = ppf.RelativeDifferencePrior(shape, eps=1e-6 * u, gamma=2.0, beta=1.0, diff_op=nb, kappa=kappa)
        Fh, Hh = ppr.lir_spectra(A, s, x_s, prior, (8, 8, 4), vs)
        res.append(ppr.predicted_resolution(Fh, Hh, 0.5, vs))
    np.testing.assert_allclose(res[0], res[1], rtol=1e-4)


def test_gaussian_filter_transfer(xp: ModuleType, dev) -> None:
    shape, vs = (32, 24, 16), (2.0, 2.5, 4.0)
    fwhm = (5.0, 7.0, 6.0)
    T = ppr.gaussian_filter_transfer(shape, vs, fwhm)
    assert T.shape == shape
    # the transfer function of the operator: FFT of its (periodic) impulse response
    sigma = [f / (2 * math.sqrt(2 * math.log(2)) * v) for f, v in zip(fwhm, vs)]
    G = ppo.GaussianFilterOperator(shape, sigma=sigma, mode="wrap")
    delta = np.zeros(shape)
    delta[0, 0, 0] = 1.0
    h = _np(G(_arr(xp, dev, delta)))
    np.testing.assert_allclose(T, np.real(np.fft.fftn(h)), atol=1e-6)
    assert T[0, 0, 0] == pytest.approx(1.0)
    # well-sampled axis (sigma >= 1 voxel): close to the continuous Gaussian;
    # coarse axis (z, sigma 0.64 voxels): larger at high frequencies
    kx = np.fft.fftfreq(shape[0], d=vs[0])
    np.testing.assert_allclose(T[:, 0, 0], _gaussian_mtf(kx, fwhm[0]), atol=5e-3)
    kz = np.fft.fftfreq(shape[2], d=vs[2])
    assert T[0, 0, shape[2] // 2] > _gaussian_mtf(kz[shape[2] // 2], fwhm[2]) + 0.1
    # scalar FWHM and no filtering
    np.testing.assert_allclose(ppr.gaussian_filter_transfer(shape, vs, 0.0), 1.0)
    assert ppr.gaussian_filter_transfer(shape, vs, 6.0).shape == shape


def test_post_filter_for_target_resolution(xp: ModuleType, dev) -> None:
    # T = F / (F + beta H) is a Gaussian of FWHM a (beta = 1, H = F (1/G_a - 1)):
    # the post-filter of FWHM p gives about sqrt(a^2 + p^2)
    shape, vs, a, target = (128, 128, 64), (2.0, 2.0, 2.0), 3.6, 6.0
    ks = np.meshgrid(*[np.fft.fftfreq(n, d=v) for n, v in zip(shape, vs)], indexing="ij")
    G_a = np.exp(-sum((math.pi * k * a) ** 2 for k in ks) / (4 * math.log(2)))
    F = np.ones(shape)
    H = F * (1 / G_a - 1)
    np.testing.assert_allclose(ppr.predicted_resolution(F, H, 1.0, vs), a, rtol=1e-2)
    p = ppr.post_filter_for_target_resolution(F, H, 1.0, vs, target)
    assert p == pytest.approx(math.sqrt(target**2 - a**2), rel=2e-2)
    G = ppr.gaussian_filter_transfer(shape, vs, p)
    res = ppr.predicted_resolution(F, H, 1.0, vs, post_filter=G)
    np.testing.assert_allclose(res[:2].mean(), target, rtol=1e-3)
    # already blurrier than the target: no post-filter
    assert ppr.post_filter_for_target_resolution(F, H, 1.0, vs, 3.0) == 0.0


def test_halfmax_measure(xp: ModuleType, dev) -> None:
    # Gaussian response: both measures give the FWHM
    shape, vs, fwhm = (64, 64, 48), (2.0, 2.0, 2.0), (6.0, 8.0, 5.0)
    ks = np.meshgrid(*[np.fft.fftfreq(n, d=v) for n, v in zip(shape, vs)], indexing="ij")
    T = np.exp(-sum((math.pi * k * f) ** 2 for k, f in zip(ks, fwhm)) / (4 * math.log(2)))
    F, H = np.ones(shape), 1 / T - 1
    for measure in ("mtf50", "halfmax"):
        np.testing.assert_allclose(ppr.predicted_resolution(F, H, 1.0, vs, measure=measure), fwhm, rtol=0.02)
    # measured: profiles through the centre of a Gaussian blob
    centre = (30, 33, 20)
    grids = np.meshgrid(*[(np.arange(n) - c) * v for n, c, v in zip(shape, centre, vs)], indexing="ij")
    blob = np.exp(-4 * math.log(2) * sum((g / f) ** 2 for g, f in zip(grids, fwhm)))
    res = ppr.measured_resolution(_arr(xp, dev, blob), centre, vs, measure="halfmax")
    np.testing.assert_allclose(res, fwhm, rtol=0.03)
    x = (np.arange(21) - 10) * 2.0
    for f in (5.0, 6.0, 9.0):  # 2.5 to 4.5 samples per FWHM
        g = np.exp(-4 * math.log(2) * (x / f) ** 2)
        assert ppr.halfmax_fwhm(g, 10, 2.0) == pytest.approx(f, rel=0.01)
    assert math.isnan(ppr.halfmax_fwhm(np.ones(5), 2, 1.0))
    # no positive peak
    assert math.isnan(ppr.halfmax_fwhm(np.zeros(5), 2, 1.0))
    assert math.isnan(ppr.halfmax_fwhm(-np.ones(5), 2, 1.0))
    with pytest.raises(ValueError):
        ppr.predicted_resolution(F, H, 1.0, vs, measure="fwtm")


def test_axial_weight_for_isotropic_resolution(xp: ModuleType, dev) -> None:
    # F = 1, H_xy = (2 pi)^2 (kx^2 + ky^2), H_z = (2 pi)^2 kz^2: isotropic for g_z = 1
    shape, vs = (64, 64, 64), (2.0, 2.0, 2.0)
    kx, ky, kz = np.meshgrid(*[np.fft.fftfreq(n, d=v) for n, v in zip(shape, vs)], indexing="ij")
    F = np.ones(shape)
    H_xy, H_z = (2 * math.pi) ** 2 * (kx**2 + ky**2), (2 * math.pi) ** 2 * kz**2
    for measure in ("mtf50", "halfmax"):
        g = ppr.axial_weight_for_isotropic_resolution(F, H_xy, H_z, 4.0, vs, measure=measure)
        assert g == pytest.approx(1.0, rel=0.05)
    # 4 x the axial prior needs 1/4 of the weight
    g4 = ppr.axial_weight_for_isotropic_resolution(F, H_xy, 4 * H_z, 4.0, vs, measure="mtf50")
    assert g4 == pytest.approx(0.25, rel=0.05)
    # unreachable: warning
    with pytest.warns(UserWarning):
        ppr.axial_weight_for_isotropic_resolution(F, H_xy, 0 * H_z, 4.0, vs)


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
