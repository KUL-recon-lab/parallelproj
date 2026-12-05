"""Second night of tests for the direction-dependent prior weights (PR #217).

Questions:

1. Calibrating the axial weight g_z on the *predicted profile FWHM* (the
   inverse FFT of the local transfer function), so that the predicted z
   FWHM equals the mean predicted x/y FWHM at the centre: does that give
   equal *measured* FWHMs in x, y and z at all probes?
2. How different are the shapes?  FWHM and FW10M (full width at a tenth of
   the maximum, i.e. the tails) of the profiles through every probe.
3. Noise at matched resolution, from ``--noise-reps`` noisy realisations:
   ensemble noise per voxel (std over realisations / mean) and spatial CoV
   in a uniform region, bias in the hot and cold regions.
4. Other target resolutions (``--target``).

Methods (``--methods`` selects a subset):

- osem:            OSEM + Gaussian post-filter (calibrated on MTF50 at the centre)
- scalar:          quadratic, scalar kappa, axial weight 1
- inplane:         quadratic, in-plane direction factors, axial weight 1
- dir_fwhm:        in-plane direction factors, g_z from the predicted FWHM
- dir_fwhm_x<f>:   the same with g_z times f (``--gz-factors``)
- dir_k4_a<alpha>: in-plane direction factors; axial pairs at distance 1
                   (weight g_z) *and* distance 2 (weight -alpha g_z / 4 in the
                   spectrum), i.e. an axial prior spectrum proportional to
                   (1 - alpha) k^2 + alpha k^4 (convex for alpha <= 1);
                   g_z from the predicted FWHM (``--k4-alphas``)
- fft_cubic, fft_gauss: "designed spectrum" quadratic prior
                   R(x) = 1/2 (K x)^T C (K x), C a convolution (periodic FFT on the image grid,
                   tau floored at 1e-3) with the spectrum H = F_c (1/tau - 1), F_c the local
                   Fisher spectrum at the centre and tau an *isotropic* target
                   transfer function: 1/(1 + (|k|/k50)^3) (fft_cubic, the
                   in-plane shape of a quadratic prior) or a Gaussian with
                   FWHM = target (fft_gauss, the shape of OSEM + filter);
                   K = kappa / kappa(centre).  By the local model, the
                   response at the centre is tau, in every direction.

beta of all MAP methods: predicted MTF50 transaxial resolution = target at
the centre (as in example 00).

Usage (from this directory):

    python resolution_tests2.py --num-rings 12 --target 6 --noise-reps 10 --out results2/r12_t6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "docs" / "examples" / "08_resolution"))

from utils import LSF_BOX, ResolutionPhantom, np_

from parallelproj._examples_utils import suggest_array_backend_and_device
from parallelproj.functions import C2Function, PairwisePrior, QuadraticPotential
from parallelproj.operators import NeighbourDifference
from parallelproj.resolution import (
    beta_for_target_resolution,
    kappa_for_uniform_resolution,
    lir_spectra,
    measured_resolution,
    predicted_resolution,
)

ALL_METHODS = ["osem", "scalar", "inplane", "dir_fwhm"]

p = argparse.ArgumentParser()
p.add_argument("--num-rings", type=int, default=12)
p.add_argument("--num-evals", type=int, default=75)
p.add_argument("--target", type=float, default=6.0)
p.add_argument("--gz-factors", type=float, nargs="*", default=[0.5, 2.0])
p.add_argument("--k4-alphas", type=float, nargs="*", default=[0.5, 1.0])
p.add_argument("--fft-taus", nargs="*", default=["cubic", "gauss"])
p.add_argument("--methods", nargs="*", default=None, help="subset of the methods (default: all)")
p.add_argument("--noise-reps", type=int, default=0)
p.add_argument("--counts-low", type=float, default=1e6)
p.add_argument("--window", type=float, default=60.0)
p.add_argument("--quick", action="store_true", help="CPU smoke test: non-TOF, 1 OSEM epoch")
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

T0 = time.time()
LOG = []


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)
    LOG.append(msg)
    (args.out / "log.txt").write_text("\n".join(LOG))


xp, dev = suggest_array_backend_and_device()
tof_ps = 0.0 if args.quick else 200.0
osem_epochs = 1 if args.quick else 10
ph = ResolutionPhantom(xp, dev, tof_ps=tof_ps, res_fwhm_mm=4.0, counts=3e7, num_rings=args.num_rings)
A, ybar, s, fov = ph.A, ph.ybar, ph.s, ph.fov
img_shape, vs = ph.img_shape, ph.voxel_size
PROBE_VOX = ph.probe_voxels(ph.probes, LSF_BOX)
names, centre = list(PROBE_VOX), PROBE_VOX["centre"]
log(
    f"rings {args.num_rings}, image {img_shape}, sinogram {A.out_shape}, tof {tof_ps} ps, target {args.target}"
)

NB = NeighbourDifference(
    img_shape,
    [(1, 0, 0), (0, 1, 0), (1, 1, 0), (1, -1, 0), (0, 0, 1), (0, 0, 2)],
    voxel_size=vs,
    distance_weighting="inverse_squared",
)
psi = np.array([np.arctan2(o[1] * vs[1], o[0] * vs[0]) for o in NB.offsets])
in_plane = np.array([o[2] == 0 for o in NB.offsets])
z_dist = np.array([abs(o[2]) for o in NB.offsets])
# inverse squared distance weights: distance-2 axial pairs have 1/4 of the
# weight of distance-1 pairs, so a pair weight -alpha gives -alpha/4 in the spectrum


# --- helpers -------------------------------------------------------------------------
def pilot(y, s_):
    x_osem = ph.osem(y, s_, osem_epochs)
    x_s = xp.clip(ph.smooth(x_osem, 8.0), 0, None)
    return x_osem, x_s, x_s > 0.1 * xp.max(x_s)


def direction_factors(x_s, s_, obj):
    F_g, theta = ph.angular_fisher_diagonals(x_s, s_, 12)
    F = sum(F_g)
    F_safe = xp.where(F > 0, F, 1.0)
    phi = theta + np.pi / 2
    a = sum(2 * float(np.cos(2 * q)) * g for q, g in zip(phi, F_g)) / F_safe
    b = sum(2 * float(np.sin(2 * q)) * g for q, g in zip(phi, F_g)) / F_safe
    return kappa_for_uniform_resolution(F, mask=obj), xp.where(obj, a, 0.0), xp.where(obj, b, 0.0)


def pair_weights(a, b, g_z, directional=True, in_plane_weight=1.0, alpha=0.0):
    w = []
    for q, ip, zd in zip(psi, in_plane, z_dist):
        if zd == 2:
            w.append(xp.full(img_shape, -alpha * g_z, dtype=xp.float32, device=dev))
        elif ip and directional:
            g = 1 + 2 * (a * float(np.cos(2 * q)) + b * float(np.sin(2 * q)))
            w.append(in_plane_weight * xp.clip(g, 0.05, None))
        elif ip:
            w.append(xp.full(img_shape, in_plane_weight, dtype=xp.float32, device=dev))
        else:
            w.append(xp.full(img_shape, g_z, dtype=xp.float32, device=dev))
    return xp.stack(w)


def quadratic(kappa, weights, beta):
    return PairwisePrior(QuadraticPotential(), neighbourhood=NB, kappa=kappa, weights=weights, beta=beta)


def spectra(prior, voxel, x_s):
    return lir_spectra(A, s, x_s, prior, voxel, vs, window_fwhm_mm=args.window)


def width(profile, i0, spacing, level=0.5):
    """full width (mm) at ``level`` times the value at i0 (linear interpolation);
    nan if the profile does not drop below that level on both sides"""
    if not profile[i0] > 0:
        return float("nan")
    h = level * profile[i0]
    out = []
    for step in (-1, 1):
        i = i0
        while 0 <= i + step < len(profile) and profile[i + step] > h:
            i += step
        j = i + step
        if not 0 <= j < len(profile):
            return float("nan")
        out.append(abs(i - i0) + (profile[i] - h) / (profile[i] - profile[j]))
    return float(sum(out) * spacing)


def profiles(d, v):
    return [d[(slice(None),) + tuple(v[1:])], d[v[0], :, v[2]], d[v[0], v[1], :]]


def widths(d, v):
    """FWHM and FW10M per axis of the profiles of d through v"""
    prs = profiles(d, v)
    return [width(pr, v[a], vs[a], 0.5) for a, pr in enumerate(prs)], [
        width(pr, v[a], vs[a], 0.1) for a, pr in enumerate(prs)
    ]


def predicted_response(F, H, beta):
    """local impulse response from the local transfer function, centred"""
    T = F / np.maximum(F + beta * H, 1e-30 * F.max())
    return np.fft.fftshift(np.real(np.fft.ifftn(T)))


def predicted_widths(F, H, beta):
    r = predicted_response(F, H, beta)
    return widths(r, tuple(n // 2 for n in r.shape))


class FilterPrior(C2Function):
    """R(x) = 1/2 (K x)^T C (K x) with a periodic convolution C on the image
    grid, given by its (real, non-negative) spectrum: convex.  The periodic
    boundary couples the first and last planes weakly (exploration only)."""

    def __init__(self, spectrum, K):
        super().__init__(beta=1.0)
        self._K, self._pad = K, tuple(img_shape)
        nz = img_shape[2] // 2 + 1
        H = np.maximum(spectrum, 0.0)
        self._C = xp.asarray(H[..., :nz].astype(np.float32), device=dev)
        h_abs = np.abs(np.real(np.fft.ifftn(H)))
        self._Cabs = xp.asarray(np.fft.rfftn(h_abs).real.astype(np.float32), device=dev)
        self._c00 = float(np.mean(H))

    def _conv(self, u, H):
        U = xp.fft.rfftn(u, s=self._pad)
        r = xp.fft.irfftn(U * H, s=self._pad)
        return r[tuple(slice(0, n) for n in img_shape)]

    def _call(self, x):
        u = self._K * x
        return float(0.5 * xp.sum(u * self._conv(u, self._C)))

    def _gradient(self, x):
        return self._K * self._conv(self._K * x, self._C)

    def _hessian_vec_prod(self, x, v):
        return self._K * self._conv(self._K * v, self._C)

    def _hessian_diag(self, x):
        return self._K**2 * self._c00

    def _separable_majorizer_curvature(self, x):
        return self._K * self._conv(self._K, self._Cabs)  # Gershgorin bound


# --- pilot, kappa, direction factors, calibration -------------------------------------
x_osem0, x_s0, obj0 = pilot(ybar, s)
kappa0, a0, b0 = direction_factors(x_s0, s, obj0)
log("pilot and direction factors done")

F_c, H_iso = spectra(quadratic(kappa0, pair_weights(a0, b0, 1.0, False), 1.0), centre, x_s0)
_, H_inp = spectra(quadratic(kappa0, pair_weights(a0, b0, 1.0), 1.0), centre, x_s0)
_, H_xy = spectra(quadratic(kappa0, pair_weights(a0, b0, 0.0), 1.0), centre, x_s0)
_, H_z = spectra(quadratic(kappa0, pair_weights(a0, b0, 1.0, False, 0.0), 1.0), centre, x_s0)
beta_iso = beta_for_target_resolution(F_c, H_iso, vs, args.target)
beta_inp = beta_for_target_resolution(F_c, H_inp, vs, args.target)
beta_dir = beta_for_target_resolution(F_c, H_xy, vs, args.target)


def calibrate_gz(H_axial):
    """g_z such that the predicted z FWHM = mean predicted x/y FWHM at the centre"""
    lo, hi = -3.0, 3.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        fw = predicted_widths(F_c, H_xy + 10**mid * H_axial, beta_dir)[0]
        lo, hi = (mid, hi) if fw[2] < 0.5 * (fw[0] + fw[1]) else (lo, mid)
    return 10 ** (0.5 * (lo + hi))


g_z = calibrate_gz(H_z)
g_z_k4 = {}
for al in args.k4_alphas:
    _, H_k4 = spectra(quadratic(kappa0, pair_weights(a0, b0, 1.0, False, 0.0, alpha=al), 1.0), centre, x_s0)
    g_z_k4[al] = (calibrate_gz(H_k4), H_k4)
g_z_mtf = beta_for_target_resolution(F_c, H_z, vs, args.target, axes=(2,)) / beta_dir
gz_curve = {}
for f in np.logspace(-1, 1, 9):
    fw, ft = predicted_widths(F_c, H_xy + f * g_z * H_z, beta_dir)
    gz_curve[f"{f:.3g}"] = {
        "fwhm": fw,
        "fw10m": ft,
        "mtf50": predicted_resolution(F_c, H_xy + f * g_z * H_z, beta_dir, vs).tolist(),
    }
log(
    f"beta scalar {beta_iso:.4g} inplane {beta_inp:.4g} dir {beta_dir:.4g}; g_z (FWHM) {g_z:.4g}, g_z (MTF50) {g_z_mtf:.4g}"
)
log(
    "k4: g_z",
    {al: round(v[0], 4) for al, v in g_z_k4.items()},
    " predicted FWHM / FW10M at the centre:",
    {al: predicted_widths(F_c, H_xy + v[0] * v[1], beta_dir) for al, v in g_z_k4.items()},
)

CFG = {
    "osem": None,
    "scalar": lambda kappa, a, b: quadratic(kappa, pair_weights(a, b, 1.0, False), beta_iso),
    "inplane": lambda kappa, a, b: quadratic(kappa, pair_weights(a, b, 1.0), beta_inp),
    "dir_fwhm": lambda kappa, a, b: quadratic(kappa, pair_weights(a, b, g_z), beta_dir),
}
for f in args.gz_factors:
    CFG[f"dir_fwhm_x{f:g}"] = lambda kappa, a, b, f=f: quadratic(kappa, pair_weights(a, b, f * g_z), beta_dir)
for al, (gz4, _) in g_z_k4.items():
    CFG[f"dir_k4_a{al:g}"] = lambda kappa, a, b, al=al, gz4=gz4: quadratic(
        kappa, pair_weights(a, b, gz4, alpha=al), beta_dir
    )

# designed-spectrum priors: kernel from the centre's local Fisher spectrum
k_mag = np.sqrt(
    sum(k**2 for k in np.meshgrid(*[np.fft.fftfreq(n, d=v) for n, v in zip(img_shape, vs)], indexing="ij"))
)


def tau(name, p_):
    """isotropic target transfer functions: Gaussian with FWHM p_ (mm), or
    1 / (1 + (|k| / p_)^3)"""
    if name == "gauss":
        return np.exp(-((np.pi * k_mag * p_) ** 2) / (4 * np.log(2)))
    return 1 / (1 + (k_mag / p_) ** 3)


# match the FWHM (profile along x of the inverse FFT of tau) to the predicted
# mean x/y FWHM of dir_fwhm at the centre
ref_fwhm = float(np.mean(predicted_widths(F_c, H_xy + g_z * H_z, beta_dir)[0][:2]))
TAUS = {}
for name in args.fft_taus:
    lo, hi = (1.0, 30.0) if name == "gauss" else (0.005, 0.5)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        r = np.fft.fftshift(np.real(np.fft.ifftn(tau(name, mid))))
        c0 = tuple(n // 2 for n in r.shape)
        fw = width(r[:, c0[1], c0[2]], c0[0], vs[0])
        # FWHM grows with the Gaussian FWHM and falls with the cubic k0
        if (fw < ref_fwhm) == (name == "gauss"):
            lo = mid
        else:
            hi = mid
    TAUS[name] = tau(name, 0.5 * (lo + hi))
    log(f"tau {name}: parameter {0.5 * (lo + hi):.4g} for FWHM {ref_fwhm:.2f} mm")
kappa_c = float(kappa0[centre])
R_fft = {}
for name in args.fft_taus:
    H_target = F_c * (1 / np.maximum(TAUS[name], 1e-3) - 1)
    R_fft[name] = {"max_over_Fc": float(np.max(1 / np.maximum(TAUS[name], 1e-3) - 1))}
    CFG[f"fft_{name}"] = lambda kappa, a, b, H=H_target: FilterPrior(H, kappa / kappa_c)
    log(f"fft_{name}: predicted FWHM / FW10M at the centre", predicted_widths(F_c, H_target, 1.0))

methods = args.methods or list(CFG)
methods = [m for m in methods if m in CFG]

R = {
    "config": vars(args)
    | {
        "out": str(args.out),
        "methods": methods,
        "tof_ps": tof_ps,
        "img_shape": img_shape,
        "probes": {k: list(v) for k, v in ph.probes.items()},
    },
    "beta": {"scalar": beta_iso, "inplane": beta_inp, "dir": beta_dir},
    "g_z": g_z,
    "g_z_mtf": g_z_mtf,
    "g_z_k4": {f"{al:g}": v[0] for al, v in g_z_k4.items()},
    "fft": R_fft,
    "gz_curve_pred_centre": gz_curve,
    "meas_mtf50": {},
    "meas_fwhm": {},
    "meas_fw10m": {},
    "pred_mtf50": {},
    "pred_fwhm": {},
    "pred_fw10m": {},
    "time_s": {},
}
ARR = {}


def save():
    (args.out / "results.json").write_text(json.dumps(R, indent=1))
    np.savez_compressed(args.out / "arrays.npz", **ARR)


# --- noise-free probes -----------------------------------------------------------------
probes_img = ph.probe_image(PROBE_VOX, x_s0, 1.0)
for method in methods:
    t = time.time()
    try:
        if CFG[method] is None:
            d = np_(ph.osem(ybar + A(ph.probe_image(PROBE_VOX, x_osem0, 1.0)), s, osem_epochs) - x_osem0)
            post = ph.post_filter_for_target(d, centre, args.target, LSF_BOX)
            R["osem_post_filter_mm"] = post
            d = np_(ph.smooth(xp.asarray(d.astype(np.float32), device=dev), post))
        else:
            prior = CFG[method](kappa0, a0, b0)
            pm, pf, pt = {}, {}, {}
            for k, v in PROBE_VOX.items():
                Fk, Hk = spectra(prior, v, x_s0)  # prior includes beta
                pm[k] = predicted_resolution(Fk, Hk, 1.0, vs).tolist()
                pf[k], pt[k] = predicted_widths(Fk, Hk, 1.0)
            R["pred_mtf50"][method], R["pred_fwhm"][method], R["pred_fw10m"][method] = pm, pf, pt
            x_c = ph.solve(prior, ybar, s, xp.where(fov, x_s0, 0.0), args.num_evals)
            d = np_(ph.solve(prior, ybar + A(probes_img), s, x_c, args.num_evals) - x_c)
    except Exception as e:  # noqa: BLE001 (keep going, e.g. out of memory)
        log(f"{method} FAILED: {e!r}")
        continue
    R["meas_mtf50"][method] = {
        k: measured_resolution(d, v, vs, box=LSF_BOX).tolist() for k, v in PROBE_VOX.items()
    }
    R["meas_fwhm"][method], R["meas_fw10m"][method] = {}, {}
    for k, v in PROBE_VOX.items():
        R["meas_fwhm"][method][k], R["meas_fw10m"][method][k] = widths(d, v)
        for a, pr in enumerate(profiles(d, v)):
            ARR[f"profile/{method}/{k}/{'xyz'[a]}"] = pr / d[v]
        ARR[f"xy/{method}/{k}"] = d[:, :, v[2]] / d[v]
        ARR[f"xz/{method}/{k}"] = d[:, v[1], :] / d[v]
    R["time_s"][method] = time.time() - t
    log(method, "FWHM x/y/z", {k: np.round(m, 1).tolist() for k, m in R["meas_fwhm"][method].items()})
    save()

# --- noisy realisations ------------------------------------------------------------------
if args.noise_reps > 0:
    fac = args.counts_low / 3e7
    uni, hot, cold, _ = ph.regions()
    stats = {m: {"uni": [], "cov": [], "hot": [], "cold": []} for m in methods}
    for rep in range(args.noise_reps):
        y = xp.asarray(np.random.default_rng(rep).poisson(np_(fac * ybar)).astype(np.float32), device=dev)
        x_osem, x_s, obj = pilot(y, fac * s)
        kappa, a, b = direction_factors(x_s, fac * s, obj)
        for method in methods:
            try:
                if CFG[method] is None:
                    x = ph.smooth(x_osem, R["osem_post_filter_mm"])
                else:
                    prior = CFG[method](kappa, a, b)
                    x = ph.solve(prior, y, fac * s, xp.where(fov, x_s, 0.0), args.num_evals)
            except Exception as e:  # noqa: BLE001
                log(f"noisy rep {rep} {method} FAILED: {e!r}")
                continue
            x = np_(x) / (fac * ph.scale)
            st = stats[method]
            st["uni"].append(x[uni])
            st["cov"].append(float(x[uni].std() / x[uni].mean()))
            st["hot"].append(float(x[hot].mean()))
            st["cold"].append(float(x[cold].mean()))
            if rep == 0:
                ARR[f"noisy/{method}/xy"] = x[:, :, img_shape[2] // 2]
                ARR[f"noisy/{method}/xz"] = x[:, centre[1], :]
        R["noise"] = {}
        for m, st in stats.items():
            if not st["cov"]:
                continue
            U = np.array(st["uni"])
            R["noise"][m] = {
                "reps": len(st["cov"]),
                "spatial_cov": float(np.mean(st["cov"])),
                "ensemble_cov": float(np.mean(U.std(0, ddof=1) / U.mean(0))) if len(U) > 1 else float("nan"),
                "hot_mean": float(np.mean(st["hot"])),
                "cold_mean": float(np.mean(st["cold"])),
            }
        log(f"noise rep {rep}:", {m: round(v["spatial_cov"], 4) for m, v in R["noise"].items()})
        save()

# --- figures -----------------------------------------------------------------------------
done = list(R["meas_fwhm"])
for what in ("mtf50", "fwhm", "fw10m"):
    fig = ph.show_resolution_per_axis(
        {m: R[f"meas_{what}"][m] for m in done},
        names,
        args.target if what == "mtf50" else None,
        pred={m: R[f"pred_{what}"][m] for m in done if m in R[f"pred_{what}"]},
    )
    fig.suptitle(f"{what} (filled: measured, open: predicted)")
    fig.savefig(args.out / f"{what}_per_axis.png", dpi=120)
    plt.close(fig)
fig, axs = plt.subplots(len(names), 3, figsize=(13, 2.2 * len(names)), layout="constrained")
for i, k in enumerate(names):
    for a in range(3):
        for j, m in enumerate(done):
            pr = ARR[f"profile/{m}/{k}/{'xyz'[a]}"]
            r = (np.arange(len(pr)) - PROBE_VOX[k][a]) * vs[a]
            axs[i, a].plot(r, pr, ".-", ms=3, color=f"C{j}", label=m)
        axs[i, a].set_xlim(-40, 40)
        axs[i, a].axhline(0, color="0.5", lw=0.8)
        axs[i, a].set_title(f"{k}, {'xyz'[a]}", fontsize="small")
axs[0, 0].legend(fontsize="x-small")
fig.savefig(args.out / "profiles.png", dpi=100)
log("done; results in", args.out)
