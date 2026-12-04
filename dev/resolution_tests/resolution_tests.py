"""Overnight tests for the direction-dependent prior weights (PR #217).

One configuration (number of rings, number of L-BFGS-B evaluations) per run:

- calibrate beta (scalar kappa and in-plane directional weights) and the
  axial weight g_z with the local Fourier analysis at the centre probe;
- reconstruct the noise-free data with and without the probes for
  OSEM + filter, scalar kappa, in-plane directional weights (axial weight 1)
  and directional weights with g_z times each factor of --gz-factors;
- measure the resolution at every probe (MTF50 of the LSF), the FWHM of the
  profiles through every probe, and predict the resolution at every probe;
- optionally (--noisy) reconstruct one noisy realisation (1e6 counts) and
  report the CoV in a uniform region;
- write results.json, arrays.npz and figures to --out.

Usage (from this directory):

    python resolution_tests.py --num-rings 24 --num-evals 75 --out results/r24_e75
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
from parallelproj.functions import PairwisePrior, QuadraticPotential
from parallelproj.operators import NeighbourDifference
from parallelproj.resolution import (
    beta_for_target_resolution,
    kappa_for_uniform_resolution,
    lir_spectra,
    measured_resolution,
    predicted_resolution,
)

p = argparse.ArgumentParser()
p.add_argument("--num-rings", type=int, default=12)
p.add_argument("--num-evals", type=int, default=75)
p.add_argument("--gz-factors", type=float, nargs="*", default=[0.1, 0.25, 0.5])
p.add_argument("--target", type=float, default=6.0)
p.add_argument("--window", type=float, default=60.0)
p.add_argument("--noisy", action="store_true")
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


xp, dev = suggest_array_backend_and_device()
tof_ps = 0.0 if args.quick else 200.0
osem_epochs = 1 if args.quick else 10
ph = ResolutionPhantom(xp, dev, tof_ps=tof_ps, res_fwhm_mm=4.0, counts=3e7, num_rings=args.num_rings)
A, ybar, s, fov = ph.A, ph.ybar, ph.s, ph.fov
img_shape, vs = ph.img_shape, ph.voxel_size
PROBE_VOX = ph.probe_voxels(ph.probes, LSF_BOX)
names, centre = list(PROBE_VOX), PROBE_VOX["centre"]
log(f"rings {args.num_rings}, image {img_shape}, sinogram {A.out_shape}, tof {tof_ps} ps, device {dev}")

NB = NeighbourDifference(
    img_shape,
    [(1, 0, 0), (0, 1, 0), (1, 1, 0), (1, -1, 0), (0, 0, 1)],
    voxel_size=vs,
    distance_weighting="inverse_squared",
)
psi = np.array([np.arctan2(o[1] * vs[1], o[0] * vs[0]) for o in NB.offsets])
in_plane = np.array([o[2] == 0 for o in NB.offsets])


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


def pair_weights(a, b, g_z, directional=True):
    w = []
    for q, ip in zip(psi, in_plane):
        if ip and directional:
            g = 1 + 2 * (a * float(np.cos(2 * q)) + b * float(np.sin(2 * q)))
            w.append(xp.clip(g, 0.05, None))
        elif ip:
            w.append(xp.ones(img_shape, dtype=xp.float32, device=dev))
        else:
            w.append(xp.full(img_shape, g_z, dtype=xp.float32, device=dev))
    return xp.stack(w)


def quadratic(kappa, weights, beta):
    return PairwisePrior(QuadraticPotential(), neighbourhood=NB, kappa=kappa, weights=weights, beta=beta)


def spectra(prior, voxel, x_s):
    return lir_spectra(A, s, x_s, prior, voxel, vs, window_fwhm_mm=args.window)


def fwhm(profile, i0, spacing):
    """FWHM (mm) of a profile through its value at i0 (linear interpolation);
    nan if it does not drop below half on both sides"""
    if not profile[i0] > 0:
        return float("nan")
    h = profile[i0] / 2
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


# --- pilot, kappa, direction factors, calibration ----------------------------
x_osem0, x_s0, obj0 = pilot(ybar, s)
kappa0, a0, b0 = direction_factors(x_s0, s, obj0)
log("pilot and direction factors done")
a_np, b_np = np_(a0), np_(b0)

F_c, H_iso = spectra(quadratic(kappa0, pair_weights(a0, b0, 1.0, False), 1.0), centre, x_s0)
_, H_xy = spectra(quadratic(kappa0, pair_weights(a0, b0, 0.0), 1.0), centre, x_s0)
# only the axial pairs (weight 1)
axial_only = xp.stack(
    [xp.full(img_shape, 0.0 if ip else 1.0, dtype=xp.float32, device=dev) for ip in in_plane]
)
_, H_z = spectra(quadratic(kappa0, axial_only, 1.0), centre, x_s0)
beta_iso = beta_for_target_resolution(F_c, H_iso, vs, args.target)
_, H_xy1 = spectra(quadratic(kappa0, pair_weights(a0, b0, 1.0), 1.0), centre, x_s0)
beta_dir = beta_for_target_resolution(F_c, H_xy, vs, args.target)
beta_inp = beta_for_target_resolution(F_c, H_xy1, vs, args.target)
g_z = beta_for_target_resolution(F_c, H_z, vs, args.target, axes=(2,)) / beta_dir
gz_curve = {
    f"{f:.3g}": predicted_resolution(F_c, H_xy + f * g_z * H_z, beta_dir, vs).tolist()
    for f in np.logspace(-2, 0.5, 11)
}
log(f"beta_iso {beta_iso:.4g}, beta_inplane {beta_inp:.4g}, beta_dir {beta_dir:.4g}, g_z {g_z:.4g}")

METHODS = {
    "osem": None,
    "scalar": (pair_weights(a0, b0, 1.0, False), beta_iso),
    "inplane": (pair_weights(a0, b0, 1.0), beta_inp),
    "dir": (pair_weights(a0, b0, g_z), beta_dir),
}
for f in args.gz_factors:
    METHODS[f"dir_gz{f:g}"] = (pair_weights(a0, b0, f * g_z), beta_dir)

# --- noise-free probes ---------------------------------------------------------
R = {
    "config": vars(args)
    | {
        "out": str(args.out),
        "tof_ps": tof_ps,
        "img_shape": img_shape,
        "probes": {k: list(v) for k, v in ph.probes.items()},
    },
    "beta_iso": beta_iso,
    "beta_inplane": beta_inp,
    "beta_dir": beta_dir,
    "g_z": g_z,
    "gz_curve_pred_centre": gz_curve,
    "anisotropy_a": {k: float(a_np[v]) for k, v in PROBE_VOX.items()},
    "anisotropy_b": {k: float(b_np[v]) for k, v in PROBE_VOX.items()},
    "meas": {},
    "pred": {},
    "fwhm": {},
    "time_s": {},
}
ARR = {}
probes_img = ph.probe_image(PROBE_VOX, x_s0, 1.0)
for method, cfg in METHODS.items():
    t = time.time()
    try:
        if cfg is None:
            d = np_(ph.osem(ybar + A(ph.probe_image(PROBE_VOX, x_osem0, 1.0)), s, osem_epochs) - x_osem0)
            post = ph.post_filter_for_target(d, centre, args.target, LSF_BOX)
            R["osem_post_filter_mm"] = post
            d = np_(ph.smooth(xp.asarray(d.astype(np.float32), device=dev), post))
        else:
            w, b = cfg
            prior = quadratic(kappa0, w, b)
            R["pred"][method] = {
                k: predicted_resolution(*spectra(prior, v, x_s0), 1.0, vs).tolist()
                for k, v in PROBE_VOX.items()
            }
            x_c = ph.solve(prior, ybar, s, xp.where(fov, x_s0, 0.0), args.num_evals)
            d = np_(ph.solve(prior, ybar + A(probes_img), s, x_c, args.num_evals) - x_c)
    except Exception as e:  # noqa: BLE001 (keep going, e.g. out of memory)
        log(f"{method} FAILED: {e!r}")
        continue
    R["meas"][method] = {k: measured_resolution(d, v, vs, box=LSF_BOX).tolist() for k, v in PROBE_VOX.items()}
    R["fwhm"][method] = {
        k: [fwhm(pr, v[a], vs[a]) for a, pr in enumerate(profiles(d, v))] for k, v in PROBE_VOX.items()
    }
    for k, v in PROBE_VOX.items():
        for a, pr in enumerate(profiles(d, v)):
            ARR[f"profile/{method}/{k}/{'xyz'[a]}"] = pr / d[v]
        ARR[f"xy/{method}/{k}"] = d[:, :, v[2]] / d[v]
        ARR[f"xz/{method}/{k}"] = d[:, v[1], :] / d[v]
    R["time_s"][method] = time.time() - t
    log(method, "MTF50 x/y/z", {k: np.round(m, 2).tolist() for k, m in R["meas"][method].items()})
    log(method, "FWHM  x/y/z", {k: np.round(m, 2).tolist() for k, m in R["fwhm"][method].items()})
    (args.out / "results.json").write_text(json.dumps(R, indent=1))
    np.savez_compressed(args.out / "arrays.npz", **ARR)

# --- noisy data ------------------------------------------------------------------
if args.noisy:
    fac = 1e6 / 3e7
    y = xp.asarray(np.random.default_rng(1).poisson(np_(fac * ybar)).astype(np.float32), device=dev)
    x_osem, x_s, obj = pilot(y, fac * s)
    kappa, a, b = direction_factors(x_s, fac * s, obj)
    uni = ph.regions()[0]
    R["cov"] = {}
    for method in ("osem", "scalar", "inplane", "dir") + tuple(f"dir_gz{f:g}" for f in args.gz_factors):
        try:
            if method == "osem":
                x = ph.smooth(x_osem, R["osem_post_filter_mm"])
            else:
                gz = {"scalar": 1.0, "inplane": 1.0}.get(
                    method, g_z * float(method[6:]) if method.startswith("dir_gz") else g_z
                )
                w = pair_weights(a, b, gz, method != "scalar")
                b_ = {"scalar": beta_iso, "inplane": beta_inp}.get(method, beta_dir)
                x = ph.solve(quadratic(kappa, w, b_), y, fac * s, xp.where(fov, x_s, 0.0), args.num_evals)
        except Exception as e:  # noqa: BLE001
            log(f"noisy {method} FAILED: {e!r}")
            continue
        x = np_(x) / (fac * ph.scale)
        R["cov"][method] = float(x[uni].std() / x[uni].mean())
        ARR[f"noisy/{method}/xy"] = x[:, :, img_shape[2] // 2]
        ARR[f"noisy/{method}/xz"] = x[:, PROBE_VOX["centre"][1], :]
        log(f"noisy {method}: CoV {R['cov'][method]:.4f}")
        (args.out / "results.json").write_text(json.dumps(R, indent=1))
        np.savez_compressed(args.out / "arrays.npz", **ARR)

# --- figures ---------------------------------------------------------------------
done = list(R["meas"])
fig = ph.show_resolution_per_axis(
    {m: R["meas"][m] for m in done},
    names,
    args.target,
    pred={m: R["pred"][m] for m in done if m in R["pred"]},
)
fig.savefig(args.out / "resolution_per_axis.png", dpi=120)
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
(args.out / "log.txt").write_text("\n".join(LOG))
