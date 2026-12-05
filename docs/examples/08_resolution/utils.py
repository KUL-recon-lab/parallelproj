"""Helpers for the resolution examples: a short 3D TOF scanner with an
elliptical body phantom, simulated data, OSEM, a preconditioned L-BFGS-B
MAP solver, probes and figures.

Not an example itself (sphinx-gallery ignores ``utils.py``).
"""

from __future__ import annotations

from copy import copy
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter
from scipy.optimize import Bounds, minimize

import parallelproj.operators
import parallelproj.pet_lors
import parallelproj.pet_scanners
import parallelproj.projectors
import parallelproj.tof
from parallelproj import to_numpy_array
from parallelproj._examples_utils import EXAMPLE_COLORS
from parallelproj.functions import NegPoissonLogL, diagonal_em_preconditioner
from parallelproj.resolution import approximate_fisher_diagonal, measured_resolution

#: probe positions (mm) used by the resolution examples: centre, near the
#: left, right and top edges of the body, in the hot and in the cold region,
#: at the axial end of the scanner (z = -20 mm) and in the uniform background
#: region where the noise is measured
PROBES = {
    "centre": (15.0, 0.0, 0.0),
    "left": (-90.0, -30.0, 0.0),
    "right": (120.0, 25.0, 0.0),
    "top": (15.0, 70.0, 0.0),
    "hot": (-50.0, 20.0, 0.0),
    "cold": (60.0, -15.0, 0.0),
    "axial end": (60.0, 40.0, -20.0),
    "background": (-40.0, -45.0, 0.0),
}
#: half width (voxels) of the box in which a probe response is measured
LSF_BOX = 15


def np_(x) -> np.ndarray:
    """array of any backend -> NumPy float64"""
    return np.asarray(to_numpy_array(x), dtype=np.float64)


class ResolutionPhantom:
    """Scanner, phantom, forward model and noise-free data.

    - scanner: 600 mm diameter, ``num_rings`` rings of 4 mm (default 12:
      44 mm between the first and last ring centre), all ring
      differences, TOF with ``tof_ps`` FWHM (0: non-TOF);
    - image: 128 x 128 x (2 ``num_rings`` - 1) voxels of 2.5 x 2.5 x 2 mm;
    - phantom: elliptical water body (260 x 170 mm) with a hot cylinder
      (activity 4) and a cold "lung" region (activity 0.25, lung
      attenuation), over the whole axial FOV;
    - forward model: attenuation x projector x Gaussian resolution model
      (``res_fwhm_mm``), used for the data and the reconstruction;
    - contamination: scatter (35 % of the trues, the attenuated projection of
      the activity smoothed with 80 mm) and randoms (10 % of the mean
      trues); everything scaled to ``counts`` expected counts (``ybar``).
    """

    voxel_size = (2.5, 2.5, 2.0)

    def __init__(
        self,
        xp,
        dev,
        *,
        tof_ps=200.0,
        res_fwhm_mm=4.0,
        counts=3e7,
        num_subsets=14,
        num_rings=12,
    ):
        self.xp, self.dev = xp, dev
        self.img_shape = (128, 128, 2 * num_rings - 1)
        z_ring = 2.0 * (num_rings - 1)
        scanner = parallelproj.pet_scanners.RegularPolygonPETScannerGeometry(
            xp,
            dev,
            radius=300.0,
            num_sides=28,
            num_lor_endpoints_per_side=16,
            lor_spacing=4.0,
            ring_positions=xp.linspace(-z_ring, z_ring, num_rings, device=dev),
            symmetry_axis=2,
        )
        lor_desc = parallelproj.pet_lors.RegularPolygonPETLORDescriptor(
            scanner,
            parallelproj.pet_lors.Michelogram(
                scanner.num_rings, max_ring_difference=num_rings - 1, span=1
            ),
            radial_trim=100,
            sinogram_order=parallelproj.pet_lors.SinogramSpatialAxisOrder.RVP,
        )
        proj = parallelproj.projectors.RegularPolygonPETProjector(
            lor_desc, img_shape=self.img_shape, voxel_size=self.voxel_size
        )

        # phantom (NumPy, x y z)
        self.coords = [
            (np.arange(n) - (n - 1) / 2) * vs
            for n, vs in zip(self.img_shape, self.voxel_size)
        ]
        # probes; the axial-end probe in the second plane
        self.probes = dict(PROBES)
        self.probes["axial end"] = (*PROBES["axial end"][:2], float(self.coords[2][1]))
        X, Y, Z = np.meshgrid(*self.coords, indexing="ij")
        self.X, self.Y, self.Z = X, Y, Z
        self.body = ((X - 15) / 130) ** 2 + (Y / 85) ** 2 <= 1
        hot = (X + 50) ** 2 + (Y - 20) ** 2 <= 25**2
        cold = ((X - 60) / 30) ** 2 + ((Y + 15) / 25) ** 2 <= 1
        self.x_true_np = np.zeros(self.img_shape, np.float32)
        self.x_true_np[self.body] = 1.0
        self.x_true_np[hot] = 4.0
        self.x_true_np[cold] = 0.25
        self.mu_np = np.zeros(self.img_shape, np.float32)
        self.mu_np[self.body] = 0.0096  # 1/mm, water
        self.mu_np[cold] = 0.003  # lung
        att_sino = xp.exp(-proj(xp.asarray(self.mu_np, device=dev)))  # non-TOF

        if tof_ps > 0:
            # sigma along the LOR: FWHM (ps) * c/2 (0.15 mm/ps) / 2.3548; TOF
            # bins of about 1.5 sigma covering +-180 mm
            sigma_tof = tof_ps * 0.15 / 2.3548
            num_tofbins = 2 * int(np.ceil(180.0 / (1.5 * sigma_tof))) + 1
            proj.tof_parameters = parallelproj.tof.TOFParameters(
                num_tofbins=num_tofbins,
                tofbin_width=360.0 / num_tofbins,
                sigma_tof=sigma_tof,
            )
        self._res_model = self.gaussian_filter(res_fwhm_mm)
        self.A = self._system_model(proj, att_sino)
        self._proj, self._att = proj, att_sino

        # ordered subsets (views) for OSEM
        self.num_subsets = num_subsets
        views, self.slices = proj.lor_descriptor.get_distributed_views_and_slices(
            num_subsets, len(proj.out_shape)
        )
        _, slices3 = proj.lor_descriptor.get_distributed_views_and_slices(
            num_subsets, 3
        )
        proj.clear_cached_lor_endpoints()
        self.A_sub = []
        for k in range(num_subsets):
            p = copy(proj)
            p.views = views[k]
            self.A_sub.append(self._system_model(p, att_sino[slices3[k]]))
        ones = lambda op: xp.ones(op.out_shape, dtype=xp.float32, device=dev)
        self.S_sub = [Ak.adjoint(ones(Ak)) for Ak in self.A_sub]
        self.S = self.A.adjoint(ones(self.A))
        self.fov = self.S > 1e-3 * xp.max(self.S)
        self.fov_np = np_(self.fov) > 0

        # noise-free data
        x_true = xp.asarray(self.x_true_np, device=dev)
        trues = self.A(x_true)
        scatter = self.A(self.smooth(x_true, 80.0))
        scatter = 0.35 * float(xp.sum(trues)) / float(xp.sum(scatter)) * scatter
        s = scatter + 0.1 * float(xp.mean(trues))
        self.scale = counts / float(xp.sum(trues + s))  # activity 1 -> counts
        self.s = self.scale * s
        self.ybar = self.scale * trues + self.s

    def _system_model(self, p, att):
        xp = self.xp
        att_values = (
            xp.broadcast_to(xp.expand_dims(att, axis=-1), p.out_shape) if p.tof else att
        )
        return parallelproj.operators.CompositeLinearOperator(
            (
                parallelproj.operators.ElementwiseMultiplicationOperator(att_values),
                p,
                self._res_model,
            )
        )

    def gaussian_filter(self, fwhm_mm):
        return parallelproj.operators.GaussianFilterOperator(
            self.img_shape, sigma=[fwhm_mm / (2.3548 * vs) for vs in self.voxel_size]
        )

    def smooth(self, x, fwhm_mm):
        """Gaussian post-filter (FWHM in mm)"""
        return self.gaussian_filter(fwhm_mm)(x)

    def osem(self, y, s, epochs):
        """OSEM in the FOV, started from a uniform image"""
        xp = self.xp
        x0 = float(xp.sum(y) - xp.sum(s)) / float(xp.sum(self.S))
        x = xp.where(
            self.fov,
            xp.full(self.img_shape, x0, dtype=xp.float32, device=self.dev),
            0.0,
        )
        for _ in range(epochs):
            for k, (Ak, Sk, sl) in enumerate(zip(self.A_sub, self.S_sub, self.slices)):
                ratio = Ak.adjoint(y[sl] / (Ak(x) + s[sl]))
                x = xp.where(self.fov, x / xp.where(self.fov, Sk, 1.0) * ratio, 0.0)
        return x

    def solve(self, prior, y, s, x_start, num_eval):
        """MAP reconstruction min_x D(A x + s; y) + prior(x), x >= 0 in the FOV,
        with the Poisson deviance D (:class:`.NegPoissonLogL`, value and
        gradient): L-BFGS-B (SciPy) on u = x / d with d = sqrt(diagonal EM
        preconditioner at x_start, data term and majorizer curvature of the
        prior), at most ``num_eval`` evaluations (one forward and one back
        projection each).  Returns the image with the lowest objective."""
        xp, A, fov_np = self.xp, self.A, self.fov_np
        nll = NegPoissonLogL(y)  # evaluated on ybar = A x + s, summed in float64
        d = np_(diagonal_em_preconditioner(x_start, self.S, prior, mask=self.fov))[
            fov_np
        ]
        d = np.sqrt(np.maximum(d, 1e-12 * d.max()))
        best = [np.inf, x_start]

        def fun(u):
            z = np.zeros(self.img_shape, dtype=np.float32)
            z[fov_np] = d * u
            x = xp.asarray(z, device=self.dev)
            yb = A(x) + s
            f = float(nll(yb)) + float(prior(x))
            if f < best[0]:
                best[:] = [f, x]
            g = A.adjoint(nll.gradient(yb)) + prior.gradient(x)
            return f, d * np_(g)[fov_np]

        minimize(
            fun,
            np_(x_start)[fov_np] / d,
            jac=True,
            method="L-BFGS-B",
            bounds=Bounds(0, np.inf),
            options={"maxiter": num_eval, "maxfun": num_eval, "ftol": 0.0, "gtol": 0.0},
        )
        return best[1]

    def angular_fisher_diagonals(self, x, s, num_groups=12):
        """Fisher diagonals of groups of contiguous views.

        Splits the views into ``num_groups`` groups of contiguous transaxial
        LOR directions and returns, per group g, the approximate Fisher
        diagonal ``A_g^T (A_g 1 / (A_g x + s_g))`` (they sum to the Fisher
        diagonal of all data: one forward and one back projection in total)
        and the mean transaxial LOR direction ``theta_g`` (rad, in [0, pi)).
        """
        xp, proj = self.xp, self._proj
        ld = proj.lor_descriptor
        va, nv = ld.view_axis_num, ld.num_views
        # transaxial direction of every view (mean over radial bins and planes,
        # angles mod pi averaged as doubled angles)
        xs, xe = ld.get_lor_coordinates()
        d = np.moveaxis(np_(xe - xs), va, 0).reshape(nv, -1, 3)
        z2 = np.mean((d[..., 0] + 1j * d[..., 1]) ** 2 / np.sum(d[..., :2] ** 2, -1), 1)
        bounds = np.linspace(0, nv, num_groups + 1).astype(int)
        proj.clear_cached_lor_endpoints()
        F_g, theta_g = [], []
        for a, b in pairwise(bounds):
            p = copy(proj)
            p.views = xp.arange(int(a), int(b), device=self.dev)
            sl = [slice(None)] * len(proj.out_shape)
            sl[va] = slice(int(a), int(b))
            A_g = self._system_model(p, self._att[tuple(sl[:3])])
            F_g.append(approximate_fisher_diagonal(A_g, s[tuple(sl)], x))
            theta_g.append((np.angle(np.mean(z2[a:b])) / 2) % np.pi)
        return F_g, np.asarray(theta_g)

    # --- probes ------------------------------------------------------------

    def probe_voxels(self, probes, box):
        """voxel indices of the probe positions (mm); raises if two probes are
        within ``box`` voxels of each other (they could not be measured in one
        reconstruction)"""
        vox = {
            k: tuple(int(np.argmin(np.abs(c - v))) for c, v in zip(self.coords, p))
            for k, p in probes.items()
        }
        for a, va in vox.items():
            for b, vb in vox.items():
                if a < b and all(abs(p - q) <= box for p, q in zip(va, vb)):
                    raise ValueError(
                        f"probes {a} and {b} are too close to be measured together"
                    )
        return vox

    def probe_image(self, probe_vox, x_ref, amp):
        """single-voxel probes of ``amp`` times x_ref at the probe voxels"""
        e = np.zeros(self.img_shape, np.float32)
        for v in probe_vox.values():
            e[v] = amp * float(x_ref[v])
        return self.xp.asarray(e, device=self.dev)

    def post_filter_for_target(self, response, voxel, target_fwhm_mm, box):
        """FWHM (mm) of the Gaussian post-filter that gives ``response`` the
        measured transaxial resolution ``target_fwhm_mm`` at ``voxel``
        (bisection; 0 if the response is already blurrier)"""
        r = self.xp.asarray(response.astype(np.float32), device=self.dev)
        lo, hi = 0.0, 20.0
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            f = measured_resolution(
                np_(self.smooth(r, mid)), voxel, self.voxel_size, box=box
            )[:2].mean()
            lo, hi = (mid, hi) if f < target_fwhm_mm else (lo, mid)
        return 0.5 * (lo + hi)

    # --- noise metrics -----------------------------------------------------

    def regions(self):
        """uniform background region (for the CoV), cores of the hot and cold
        regions, and the region outside the body (at least 3 voxels away)"""
        X, Y, Z = self.X, self.Y, self.Z
        uni = (((X + 40) / 25) ** 2 + ((Y + 45) / 20) ** 2 <= 1) & (np.abs(Z) < 15)
        hot = ((X + 50) ** 2 + (Y - 20) ** 2 <= 15**2) & (np.abs(Z) < 15)
        cold = (((X - 60) / 20) ** 2 + ((Y + 15) / 15) ** 2 <= 1) & (np.abs(Z) < 15)
        outside = ~binary_dilation(self.body, iterations=3) & self.fov_np
        return uni, hot, cold, outside

    def isolated_hot_voxels(self, x):
        """number of voxels with no neighbour above half their value that are
        above 3 times the median in the body (inside), or above that median
        (outside, at least 3 voxels from the body)"""
        fp = np.ones((3, 3, 3), bool)
        fp[1, 1, 1] = False
        med = np.median(x[self.body])
        iso = maximum_filter(x, footprint=fp, mode="constant") < 0.5 * x
        outside = self.regions()[3]
        return int((iso & self.body & (x > 3 * med)).sum()), int(
            (iso & outside & (x > med)).sum()
        )

    # --- figures -----------------------------------------------------------

    def show_resolution_per_axis(self, meas, names, target_fwhm_mm=None, pred=None):
        """measured resolution per axis (one panel each) at the probes, for
        several methods (``meas[method][probe]`` = resolution in x, y, z);
        optional predictions ``pred[method][probe]`` as open markers"""
        fig, axs = plt.subplots(
            1, 3, figsize=(13, 3.8), layout="constrained", sharey=True
        )
        markers = "os^Dv"
        for a, (ax, lab) in enumerate(zip(axs, "xyz")):
            for i, (method, m) in enumerate(meas.items()):
                ax.plot(
                    np.arange(len(names)) + 0.12 * (i - (len(meas) - 1) / 2),
                    [m[k][a] for k in names],
                    markers[i % len(markers)],
                    ms=7,
                    color=EXAMPLE_COLORS[i % len(EXAMPLE_COLORS)],
                    label=method,
                )
                if pred is not None and method in pred:
                    ax.plot(
                        np.arange(len(names)) + 0.12 * (i - (len(meas) - 1) / 2),
                        [pred[method][k][a] for k in names],
                        markers[i % len(markers)],
                        ms=11,
                        mfc="none",
                        mec=EXAMPLE_COLORS[i % len(EXAMPLE_COLORS)],
                        mew=1.2,
                    )
            if target_fwhm_mm is not None:
                ax.axhline(target_fwhm_mm, color="0.5", lw=1, ls="--")
            ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
            ax.set_title(f"resolution along {lab}")
        axs[0].set_ylabel("resolution (mm)")
        axs[0].legend(fontsize="small")
        return fig

    def show_profiles(self, responses, voxel, half_width=12):
        """profiles of the responses through ``voxel`` along x, y and z,
        normalised to the value at the voxel"""
        fig, axs = plt.subplots(
            1, 3, figsize=(13, 3.4), layout="constrained", sharey=True
        )
        for a, (ax, lab) in enumerate(zip(axs, "xyz")):
            lo = max(voxel[a] - half_width, 0)
            hi = min(voxel[a] + half_width + 1, self.img_shape[a])
            r = (np.arange(lo, hi) - voxel[a]) * self.voxel_size[a]
            for i, (method, d) in enumerate(responses.items()):
                sl = list(voxel)
                sl[a] = slice(lo, hi)
                ax.plot(
                    r,
                    d[tuple(sl)] / d[voxel],
                    ".-",
                    color=EXAMPLE_COLORS[i % len(EXAMPLE_COLORS)],
                    label=method,
                )
            ax.axhline(0, color="0.5", lw=0.8)
            ax.set_xlabel(f"{lab} (mm)")
            ax.set_title(f"profile along {lab}")
        axs[0].legend(fontsize="small")
        return fig

    def _extents(self):
        c = self.coords
        return [c[0][0], c[0][-1], c[1][0], c[1][-1]], [
            c[0][0],
            c[0][-1],
            c[2][0],
            c[2][-1],
        ]

    def show_phantom(self, probes, probe_vox):
        """activity (transaxial and coronal) with the probes, and attenuation"""
        ext, ext_xz = self._extents()
        iz, iy0 = self.img_shape[2] // 2, probe_vox["centre"][1]
        fig, ax = plt.subplot_mosaic(
            [["act", "mu"], ["cor", "cor"]],
            figsize=(10, 6.2),
            layout="constrained",
            height_ratios=[1, 0.45],
        )
        ax["act"].imshow(
            self.x_true_np[:, :, iz].T, origin="lower", cmap="Greys", extent=ext
        )
        ax["mu"].imshow(
            self.mu_np[:, :, iz].T, origin="lower", cmap="Greys", extent=ext
        )
        ax["cor"].imshow(
            self.x_true_np[:, iy0, :].T, origin="lower", cmap="Greys", extent=ext_xz
        )
        for name, (px, py, pz) in probes.items():
            ax["act"].plot(px, py, "o", mfc="none", mec=EXAMPLE_COLORS[0], ms=9, mew=2)
            ax["act"].annotate(
                name + (f" (z = {pz:g} mm)" if pz else ""),
                (px, py),
                xytext=(6, 6),
                textcoords="offset points",
                color=EXAMPLE_COLORS[0],
                fontsize="small",
            )
            ax["cor"].plot(
                px, pz, "o", mfc="none", mec=EXAMPLE_COLORS[0], ms=7, mew=1.5
            )
        ax["act"].set_title("activity (transaxial, z = 0) and probe positions")
        ax["mu"].set_title("attenuation")
        ax["cor"].set_title(
            "activity (coronal, y = 0), probes projected onto this plane"
        )
        for a in ("act", "mu", "cor"):
            ax[a].set_xlabel("x (mm)")
            ax[a].set_ylabel("z (mm)" if a == "cor" else "y (mm)")
        return fig

    def show_responses(self, responses, probe_vox, half_width=12):
        """per method (rows: transaxial x-y and coronal x-z slice) and probe
        (columns): the response around the probe, normalised to its value at
        the probe"""
        names = list(probe_vox)
        fig, axs = plt.subplots(
            2 * len(responses),
            len(names),
            figsize=(13, 3.2 * len(responses)),
            layout="constrained",
            height_ratios=[1, 0.75] * len(responses),
        )
        w = (half_width + 0.5) * self.voxel_size[0]
        z = self.coords[2]
        for i, (method, d) in enumerate(responses.items()):
            for j, k in enumerate(names):
                v = probe_vox[k]
                sx = slice(v[0] - half_width, v[0] + half_width + 1)
                sy = slice(v[1] - half_width, v[1] + half_width + 1)
                for row, crop, e in (
                    (2 * i, d[sx, sy, v[2]], [-w, w, -w, w]),
                    (
                        2 * i + 1,
                        d[sx, v[1], :],
                        [-w, w, z[0] - z[v[2]], z[-1] - z[v[2]]],
                    ),
                ):
                    axs[row, j].imshow(
                        crop.T / d[v],
                        origin="lower",
                        cmap="Greys",
                        vmin=-0.1,
                        vmax=1,
                        extent=e,
                    )
                    axs[row, j].set_xticks([])
                    axs[row, j].set_yticks([])
                axs[0, j].set_title(k)
            axs[2 * i, 0].set_ylabel(f"{method}\nx-y", fontsize="small")
            axs[2 * i + 1, 0].set_ylabel("x-z", fontsize="small")
        return fig

    def show_images(self, images, iy, vmax=2.5):
        """transaxial (z = 0) and coronal (y = coords[1][iy]) slices of images
        in units of the true activity"""
        ext, ext_xz = self._extents()
        fig, axs = plt.subplots(
            2,
            len(images),
            figsize=(4 * len(images), 4.2),
            layout="constrained",
            height_ratios=[1, 0.3],
            squeeze=False,
        )
        kw = {"origin": "lower", "cmap": "Greys", "vmin": 0, "vmax": vmax}
        for j, (title, x) in enumerate(images.items()):
            axs[0, j].imshow(x[:, :, self.img_shape[2] // 2].T, extent=ext, **kw)
            axs[0, j].set_ylim(-100, 100)
            axs[1, j].imshow(x[:, iy, :].T, extent=ext_xz, **kw)
            axs[0, j].set_title(title, fontsize="small")
            for a in axs[:, j]:
                a.set_xticks([])
                a.set_yticks([])
        axs[0, 0].set_ylabel("transaxial", fontsize="small")
        axs[1, 0].set_ylabel("coronal", fontsize="small")
        return fig
