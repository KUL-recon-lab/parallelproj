"""Helpers for the resolution example.

- reconstruction: :func:`osem` and :func:`map_svrg` (preconditioned SVRG
  MAP), independent of the phantom;
- :class:`ResolutionPhantom`: a 3D TOF scanner (by default 24 rings, 11.5 cm
  axial FOV), a torso phantom with arms, the forward model (attenuation,
  projector, shift-variant sinogram and image-based resolution models),
  simulated data, the Fisher information of groups of views and probes;
- figures: :func:`show_images`, :func:`show_resolution_per_axis`,
  :func:`show_responses` and :func:`show_profiles`.

Not an example itself (sphinx-gallery ignores ``*_utils.py``).
"""

from __future__ import annotations

import math
from copy import copy
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
from array_api_compat import array_namespace, device

import parallelproj.operators
import parallelproj.pet_lors
import parallelproj.pet_scanners
import parallelproj.projectors
import parallelproj.tof
from parallelproj import to_numpy_array
from parallelproj._examples_utils import EXAMPLE_COLORS
from parallelproj.functions import NegPoissonLogL, diagonal_em_preconditioner
from parallelproj.resolution import (
    doi_radial_kernel,
    mean_interaction_depth,
    sinogram_radial_positions,
)
from map_resolution import approximate_fisher_diagonal  # WIP module next to this file

#: half width (voxels) of the box in which a probe response is measured
LSF_BOX = 15
#: FWHM = FWHM_TO_SIGMA * sigma
FWHM_TO_SIGMA = 2 * math.sqrt(2 * math.log(2))


def np_(x) -> np.ndarray:
    """array of any backend -> NumPy float64"""
    return np.asarray(to_numpy_array(x), dtype=np.float64)


# --- reconstruction ------------------------------------------------------


def osem(A_sub, slices, y, s, fov, epochs):
    """OSEM with the subset forward models ``A_sub`` and data ``slices``, in
    the (boolean) ``fov``, started from a uniform image"""
    xp = array_namespace(y)
    S_sub = [Ak.adjoint(xp.ones_like(y[sl])) for Ak, sl in zip(A_sub, slices)]
    S = sum(S_sub)
    x0 = float(xp.sum(y) - xp.sum(s)) / float(xp.sum(S))
    x = xp.where(fov, xp.full(S.shape, x0, dtype=xp.float32, device=device(S)), 0.0)
    for _ in range(epochs):
        for Ak, Sk, sl in zip(A_sub, S_sub, slices):
            ratio = Ak.adjoint(y[sl] / (Ak(x) + s[sl]))
            x = xp.where(fov, x / xp.where(fov, Sk, 1.0) * ratio, 0.0)
    return x


def map_svrg(A_sub, slices, prior, y, s, x_start, fov, num_epochs, seed=1):
    """MAP reconstruction min_x sum_k D_k(A_k x + s_k; y_k) + prior(x),
    x >= 0 in the (boolean) ``fov``, with the Poisson deviance D_k of the
    subsets (forward models ``A_sub``, data ``slices``): preconditioned SVRG
    with step size 1.

    At the start of every second epoch (the anchor), all subset gradients are
    stored, the diagonal preconditioner (EM preconditioner plus the
    separable majorizer curvature of the prior,
    :func:`.diagonal_em_preconditioner`) is updated and a full gradient step
    is taken; the other updates use the variance-reduced gradient, with the
    subsets in random order.  Returns the image and the objective at the
    anchors and of the final image (it must decrease)."""
    xp = array_namespace(y)
    n = len(A_sub)
    nll = [NegPoissonLogL(y[sl]) for sl in slices]
    S = sum(Ak.adjoint(xp.ones_like(y[sl])) for Ak, sl in zip(A_sub, slices))

    def subset_gradient(k, x):
        yb = A_sub[k](x) + s[slices[k]]
        return A_sub[k].adjoint(nll[k].gradient(yb)), float(nll[k](yb))

    rng = np.random.default_rng(seed)
    x = xp.where(fov, x_start, 0.0)
    objective = []
    for epoch in range(num_epochs):
        if epoch % 2 == 0:  # anchor
            g_anchor, d = zip(*(subset_gradient(k, x) for k in range(n)))
            objective.append(sum(d) + float(prior(x)))
            g_full = sum(g_anchor)
            p = xp.where(fov, diagonal_em_preconditioner(x, S, prior, mask=fov), 0.0)
            x = xp.clip(x - p * (g_full + prior.gradient(x)), 0, None)
        for k in rng.permutation(n):
            g = g_full + n * (subset_gradient(k, x)[0] - g_anchor[k])
            x = xp.clip(x - p * (g + prior.gradient(x)), 0, None)
    # objective of the final image (one forward projection)
    d = sum(float(nll[k](A_sub[k](x) + s[slices[k]])) for k in range(n))
    objective.append(d + float(prior(x)))
    return x, objective


# --- phantoms ---------------------------------------------------------------

#: half size (mm) of the image in x and y, radius (mm) of the object incl. 5 %
#: margin, and the minimum half axial FOV (mm) of each phantom
PHANTOM_SIZES = {
    "torso": {"half_xy": (228.0, 105.0), "r_obj": 231.0, "min_z": 57.0},
    "head": {"half_xy": (80.0, 100.0), "r_obj": 100.0, "min_z": 145.0},
}


def _ellipsoid(X, Y, Z):
    def ell(cx, cy, rx, ry, cz=0.0, rz=np.inf):
        """ellipsoid (an elliptical cylinder for rz = inf)"""
        return ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 + ((Z - cz) / rz) ** 2 <= 1

    return ell


def torso_phantom(X, Y, Z, z_ring, z_end):
    """torso with arms: activity, attenuation (1/mm), probes (mm), the probes
    for the profile figure and the slices to show (mm)"""
    ell = _ellipsoid(X, Y, Z)
    # the torso tapers by 8 % from z = -z_ring to z = +z_ring
    taper = 1 - 0.04 * (1 + Z / z_ring)
    torso = (X / (170 * taper)) ** 2 + (Y / (95 * taper)) ** 2 <= 1
    body = torso | ell(-198, 0, 20, 30) | ell(198, 0, 20, 30)
    # lungs: ellipsoids ending at z = -50 mm (diaphragm), liver below
    lungs = ell(-75, 15, 50, 55, 30, 80) | ell(75, 15, 50, 55, 30, 80)
    liver = ell(50, -5, 85, 60, -60, 35) & torso
    bone = ell(0, -65, 15, 15) | ell(-198, -5, 7, 7) | ell(198, -5, 7, 7)
    x, mu = np.zeros(X.shape, np.float32), np.zeros(X.shape, np.float32)
    x[body], mu[body] = 1.0, 0.0096  # water (1/mm)
    x[liver] = 2.0
    x[lungs], mu[lungs] = 0.15, 0.003
    x[bone], mu[bone] = 0.5, 0.0172
    x[ell(0, 35, 20, 20, 5, 30)] = 5.0  # heart
    x[ell(112, 15, 6, 6, 0, 6)] = 4.0  # spherical lesion
    probes = {
        "centre": (0.0, -25.0, 0.0),
        "near heart": (0.0, 65.0, 0.0),
        "lung": (-75.0, 15.0, 0.0),
        "hot lesion": (112.0, 15.0, 0.0),
        "next to spine": (-25.0, -65.0, 0.0),
        "arm": (198.0, 15.0, 0.0),
        "body edge": (-150.0, 20.0, 0.0),
        "background": (60.0, -55.0, 0.0),
        "lung, z/2": (60.0, 40.0, z_end / 2),
        "lung base": (-75.0, 15.0, -42.0),
        "liver": (60.0, -20.0, -52.0),
        "axial end": (-60.0, -50.0, z_end),
    }
    slices = {"y_mm": 20.0, "z_mm": 0.0}  # through lungs, heart, lesion
    return x, mu, probes, ["centre", "lung", "arm", "axial end"], slices


def head_phantom(X, Y, Z, z_ring, z_end):
    """head and neck (brain scanner): activity, attenuation (1/mm), probes
    (mm), the probes for the profile figure and the slices to show (mm).  The head (150 x 190 x 220 mm) reaches the top of the FOV, the
    neck the bottom."""
    ell = _ellipsoid(X, Y, Z)
    zc = 40.0  # centre of the head
    head = ell(0, 0, 75, 95, zc, 110)
    brain = ell(0, 0, 68, 88, zc, 103)  # inside the skull
    white = ell(0, 0, 60, 80, zc, 95)  # inside an 8 mm cortex
    neck = ell(0, -10, 55, 60) & (Z < zc)
    x, mu = np.zeros(X.shape, np.float32), np.zeros(X.shape, np.float32)
    x[head | neck], mu[head | neck] = 1.0, 0.0096
    x[head & ~brain], mu[head & ~brain] = 0.3, 0.0172  # skull
    x[ell(0, -25, 8, 8) & neck & ~head] = 0.3  # cervical spine
    mu[ell(0, -25, 8, 8) & neck & ~head] = 0.0172
    x[brain] = 3.0  # grey matter (cortex), 3:1 to white matter
    x[white] = 1.0  # white matter
    x[ell(-22, 5, 10, 15, zc, 12) | ell(22, 5, 10, 15, zc, 12)] = 3.0  # basal g.
    x[ell(-10, 5, 6, 25, zc + 10, 18) | ell(10, 5, 6, 25, zc + 10, 18)] = 0.2
    x[ell(0, -55, 45, 25, -20, 22) & brain] = 3.0  # cerebellum
    x[ell(35, 40, 5, 5, zc + 30, 5)] = 6.0  # small hot lesion
    probes = {
        "centre": (0.0, 30.0, 0.0),
        "white matter": (-35.0, 40.0, zc + 5),
        "basal ganglia": (-22.0, 5.0, zc),
        "next to ventricle": (18.0, -10.0, zc + 20),
        "cortex, front": (0.0, 84.0, zc),
        "cortex, side": (-64.0, 0.0, zc),
        "hot lesion": (35.0, 40.0, zc + 30),
        "cerebellum": (20.0, -55.0, -20.0),
        "white m., z/2": (-30.0, -40.0, z_end / 2),
        "neck": (20.0, 15.0, -z_end / 2),
        "axial end, top": (0.0, 0.0, z_end),
        "axial end, neck": (0.0, 15.0, -z_end),
    }
    slices = {"y_mm": 0.0, "z_mm": zc}  # through ventricles, basal ganglia
    profiles = ["centre", "cortex, side", "cerebellum", "axial end, top"]
    return x, mu, probes, profiles, slices


PHANTOMS = {"torso": torso_phantom, "head": head_phantom}


# --- scanner, phantom, forward model, data, probes ----------------------------


class ResolutionPhantom:
    """Scanner, torso phantom, forward model and noise-free data.

    - scanner: detector face at ``radius_mm`` (default 400 mm), modules of
      64 mm (37 at the default radius) with crystals every
      ``crystal_pitch_mm`` (default 16/3 mm: 12 per module, 444 per ring) of
      depth ``crystal_depth_mm`` (default 12 mm, LYSO: attenuation
      ``crystal_mu`` = 0.087 / mm), ``num_rings`` rings of
      ``ring_spacing_mm`` (default 24 x 5 mm: 11.5 cm between the first and
      last ring centre), ring differences up to ``max_ring_difference``, TOF
      with ``tof_ps`` FWHM (0: non-TOF).  The LOR endpoints lie at the mean
      depth of interaction (:func:`.mean_interaction_depth`);
    - image: isotropic voxels of ``voxel_mm``, covering the body
      transaxially and the scanner axially;
    - phantom (``phantom="torso"``, see :func:`torso_phantom`; or
      ``"head"``, a head and neck for a brain scanner, see
      :func:`head_phantom`): elliptical torso (340 x 190 mm at the centre, tapering by 8 %
      along z, water) with two arms (incl.
      bone), lungs (activity 0.15, lung attenuation), spine (activity 0.5,
      bone attenuation), a hot heart (activity 5, an ellipsoid), a liver
      (activity 2) below the lungs (ellipsoids ending at z = -50 mm), and a
      small spherical hot lesion (activity 4) at the lateral edge of a lung;
    - forward model :math:`A = M R_\\mathrm{sino} P R_\\mathrm{img}`
      (attenuation, sinogram resolution model, projector, image resolution
      model), used for the data and the reconstruction.  The image model is
      a Gaussian of FWHM ``res_fwhm_mm`` (scalar or per axis; default 2 mm).
      The sinogram model blurs every view along the radial axis with a
      shift-variant kernel (:func:`.doi_radial_kernel`): the depth of
      interaction (parallax) blurring, which grows towards the edge of the
      FOV, and a Gaussian of ``sino_fwhm_mm`` (default 1.2 mm; narrower than
      the radial bins, it mainly smooths the parallax distribution).
      Together about 2 mm FWHM in x, y and z at the centre and about 4 mm
      radially at the edge of the torso: an optimistic scanner, see the
      example.  ``crystal_depth_mm=0`` and ``sino_fwhm_mm=0`` give a
      shift-invariant image model alone;
    - contamination: scatter (35 % of the trues, the attenuated projection of
      the activity smoothed with 80 mm) and randoms (10 % of the mean
      trues); everything scaled to ``counts`` expected counts (``ybar``).
    """

    def __init__(
        self,
        xp,
        dev,
        *,
        voxel_mm=2.0,
        tof_ps=200.0,
        res_fwhm_mm=2.0,
        sino_fwhm_mm=1.2,
        crystal_depth_mm=12.0,
        crystal_mu=0.087,
        crystal_pitch_mm=16 / 3,
        radius_mm=400.0,
        counts=3e7,
        num_rings=24,
        ring_spacing_mm=5.0,
        max_ring_difference=21,
        phantom="torso",
    ):
        self.xp, self.dev = xp, dev
        size = PHANTOM_SIZES[phantom]
        r_obj = size["r_obj"]
        z_ring = ring_spacing_mm * (num_rings - 1) / 2
        if z_ring < size["min_z"]:
            raise ValueError(
                f"the {phantom} phantom needs an axial FOV of at least "
                f"{2 * size['min_z']:.0f} mm"
            )
        if radius_mm < 1.1 * r_obj:
            raise ValueError(f"the radius must be at least {1.1 * r_obj:.0f} mm")
        # modules of 64 mm crystals (sides of about 68 mm: 37 at 400 mm)
        n_mod = round(math.pi / math.atan(33.8 / radius_mm))
        # LOR endpoints at the mean depth of interaction
        self.depth_mm = (
            mean_interaction_depth(crystal_depth_mm, crystal_mu)
            if crystal_depth_mm > 0
            else 0.0
        )
        r_ep = radius_mm + self.depth_mm
        n_side = max(1, round(64.0 / crystal_pitch_mm))
        self.voxel_size = (voxel_mm,) * 3
        self.img_shape = (
            2 * math.ceil(size["half_xy"][0] / voxel_mm),
            2 * math.ceil(size["half_xy"][1] / voxel_mm),
            round(2 * z_ring / voxel_mm) + 1,
        )
        scanner = parallelproj.pet_scanners.RegularPolygonPETScannerGeometry(
            xp,
            dev,
            radius=r_ep,
            num_sides=n_mod,
            num_lor_endpoints_per_side=n_side,
            lor_spacing=64.0 / n_side,
            ring_positions=xp.linspace(-z_ring, z_ring, num_rings, device=dev),
            symmetry_axis=2,
        )
        # radial bins: only those through the body, plus 20 mm for the
        # parallax blurring towards larger |s|
        n_end = n_mod * n_side
        r_bin = math.pi * radius_mm / n_end
        lor_desc = parallelproj.pet_lors.RegularPolygonPETLORDescriptor(
            scanner,
            parallelproj.pet_lors.Michelogram(
                num_rings, max_ring_difference=max_ring_difference, span=1
            ),
            radial_trim=int((n_end - 2 * (r_obj + 20.0) / r_bin) / 2),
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
        X, Y, Z = np.meshgrid(*self.coords, indexing="ij")
        # probes at the axial ends: 2 rings inside the last ring
        z_end = z_ring - 2 * ring_spacing_mm
        x, mu, self.probes, self.profile_probes, self.slices_mm = PHANTOMS[phantom](
            X, Y, Z, z_ring, z_end
        )
        del X, Y, Z
        self.x_true_np, self.mu_np = x, mu
        att_sino = xp.exp(-proj(xp.asarray(mu, device=dev)))  # non-TOF

        if tof_ps > 0:
            # sigma along the LOR: FWHM (ps) * c/2 (0.15 mm/ps) / 2.3548; TOF
            # bins of about 1.5 sigma covering the body
            sigma_tof = tof_ps * 0.15 / FWHM_TO_SIGMA
            half = 1.05 * r_obj
            num_tofbins = 2 * math.ceil(half / (1.5 * sigma_tof)) + 1
            proj.tof_parameters = parallelproj.tof.TOFParameters(
                num_tofbins=num_tofbins,
                tofbin_width=2 * half / num_tofbins,
                sigma_tof=sigma_tof,
            )
        self.data_shape = proj.out_shape
        self.res_fwhm_mm = (
            (float(res_fwhm_mm),) * 3
            if np.isscalar(res_fwhm_mm)
            else tuple(float(f) for f in res_fwhm_mm)
        )
        self._res_model = self.gaussian_filter(res_fwhm_mm)
        self._sino_kernel = self._radial_kernel(
            lor_desc, radius_mm, r_ep, crystal_depth_mm, crystal_mu, sino_fwhm_mm
        )
        self.A = self._system_model(proj, att_sino)
        self.proj, self._att = proj, att_sino

        self.S = self.A.adjoint(xp.ones(self.data_shape, dtype=xp.float32, device=dev))
        self.fov = self.S > 1e-3 * xp.max(self.S)

        # noise-free data
        x_true = xp.asarray(x, device=dev)
        trues = self.A(x_true)
        scatter = self.A(self.smooth(x_true, 80.0))
        scatter = 0.35 * float(xp.sum(trues)) / float(xp.sum(scatter)) * scatter
        s = scatter + 0.1 * float(xp.mean(trues))
        self.scale = counts / float(xp.sum(trues + s))  # activity 1 -> counts
        self.s = self.scale * s
        self.ybar = self.scale * trues + self.s

    def _radial_kernel(self, lor_desc, r_face, r_ep, depth, mu, fwhm):
        """radial sinogram kernel (``None``: no sinogram model); sets
        ``self.s_rad`` (radial positions, mm) and ``self.sino_kernel`` (NumPy)"""
        s = sinogram_radial_positions(lor_desc).mean(axis=0)
        self.s_rad, self.sino_kernel = s, None
        if depth <= 0 and fwhm <= 0:
            return None
        sigma = fwhm / FWHM_TO_SIGMA
        if depth > 0:
            k = doi_radial_kernel(s, r_face, r_ep, depth, mu, sigma=sigma)
        else:
            k = np.exp(-0.5 * ((s[:, None] - s[None, :]) / max(sigma, 1e-6)) ** 2)
            k /= k.sum(axis=0, keepdims=True)
        self.sino_kernel = k
        return self.xp.asarray(k.astype(np.float32), device=self.dev)

    def _system_model(self, p, att):
        xp = self.xp
        att_values = (
            xp.broadcast_to(xp.expand_dims(att, axis=-1), p.out_shape) if p.tof else att
        )
        ops = [parallelproj.operators.ElementwiseMultiplicationOperator(att_values)]
        if self._sino_kernel is not None:
            ops.append(
                parallelproj.pet_lors.SinogramResolutionOperator(
                    p.lor_descriptor,
                    radial_kernel=self._sino_kernel,
                    views=p.views,
                    num_tof_bins=p.tof_parameters.num_tofbins if p.tof else None,
                )
            )
        return parallelproj.operators.CompositeLinearOperator(
            (*ops, p, self._res_model)
        )

    def system_resolution(self, r_mm):
        """approximate FWHM (mm) of the system at the distance ``r_mm``
        from the axis: radial, tangential (transaxial) and axial.

        From the variances of the image Gaussian and of the radial sinogram
        kernel at :math:`s = r` (radial) and :math:`s = 0` (tangential; the
        tangential direction is measured by the LORs through the axis
        direction of the point, i.e. at small :math:`|s|`)."""
        var_img = [(f / FWHM_TO_SIGMA) ** 2 for f in self.res_fwhm_mm]
        r_mm = np.atleast_1d(np.asarray(r_mm, dtype=np.float64))
        if self.sino_kernel is None:
            var_r = var_t = np.zeros_like(r_mm)
        else:
            k, s = self.sino_kernel, self.s_rad
            w = k.sum(axis=0)
            mean = k.T @ s / w
            var = k.T @ s**2 / w - mean**2
            order = np.argsort(s)
            var_r = np.interp(r_mm, s[order], var[order])
            var_t = np.full_like(r_mm, np.interp(0.0, s[order], var[order]))
        return (
            FWHM_TO_SIGMA * np.sqrt(var_img[0] + var_r),
            FWHM_TO_SIGMA * np.sqrt(var_img[1] + var_t),
            np.full_like(r_mm, FWHM_TO_SIGMA * math.sqrt(var_img[2])),
        )

    def gaussian_filter(self, fwhm_mm):
        """Gaussian filter (FWHM in mm, scalar or per axis); its transfer function
        is :func:`map_resolution.gaussian_filter_transfer`"""
        fwhm = [fwhm_mm] * 3 if np.isscalar(fwhm_mm) else fwhm_mm
        return parallelproj.operators.GaussianFilterOperator(
            self.img_shape,
            sigma=[f / (FWHM_TO_SIGMA * vs) for f, vs in zip(fwhm, self.voxel_size)],
        )

    def smooth(self, x, fwhm_mm):
        """Gaussian post-filter (FWHM in mm)"""
        return self.gaussian_filter(fwhm_mm)(x)

    def subset_models(self, num_subsets):
        """forward models of ``num_subsets`` ordered subsets of views and the
        slices of the data that belong to them (for OSEM)"""
        proj = self.proj
        views, slices = proj.lor_descriptor.get_distributed_views_and_slices(
            num_subsets, len(proj.out_shape)
        )
        _, slices3 = proj.lor_descriptor.get_distributed_views_and_slices(
            num_subsets, 3
        )
        proj.clear_cached_lor_endpoints()
        A_sub = []
        for k in range(num_subsets):
            p = copy(proj)
            p.views = views[k]
            A_sub.append(self._system_model(p, self._att[slices3[k]]))
        return A_sub, slices

    def angular_fisher_diagonals(self, x, s, num_groups=12):
        """Fisher diagonals of groups of contiguous views.

        Splits the views into ``num_groups`` groups of contiguous transaxial
        LOR directions and returns, per group g, the approximate Fisher
        diagonal ``A_g^T (A_g 1 / (A_g x + s_g))`` (they sum to the Fisher
        diagonal of all data: one forward and one back projection in total)
        and the mean transaxial LOR direction ``theta_g`` (rad, in [0, pi)).
        """
        xp, proj = self.xp, self.proj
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

    # --- figures -----------------------------------------------------------


# --- figures -------------------------------------------------------------


def show_resolution_per_axis(measured, pred, target_fwhm_mm):
    """measured (filled) and predicted (open) resolution per axis at the
    probes; ``measured``: dict label -> {probe: resolution in x, y, z} (one or
    more sets of measurements), ``pred``: {probe: resolution in x, y, z}"""
    names = list(pred)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained", sharey=True)
    pos = np.arange(len(names))
    markers = "osD^v"
    for a, (ax, lab) in enumerate(zip(axs, "xyz")):
        ax.plot(
            pos,
            [pred[k][a] for k in names],
            "o",
            ms=12,
            mfc="none",
            mec=EXAMPLE_COLORS[1],
            mew=1.5,
            label="predicted",
        )
        for i, (label, meas) in enumerate(measured.items()):
            ax.plot(
                pos,
                [meas[k][a] for k in names],
                markers[i],
                ms=6,
                color=EXAMPLE_COLORS[0 if i == 0 else i + 1],
                label=label,
            )
        ax.axhline(target_fwhm_mm, color="0.5", lw=1, ls="--")
        ax.set_xticks(pos, names, rotation=45, ha="right")
        ax.set_title(f"resolution along {lab}")
    vals = [v for m in (pred, *measured.values()) for r in m.values() for v in r]
    axs[0].set_ylim(
        min(target_fwhm_mm - 1.5, min(vals) - 0.3),
        max(target_fwhm_mm + 1.5, max(vals) + 0.3),
    )
    axs[0].set_ylabel("resolution (mm)")
    axs[0].legend(fontsize="small")
    return fig


def show_profiles(response, probe_vox, names, voxel_size, target_fwhm_mm, half_width=8):
    """profiles of the response through the probes ``names`` along x, y
    and z (normalised to the value at the probe), and the Gaussian of the
    target FWHM"""
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4), layout="constrained", sharey=True)
    for a, (ax, lab) in enumerate(zip(axs, "xyz")):
        r_fine = np.linspace(-half_width, half_width, 201) * voxel_size[a]
        for i, k in enumerate(names):
            v = probe_vox[k]
            lo = max(v[a] - half_width, 0)
            hi = min(v[a] + half_width + 1, response.shape[a])
            sl = list(v)
            sl[a] = slice(lo, hi)
            r = (np.arange(lo, hi) - v[a]) * voxel_size[a]
            ax.plot(
                r,
                response[tuple(sl)] / response[v],
                ".-",
                color=EXAMPLE_COLORS[i],
                label=k,
            )
        ax.plot(
            r_fine,
            np.exp(-4 * math.log(2) * (r_fine / target_fwhm_mm) ** 2),
            "k:",
            label="Gaussian, target FWHM",
        )
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlabel(f"{lab} (mm)")
        ax.set_title(f"profile along {lab}")
    axs[0].legend(fontsize="small")
    return fig


def show_images(
    images,
    coords,
    *,
    vmin=0.0,
    vmax=None,
    cmap="Greys",
    probes=None,
    y_mm=20.0,
    z_mm=0.0,
):
    """transaxial (z = ``z_mm``) and coronal (y = ``y_mm``) slice of every
    image (dict title -> NumPy image), with the same grey scale; ``vmax`` None: the maximum of each image; ``probes``:
    a dict name -> position (mm) of probes to mark (projected onto the
    slices); ``coords``: the voxel centres (mm) along x, y and z"""
    c = coords
    ext = [c[0][0], c[0][-1], c[1][0], c[1][-1]]
    ext_xz = [c[0][0], c[0][-1], c[2][0], c[2][-1]]
    n = len(images)
    lx, ly, lz = (ci[-1] - ci[0] for ci in c)
    w = min(5.5, 9.0 * lx / (ly + lz))  # width (inch) of a column
    fig, axs = plt.subplots(
        2,
        n,
        figsize=(w * n + 1.0, w * (ly + lz) / lx + 1.0),
        layout="constrained",
        squeeze=False,
        height_ratios=[ly, lz],
    )
    iz = int(np.argmin(np.abs(c[2] - z_mm)))
    iy = int(np.argmin(np.abs(c[1] - y_mm)))
    for j, (title, x) in enumerate(images.items()):
        vm = float(np.max(x)) if vmax is None else vmax
        kw = {"origin": "lower", "cmap": cmap, "vmin": vmin, "vmax": vm}
        im = axs[0, j].imshow(x[:, :, iz].T, extent=ext, **kw)
        axs[1, j].imshow(x[:, iy, :].T, extent=ext_xz, **kw)
        axs[0, j].set_title(title, fontsize="small")
        axs[0, j].set_xlabel("x (mm)")
        axs[0, j].set_ylabel("y (mm)")
        axs[1, j].set_xlabel("x (mm)")
        axs[1, j].set_ylabel("z (mm)")
        fig.colorbar(im, ax=axs[:, j], shrink=0.6)
        if probes:
            for name, (px, py, pz) in probes.items():
                mk = {"mfc": "none", "mec": EXAMPLE_COLORS[0], "ms": 8, "mew": 1.5}
                axs[0, j].plot(px, py, "o", **mk)
                axs[1, j].plot(px, pz, "o", **mk)
                axs[0, j].annotate(
                    name,
                    (px, py),
                    xytext=(4, 4),
                    textcoords="offset points",
                    color=EXAMPLE_COLORS[0],
                    fontsize="x-small",
                )
    axs[0, 0].annotate(
        f"transaxial (z = {c[2][iz]:g} mm)",
        (0.01, 1.08),
        xycoords="axes fraction",
        fontsize="small",
    )
    axs[1, 0].annotate(
        f"coronal (y = {c[1][iy]:g} mm)",
        (0.01, 1.04),
        xycoords="axes fraction",
        fontsize="small",
    )
    return fig


def show_responses(response, probe_vox, voxel_size, half_width=10):
    """the response around every probe (columns), transaxial (x-y) and
    coronal (x-z) slice through the probe, normalised to its value there"""
    names = list(probe_vox)
    fig, axs = plt.subplots(
        2, len(names), figsize=(1.4 * len(names), 3.2), layout="constrained"
    )
    h = half_width
    # zero padding: probes near the edge of the image (or the FOV) are shown
    # in full-size crops, outside the image in white
    padded = np.pad(response, h)
    e = [-(h + 0.5) * voxel_size[0], (h + 0.5) * voxel_size[0]]
    for j, k in enumerate(names):
        vx, vy, vz = (c + h for c in probe_vox[k])
        crops = (
            (padded[vx - h : vx + h + 1, vy - h : vy + h + 1, vz], voxel_size[1]),
            (padded[vx - h : vx + h + 1, vy, vz - h : vz + h + 1], voxel_size[2]),
        )
        for row, (crop, vs) in enumerate(crops):
            axs[row, j].imshow(
                crop.T / response[probe_vox[k]],
                origin="lower",
                cmap="Greys",
                vmin=-0.1,
                vmax=1,
                extent=e + [-(h + 0.5) * vs, (h + 0.5) * vs],
            )
            axs[row, j].set_xticks([])
            axs[row, j].set_yticks([])
        axs[0, j].set_title(k, fontsize="x-small")
    axs[0, 0].set_ylabel("x-y", fontsize="small")
    axs[1, 0].set_ylabel("x-z", fontsize="small")
    return fig
