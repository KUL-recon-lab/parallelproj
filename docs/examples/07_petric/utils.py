"""Helpers shared by the PETRIC examples (not an example itself).

The `PETRIC <https://github.com/SyneRBI/PETRIC>`_ challenges (2024 and 2025)
provide real PET data of several scanners, preprocessed with STIR: for every
data set a directory with

- ``prompts.hs``: the measured prompts (STIR projection data),
- ``mult_factors.hs``: the multiplicative factors (normalisation and
  attenuation),
- ``additive_term.hs``: the additive term (randoms and scatter, already
  divided by the multiplicative factors),
- ``OSEM_image.hv``: an OSEM reconstruction (initial image),
- ``kappa.hv``: the :math:`\\kappa` map of the relative difference prior,
- ``penalisation_factor.txt``: the weight of the prior (optional, default
  1/700),
- ``PETRIC/reference_image.hv`` (and ``PETRIC/VOI_*.hv``): the reference
  solution of the challenge's MAP problem (and volumes of interest).

The expected data of the model is

.. math::

    \\bar y = m \\odot (A x + a),

with the multiplicative factors :math:`m` and the additive term :math:`a`.

**Units.**  The STIR projector used to create the data and the reference
images is the parallelproj projector divided by the x voxel size
:math:`\\Delta x` (STIR passes coordinates in units of the voxel size).  A
STIR image :math:`x_\\text{STIR}` therefore corresponds to the parallelproj
image :math:`x = x_\\text{STIR} / \\Delta x`; the helpers below convert all
STIR images to parallelproj units, so that the parallelproj model
reproduces the data.  Multiply a
parallelproj reconstruction by :math:`\\Delta x` to compare it with a STIR
(PETRIC) image -- :meth:`PETRICData.to_stir_units`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import array_api_compat
import numpy as np
import parallelproj.operators
import parallelproj.projectors
from parallelproj import Array, to_numpy_array
from parallelproj.io import interfile


@dataclass
class PETRICData:
    """A PETRIC data set in parallelproj units (see the module docstring).

    The sinograms have the shape ``projector.out_shape``: (views, radial
    bins, planes) plus a last TOF axis for TOF data.
    """

    path: Path
    projector: parallelproj.projectors.RegularPolygonPETProjector
    prompts: Array
    mult: Array  #: multiplicative factors, TOF axis of length 1 if TOF-independent
    contamination: Array  #: m * a, the expected randoms + scatter
    projdata: interfile.ProjData  #: header, segments (``data`` dropped)
    image_geometry: interfile.ImageGeometry
    osem: Array  #: OSEM image (parallelproj units)
    kappa: Array | None
    reference: Array | None  #: reference image (parallelproj units)
    vois: dict[str, Array]  #: volumes of interest (bool), may be empty
    penalisation_factor: float

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def xp(self) -> ModuleType:
        return self.projector.xp

    @property
    def dev(self) -> Any:
        return self.projector.lor_descriptor.dev

    @property
    def voxel_size(self) -> tuple[float, float, float]:
        return self.image_geometry.voxel_size

    @property
    def stir_scale(self) -> float:
        """:math:`\\Delta x`: STIR image = parallelproj image * stir_scale"""
        return self.image_geometry.voxel_size[0]

    def to_stir_units(self, x: Array) -> np.ndarray:
        """parallelproj image -> STIR (PETRIC) units, as NumPy array"""
        return to_numpy_array(x) * self.stir_scale

    def rdp_parameters(self) -> tuple[float, float]:
        """:math:`(\\beta, \\varepsilon)` of :class:`.RelativeDifferencePrior`
        for PETRIC's objective in parallelproj units.

        PETRIC uses STIR's RDP with :math:`\\gamma = 2`, the penalisation
        factor :math:`\\beta_\\text{STIR}`, :math:`\\varepsilon = 10^{-3}
        \\max x_\\text{OSEM}` and the weights :math:`\\Delta x / d_k` of the
        neighbours at distance :math:`d_k` (parallelproj:
        :math:`d_0 / d_k`, :math:`d_0` the smallest voxel size).  With
        :math:`x = x_\\text{STIR} / \\Delta x` the same objective needs
        :math:`\\beta = \\beta_\\text{STIR} \\Delta x^2 / d_0` and
        :math:`\\varepsilon = 10^{-3} \\max x` (the RDP is homogeneous of
        degree 1).
        """
        dx = self.stir_scale
        beta = self.penalisation_factor * dx * dx / min(self.voxel_size)
        eps = 1e-3 * float(self.xp.max(self.osem))
        return beta, eps

    def fov_mask(self) -> Array:
        """cylindrical FOV of the scanner, cut to the cylinder inscribed in
        the image (as PETRIC's ``FOV_mask``)"""
        xp, dev = self.xp, self.dev
        g = self.image_geometry
        x0, y0, _ = g.gantry_origin
        x = x0 + g.voxel_size[0] * np.arange(g.shape[0])
        y = y0 + g.voxel_size[1] * np.arange(g.shape[1])
        r_img = 0.5 * min(g.shape[0] * g.voxel_size[0], g.shape[1] * g.voxel_size[1])
        inside = (x[:, None] ** 2 + y[None, :] ** 2) <= r_img**2
        inside = xp.asarray(np.broadcast_to(inside[:, :, None], g.shape).copy(), device=dev)
        return xp.logical_and(inside, self.projector.fov_mask())


def _read_stir_image(path: Path, scale: float, xp, dev) -> Array:
    img, _ = interfile.read_image(path)
    return xp.asarray(img / scale, dtype=xp.float32, device=dev)


def _tof_independent(m: np.ndarray) -> bool:
    """True if a TOF sinogram is the same in all TOF bins"""
    for v in range(0, m.shape[0], max(1, m.shape[0] // 8)):  # cheap check on a few views
        if not np.array_equal(m[v], np.broadcast_to(m[v, ..., :1], m[v].shape)):
            return False
    return bool(np.array_equal(m, np.broadcast_to(m[..., :1], m.shape)))


def load_petric_data(
    path: str | os.PathLike,
    xp: ModuleType,
    dev: Any,
    cache_dir: str | os.PathLike | None = None,
) -> PETRICData:
    """Read a PETRIC data set and set up the parallelproj projector.

    Parameters
    ----------
    path : str or os.PathLike
        directory of the data set
    xp, dev : array module and device of the returned arrays
    cache_dir : str or os.PathLike or None, optional
        cache for the reordered sinograms (memory-mapped, see
        :func:`~parallelproj.io.interfile.read_projdata`); speeds up
        repeated reads and keeps the host memory low
    """
    path = Path(path)
    if not (path / "prompts.hs").exists():
        raise FileNotFoundError(
            f"no PETRIC data set in '{path}' (prompts.hs missing). Download one, e.g. with "
            "'python scripts/download_petric_data.py Siemens_mMR_NEMA_IQ --outdir data', "
            "and set dataset_dir at the top of the example to its directory."
        )
    prompts = interfile.read_projdata(path / "prompts.hs", xp=xp, dev=dev, cache_dir=cache_dir)
    mult = interfile.read_projdata(path / "mult_factors.hs", cache_dir=cache_dir).data
    add = interfile.read_projdata(path / "additive_term.hs", cache_dir=cache_dir).data
    tof = prompts.tof_parameters

    # PETRIC stores the multiplicative factors of TOF data for every TOF bin;
    # they do not depend on the TOF bin -> keep one (memory)
    if tof is not None and mult.ndim == 4 and _tof_independent(mult):
        mult = mult[..., :1]
    if tof is not None and mult.ndim == 3:
        mult = mult[..., None]
    if tof is not None and add.ndim == 3:
        add = add[..., None]

    m = xp.asarray(np.ascontiguousarray(mult, dtype=np.float32), device=dev)
    contamination = m * xp.asarray(np.asarray(add, dtype=np.float32), device=dev)
    if contamination.shape != tuple(prompts.data.shape):
        contamination = xp.broadcast_to(contamination, prompts.data.shape) + 0.0
    y = xp.asarray(np.asarray(prompts.data, dtype=np.float32), device=dev)

    osem_np, geom = interfile.read_image(path / "OSEM_image.hv")
    dx = geom.voxel_size[0]
    proj = parallelproj.projectors.RegularPolygonPETProjector(
        prompts.lor_descriptor,
        img_shape=geom.shape,
        voxel_size=geom.voxel_size,
        img_origin=geom.gantry_origin,
        cache_lor_endpoints=False,  # memory: recompute the LOR endpoints on the fly
    )
    if tof is not None:
        proj.tof_parameters = tof

    kappa = _read_stir_image(path / "kappa.hv", 1.0, xp, dev) if (path / "kappa.hv").exists() else None
    ref_file = path / "PETRIC" / "reference_image.hv"
    reference = _read_stir_image(ref_file, dx, xp, dev) if ref_file.exists() else None
    vois = {
        f.stem[4:]: xp.asarray(interfile.read_image(f)[0] > 0, device=dev)
        for f in sorted((path / "PETRIC").glob("VOI_*.hv"))
    }
    pf_file = path / "penalisation_factor.txt"
    pf = float(pf_file.read_text().split()[0]) if pf_file.exists() else 1 / 700

    projdata = interfile.ProjData(
        prompts.lor_descriptor, tof, None, prompts.header, prompts.segment_ring_differences, prompts.segment_planes
    )
    return PETRICData(
        path=path,
        projector=proj,
        prompts=y,
        mult=m,
        contamination=contamination,
        projdata=projdata,
        image_geometry=geom,
        osem=xp.asarray(osem_np / dx, dtype=xp.float32, device=dev),
        kappa=kappa,
        reference=reference,
        vois=vois,
        penalisation_factor=pf,
    )


def petric_num_subsets(data: PETRICData) -> int:
    """Number of view subsets: a divisor of the number of views, with about
    16 unmashed views per subset (40 for strongly mashed data, view mashing
    > 3) -- the rule of the winning PETRIC2 submission."""
    num_views = data.projector.lor_descriptor.num_views
    native_views = int(data.projdata.header["number of detectors per ring"]) / 2
    target = native_views / (40.0 if native_views / num_views > 3 else 16.0)
    divisors = np.array([d for d in range(1, num_views + 1) if num_views % d == 0])
    return int(divisors[np.argmin(np.abs(divisors - target))])


def subset_models(data: PETRICData, num_subsets: int):
    """Subset forward models :math:`A_k x = m_k \\odot (P_k x)` (views
    ``k, k + num_subsets, ...``), prompts :math:`y_k` and contamination
    :math:`s_k`.  ``A x + s`` is the expected data of the subset."""
    from copy import copy

    lor_desc = data.projector.lor_descriptor
    ndim = len(data.projector.out_shape)
    views, slices = lor_desc.get_distributed_views_and_slices(num_subsets, ndim)
    A_k, y_k, s_k = [], [], []
    for v, sl in zip(views, slices):
        p = copy(data.projector)
        p.views = v
        A_k.append(
            parallelproj.operators.CompositeLinearOperator(
                (
                    # broadcast: the factors of TOF data are stored for one TOF bin only
                    parallelproj.operators.ElementwiseMultiplicationOperator(
                        data.xp.broadcast_to(data.mult[sl], p.out_shape)
                    ),
                    p,
                )
            )
        )
        y_k.append(data.prompts[sl])
        s_k.append(data.contamination[sl])
    return A_k, y_k, s_k


def gaussian_smooth(x: Array, fwhm_mm: float, voxel_size) -> Array:
    """isotropic Gaussian post-filter of FWHM ``fwhm_mm``"""
    op = parallelproj.operators.GaussianFilterOperator(
        x.shape, sigma=[fwhm_mm / (2.3548 * vs) for vs in voxel_size]
    )
    return op(x)


def petric_metrics(data: PETRICData, x: Array) -> dict[str, float]:
    """PETRIC's metrics of an image (parallelproj units) w.r.t. the reference.

    With the VOIs of the data set (``PETRIC/VOI_*.hv``): RMSE in the whole
    object and in the background and the largest absolute error of the
    mean of the other VOIs (AEM), all relative to the mean of the reference
    in the background (targets of the challenge: 0.01, 0.01, 0.005).
    Without VOIs: the RMSE in the object (reference > 5% of its maximum)
    relative to the mean of the reference there.
    """
    xp = data.xp
    ref = data.reference
    if ref is None:
        return {}
    d2 = (x - ref) ** 2
    if "whole_object" in data.vois and "background" in data.vois:
        obj, bg = data.vois["whole_object"], data.vois["background"]
        norm = float(xp.mean(ref[bg]))
        out = {
            "RMSE_whole_object": float(xp.sqrt(xp.mean(d2[obj]))) / norm,
            "RMSE_background": float(xp.sqrt(xp.mean(d2[bg]))) / norm,
        }
        aem = [
            abs(float(xp.mean(x[v])) - float(xp.mean(ref[v]))) / norm
            for k, v in data.vois.items()
            if k not in ("whole_object", "background")
        ]
        if aem:
            out["AEM_VOI"] = max(aem)
        return out
    obj = ref > 0.05 * float(xp.max(ref))
    return {"RMSE_object": float(xp.sqrt(xp.mean(d2[obj]))) / float(xp.mean(ref[obj]))}


def show_images(
    images: dict[str, np.ndarray],
    geometry: interfile.ImageGeometry,
    center: tuple[int, int, int] | None = None,
    vmax: float | None = None,
    title: str | None = None,
):
    """Transaxial and coronal slices of images (columns), linear (top rows)
    and square-root (bottom rows) colour scale.

    The images (NumPy, same units) share one colour scale from 0 to
    ``vmax`` (default: 1.1 times the maximum of the last image, e.g. the
    reference, smoothed with a Gaussian of 1 voxel to ignore single hot
    voxels; the outer 10 % of the axial planes are ignored).  The square root compresses the dynamic range: hot
    lesions and the background are both visible.  ``center``: the voxel
    the slices go through (default: the maximum of the smoothed last image).
    """
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter

    # robust maximum: of the slightly smoothed image (ignores single hot voxels)
    last = gaussian_filter(np.asarray(list(images.values())[-1], dtype=np.float32), 1.0)
    # ignore the outer axial planes (low sensitivity, highest noise)
    nz = last.shape[2]
    z0 = max(1, nz // 10)
    inner = last[:, :, z0 : nz - z0] if nz > 2 * z0 else last
    z0 = z0 if nz > 2 * z0 else 0
    if center is None:
        ix, iy, iz = np.unravel_index(np.argmax(inner), inner.shape)
        center = (ix, iy, iz + z0)
    ix, iy, iz = center
    vmax = 1.1 * float(inner.max()) if vmax is None else vmax
    ext = [n * v for n, v in zip(geometry.shape, geometry.voxel_size)]
    h_t, h_c = ext[1], ext[2]  # heights of the transaxial and coronal panels
    n = len(images)
    fig, ax = plt.subplots(
        4, n, figsize=(3.2 * n, 3.2 * (2 * h_t + 2 * h_c) / ext[0] + 0.6), layout="constrained",
        squeeze=False, gridspec_kw={"height_ratios": [h_t, h_c, h_t, h_c]},
    )
    for j, (name, im) in enumerate(images.items()):
        for row, (f, vm) in enumerate([(lambda a: a, vmax), (np.sqrt, np.sqrt(vmax))]):
            kw = {"cmap": "Greys", "vmin": 0, "vmax": vm, "origin": "lower", "interpolation": "none"}
            ax[2 * row, j].imshow(f(np.clip(im[:, ::-1, iz], 0, None)).T, extent=(0, ext[0], 0, ext[1]), **kw)
            ax[2 * row + 1, j].imshow(f(np.clip(im[:, iy, :], 0, None)).T, extent=(0, ext[0], 0, ext[2]), **kw)
        ax[0, j].set_title(name, fontsize="medium")
    ax[0, 0].set_ylabel(f"transaxial {iz}")
    ax[1, 0].set_ylabel(f"coronal {iy}")
    ax[2, 0].set_ylabel("transaxial, sqrt")
    ax[3, 0].set_ylabel("coronal, sqrt")
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    if title:
        fig.suptitle(title)
    return fig, (ix, iy, iz)


# ---------------------------------------------------------------------------
# local impulse response (LIR) of the MAP solution: choice of beta
# ---------------------------------------------------------------------------


def representative_voxel(x_s: Array) -> tuple[int, int, int]:
    """a voxel of 'typical' activity in the object: of the voxels within
    +-20 % of the median of the object (``x_s`` > 10 % of its maximum), the
    one closest to the centre of mass of the object"""
    x = np.asarray(to_numpy_array(x_s), dtype=np.float64)
    obj = x > 0.1 * x.max()
    med = np.median(x[obj])
    cand = np.argwhere(obj & (np.abs(x - med) < 0.2 * med))
    com = np.argwhere(obj).mean(axis=0)
    return tuple(int(i) for i in cand[np.argmin(((cand - com) ** 2).sum(axis=1))])


def lir_spectra(A_k, s_k, x_s: Array, prior, voxel: tuple[int, int, int]):
    """Hessians of the data term and of the prior applied to an impulse at
    ``voxel``: the Fisher information :math:`A^T \\mathrm{diag}(1/\\bar y)
    A e_j` (expected Hessian of the Poisson log-likelihood at
    :math:`\\bar y = A x_s + s`), and the Hessian of ``prior`` (with its
    :math:`\\beta`) at the uniform image of value :math:`x_{s,j}` (the
    curvature of the RDP in a locally flat region), from a gradient
    difference.  Returns their Fourier transforms (real, NumPy float64),
    with the impulse moved to the origin: the kernels are assumed locally
    shift-invariant."""
    xp = array_api_compat.array_namespace(x_s)
    dev = array_api_compat.device(x_s)
    e = np.zeros(x_s.shape, dtype=np.float32)
    e[voxel] = 1.0
    e = xp.asarray(e, device=dev)
    fisher = sum(
        Ak.adjoint(Ak(e) / xp.where((yb := Ak(x_s) + sk) > 0, yb, 1.0))
        for Ak, sk in zip(A_k, s_k)
    )
    u = float(x_s[voxel])
    h = 1e-3 * u
    flat = xp.full(x_s.shape, u, dtype=xp.float32, device=dev)
    hess = (prior.gradient(flat + h * e) - prior.gradient(flat)) / h
    shift = [-v for v in voxel]
    return tuple(
        np.clip(np.fft.fftn(np.roll(np.asarray(to_numpy_array(k), dtype=np.float64), shift, (0, 1, 2))).real, 0, None)
        for k in (fisher, hess)
    )


def lir_fwhm(F, R, beta: float, voxel_size) -> np.ndarray:
    """Resolution (mm, along x, y, z) of the local impulse response
    :math:`(F + \\beta R)^{-1} F e_j` of the (quadratic approximation of
    the) MAP problem, with the spectra ``F``, ``R`` of :func:`lir_spectra`
    (prior with :math:`\\beta = 1`): the FWHM of the Gaussian with the same
    MTF50, i.e. the same frequency :math:`k_{50}` at which the transfer
    function :math:`\\hat F / (\\hat F + \\beta \\hat R)` drops to 1/2
    (where data and prior have the same curvature):
    :math:`\\mathrm{FWHM} = 2 \\ln 2 / (\\pi k_{50})`.  It is the blur that the
    prior adds to the resolution of the model.

    The FWHM of the LIR itself is not used: the LIR has a sharp peak (the
    :math:`1/r` singularity of the Fisher kernel) on top of wide tails, so its
    FWHM grows only slowly with :math:`\\beta` and underestimates the blur of
    structures by a factor of 2 to 3.  Where the transfer function stays
    above 1/2 up to the Nyquist frequency, the value for :math:`k_{50}` at
    the Nyquist frequency is returned (a bound)."""
    T = F / np.maximum(F + beta * R, 1e-30 * F.max())
    fwhm = []
    for ax, vs in enumerate(voxel_size):
        line = T[tuple(slice(None) if a == ax else 0 for a in range(3))]
        n = line.size
        line = line[: n // 2 + 1]
        k = np.arange(line.size) / (n * vs)  # cycles / mm
        below = np.nonzero(line < 0.5)[0]
        if below.size == 0:
            k50 = k[-1]
        else:
            i = max(int(below[0]), 1)
            k50 = k[i - 1] + (line[i - 1] - 0.5) / max(line[i - 1] - line[i], 1e-30) * (k[i] - k[i - 1])
        fwhm.append(2 * np.log(2) / (np.pi * k50))
    return np.array(fwhm)


def beta_for_lir_fwhm(F, R, voxel_size, target_fwhm_mm: float) -> float:
    """the :math:`\\beta` whose LIR has the transaxial resolution
    ``target_fwhm_mm`` (:func:`lir_fwhm`, mean over x and y; the axial
    resolution is usually much finer): bisection in :math:`\\log \\beta`
    (the FWHM increases with :math:`\\beta`)"""
    lo, hi = -8.0, 4.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        f = lir_fwhm(F, R, 10**mid, voxel_size)[:2].mean()
        lo, hi = (mid, hi) if f < target_fwhm_mm else (lo, mid)
    return 10 ** (0.5 * (lo + hi))
