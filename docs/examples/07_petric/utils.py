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

import numpy as np

import parallelproj.operators
import parallelproj.projectors
from parallelproj import Array, to_numpy_array
from parallelproj.io import interfile

#: data set used if the environment variable ``PETRIC_DATASET`` is not set
DEFAULT_DATASET = "Siemens_mMR_NEMA_IQ"


def petric_dataset_dir(default: str = DEFAULT_DATASET) -> Path:
    """Directory of the PETRIC data set to use.

    ``$PETRIC_DATA/$PETRIC_DATASET`` with the defaults ``PETRIC_DATA=data``
    and ``PETRIC_DATASET=Siemens_mMR_NEMA_IQ``; ``PETRIC_DATASET`` may also
    be a full path.
    """
    name = os.environ.get("PETRIC_DATASET", default)
    path = Path(name)
    if not path.is_dir():
        path = Path(os.environ.get("PETRIC_DATA", "data")) / name
    if not (path / "prompts.hs").exists():
        raise FileNotFoundError(
            f"no PETRIC data set in '{path}' (prompts.hs missing). Download it, e.g. with "
            "'python scripts/download_petric_data.py Siemens_mMR_NEMA_IQ --outdir data', and set "
            "the environment variables PETRIC_DATA (directory of the data sets) and "
            "PETRIC_DATASET (name of the data set)."
        )
    return path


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
