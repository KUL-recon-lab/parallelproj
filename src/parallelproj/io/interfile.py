"""STIR Interfile files.

Interfile is a text header (``.hv`` for images, ``.hs`` for projection data)
of ``key := value`` lines, plus a raw binary data file.  This module reads the
headers, images and projection data written by STIR
(``!version of keys := STIR6.0``), e.g. the PETRIC challenge data sets:
:func:`read_image` / :func:`write_image` for images, :func:`read_projdata`
for the projection data of cylindrical and block-cylindrical scanners (LORs as a
:class:`.TabulatedSinogramLORDescriptor`, TOF parameters, data in the fast
``VRP`` layout).

**Image axis order.** STIR stores images as ``[z][y][x]`` (x fastest in the
file).  :func:`read_image` returns them in parallelproj's order
``(x, y, z)`` -- the scanner axis last, which is also the fastest layout for
projections -- i.e. ``ours[i, j, k] = stir[k, j, i]``.  No axis is flipped, so
handedness and patient orientation are those of STIR.  :func:`write_image`
writes images back in STIR's order.

**Coordinates.** :class:`ImageGeometry` holds the shape, the voxel size and
the ``first pixel offset`` of the header (the coordinates of voxel
``[0, 0, 0]`` in mm), all in ``(x, y, z)`` order.  These are STIR's
coordinates: x and y relative to the scanner axis, z relative to the first
image plane.  To project with LORs read from STIR projection data, the image
origin has to be expressed in the same frame as the LORs (STIR's projectors
shift z to the gantry centre); the projection-data reader provides that.

Only single-frame 3D images are supported.  The keys parallelproj needs are
checked, and unsupported values (e.g. a number format, byte order or number of
dimensions it cannot read) raise a ``ValueError`` instead of being guessed;
other keys are ignored.
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
from pathlib import Path
from collections.abc import Sequence
from types import ModuleType

import numpy as np

from .._backend import Array, to_numpy_array

__all__ = ["ImageGeometry", "ProjData", "read_header", "read_image", "read_projdata", "write_image"]

#: speed of light / 2 in mm per ps (STIR's ``speed_of_light_in_mm_per_ps_div2``)
_C_MM_PER_PS_DIV2 = 0.299792458 / 2

_NUMBER_FORMATS = {
    ("float", 4): "f4",
    ("float", 8): "f8",
    ("short float", 4): "f4",
    ("long float", 8): "f8",
    ("signed integer", 1): "i1",
    ("signed integer", 2): "i2",
    ("signed integer", 4): "i4",
    ("unsigned integer", 1): "u1",
    ("unsigned integer", 2): "u2",
    ("unsigned integer", 4): "u4",
}


def _normalise_key(key: str) -> str:
    """lower case, no leading '!', single spaces, no space before '['"""
    key = key.strip().lstrip("!").strip().lower()
    key = re.sub(r"\s+", " ", key)
    return re.sub(r"\s*\[\s*", "[", re.sub(r"\s*\]", "]", key))


def read_header(path: str | os.PathLike) -> dict[str, str]:
    """Read an Interfile header into a dictionary.

    Keys are normalised: lower case, without the leading ``!``, with single
    spaces and without spaces around ``[...]`` (e.g. ``"matrix size[1]"``).
    Values are the stripped strings after ``:=`` (empty for section keys).
    Comment lines (starting with ``;``) are ignored.

    Parameters
    ----------
    path : str or os.PathLike
        the header file (``.hv``, ``.hs``)

    Returns
    -------
    dict[str, str]
        the header keys and values
    """
    header: dict[str, str] = {}
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()
    if not lines or _normalise_key(lines[0].split(":=")[0]) != "interfile":
        raise ValueError(f"{path} is not an Interfile header (first line must be '!INTERFILE :=')")
    for line in lines:
        if line.lstrip().startswith(";") or ":=" not in line:
            continue
        key, value = line.split(":=", 1)
        header[_normalise_key(key)] = value.strip()
    return header


def _get(header: dict[str, str], key: str, default: str | None = None) -> str:
    if key in header:
        return header[key]
    if default is not None:
        return default
    raise ValueError(f"required Interfile key '{key}' is missing")


def _dtype(header: dict[str, str]) -> np.dtype:
    fmt = _get(header, "number format", "float").lower()
    nbytes = int(_get(header, "number of bytes per pixel", "4"))
    if (fmt, nbytes) not in _NUMBER_FORMATS:
        raise ValueError(f"unsupported number format '{fmt}' with {nbytes} bytes per pixel")
    order = _get(header, "imagedata byte order", "littleendian").lower().replace(" ", "")
    if order not in ("littleendian", "bigendian"):
        raise ValueError(f"unsupported byte order '{order}'")
    return np.dtype(("<" if order == "littleendian" else ">") + _NUMBER_FORMATS[(fmt, nbytes)])


@dataclasses.dataclass(frozen=True)
class ImageGeometry:
    """Geometry of an Interfile image, in parallelproj's axis order ``(x, y, z)``.

    Parameters
    ----------
    shape : tuple[int, int, int]
        number of voxels along x, y, z
    voxel_size : tuple[float, float, float]
        voxel size in mm along x, y, z
    first_pixel_offset : tuple[float, float, float]
        coordinates in mm of the centre of voxel ``[0, 0, 0]`` (STIR's
        ``first pixel offset``; z relative to the first image plane)
    """

    shape: tuple[int, int, int]
    voxel_size: tuple[float, float, float]
    first_pixel_offset: tuple[float, float, float]

    def __post_init__(self) -> None:
        # store Python numbers (numpy / torch / cupy scalars would end up as
        # e.g. "np.float64(2.0)" in written headers)
        def _three(name, values, conv):
            values = tuple(values)
            if len(values) != 3:
                raise ValueError(f"{name} must have 3 elements (x, y, z), got {values!r}")
            return tuple(conv(v) for v in values)

        shape = _three(
            "shape", self.shape, lambda v: int(float(v)) if float(v).is_integer() else None
        )
        if not all(isinstance(n, int) and n >= 1 for n in shape):
            raise ValueError(f"shape must contain positive integers, got {self.shape!r}")
        voxel_size = _three("voxel_size", self.voxel_size, float)
        if not all(math.isfinite(v) and v > 0 for v in voxel_size):
            raise ValueError(f"voxel_size must be finite and > 0, got {self.voxel_size!r}")
        offset = _three("first_pixel_offset", self.first_pixel_offset, float)
        if not all(math.isfinite(v) for v in offset):
            raise ValueError(
                f"first_pixel_offset must be finite, got {self.first_pixel_offset!r}"
            )
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "voxel_size", voxel_size)
        object.__setattr__(self, "first_pixel_offset", offset)

    @property
    def origin(self) -> tuple[float, float, float]:
        """coordinates of voxel ``[0, 0, 0]`` -- the ``img_origin`` of the
        parallelproj projectors -- in this image's own frame (same as
        ``first_pixel_offset``)"""
        return self.first_pixel_offset

    @property
    def gantry_origin(self) -> tuple[float, float, float]:
        """coordinates of voxel ``[0, 0, 0]`` in the gantry-centred frame of
        the LORs read by :func:`read_projdata` -- the ``img_origin`` to use
        with these LORs.

        As STIR's parallelproj interface (``ParallelprojHelper``): x and y as
        ``first_pixel_offset``, z shifted by half the axial image extent,
        ``z0 - (nz - 1) / 2 * dz``, so that the image is centred axially on
        the gantry.
        """
        x0, y0, z0 = self.first_pixel_offset
        return (x0, y0, z0 - (self.shape[2] - 1) / 2 * self.voxel_size[2])


def read_image(
    path: str | os.PathLike,
    xp: ModuleType | None = None,
    dev: str | None = None,
) -> tuple[Array, ImageGeometry]:
    """Read a 3D STIR Interfile image (``.hv`` header + raw data).

    Parameters
    ----------
    path : str or os.PathLike
        the ``.hv`` header; the data file (``name of data file``) is read
        relative to the header's directory
    xp : ModuleType or None, optional
        array module of the returned image, by default (None) NumPy
    dev : str or None, optional
        device of the returned image, by default (None) the default device
        of ``xp``

    Returns
    -------
    image : Array
        float32 image of shape ``geometry.shape``, axes ``(x, y, z)``; the
        values are multiplied by ``image scaling factor[1]`` /
        ``data rescale factor`` if present
    geometry : ImageGeometry
        shape, voxel size and first pixel offset in ``(x, y, z)`` order
    """
    path = Path(path)
    h = read_header(path)
    if int(_get(h, "number of dimensions")) != 3:
        raise ValueError("only 3D images are supported ('number of dimensions := 3')")
    if int(_get(h, "number of time frames", "1")) != 1:
        raise ValueError("only single-frame images are supported ('number of time frames := 1')")

    shape = tuple(int(_get(h, f"matrix size[{i}]")) for i in (1, 2, 3))  # x, y, z
    voxel_size = tuple(float(_get(h, f"scaling factor (mm/pixel)[{i}]")) for i in (1, 2, 3))
    offset = tuple(float(_get(h, f"first pixel offset (mm)[{i}]", "0")) for i in (1, 2, 3))
    for i, label in zip((1, 2, 3), "xyz"):
        if h.get(f"matrix axis label[{i}]", label).strip().lower() != label:
            raise ValueError(f"unexpected axis label '{h[f'matrix axis label[{i}]']}' for axis {i} (expected {label})")

    dtype = _dtype(h)
    data_file = path.parent / _get(h, "name of data file")
    byte_offset = int(_get(h, "data offset in bytes[1]", h.get("data offset in bytes", "0")))
    count = shape[0] * shape[1] * shape[2]
    raw = np.fromfile(data_file, dtype=dtype, count=count, offset=byte_offset)
    if raw.size != count:
        raise ValueError(f"{data_file} contains {raw.size} values, expected {count}")

    # file order [z][y][x] -> (x, y, z), contiguous
    img = np.ascontiguousarray(np.transpose(raw.reshape(shape[::-1]), (2, 1, 0)), dtype=np.float32)
    for key in ("image scaling factor[1]", "data rescale factor"):
        if key in h and float(h[key]) != 1.0:
            img *= np.float32(float(h[key]))

    geometry = ImageGeometry(shape=shape, voxel_size=voxel_size, first_pixel_offset=offset)  # type: ignore[arg-type]
    if xp is None:
        return img, geometry
    return (xp.asarray(img) if dev is None else xp.asarray(img, device=dev)), geometry


def write_image(path: str | os.PathLike, image: Array, geometry: ImageGeometry) -> Path:
    """Write a 3D image as STIR Interfile (``.hv`` header + ``.v`` float32 data).

    Parameters
    ----------
    path : str or os.PathLike
        the header file to write (``.hv``); the data are written next to it
        with the suffix ``.v``, so ``path`` must not end in ``.v``
        (``ValueError``)
    image : Array
        image with axes ``(x, y, z)`` and shape ``geometry.shape``
    geometry : ImageGeometry
        voxel size and first pixel offset

    Returns
    -------
    Path
        the header file
    """
    path = Path(path)
    if path.suffix.lower() == ".v":
        raise ValueError(
            f"{path} would be both the header and the data file: write the "
            "header to a '.hv' file (the data go to the '.v' file next to it)"
        )
    img = np.asarray(to_numpy_array(image), dtype="<f4")
    if tuple(img.shape) != tuple(geometry.shape):
        raise ValueError(f"image shape {img.shape} does not match geometry.shape {geometry.shape}")
    data_file = path.with_suffix(".v")
    np.ascontiguousarray(np.transpose(img, (2, 1, 0))).tofile(data_file)  # (x, y, z) -> [z][y][x]

    lines = [
        "!INTERFILE  :=",
        "!imaging modality := PT",
        "!version of keys := STIR6.0",
        f"name of data file := {data_file.name}",
        "!GENERAL DATA :=",
        "!GENERAL IMAGE DATA :=",
        "!type of data := PET",
        "imagedata byte order := LITTLEENDIAN",
        "!PET STUDY (General) :=",
        "!PET data type := Image",
        "!number format := float",
        "!number of bytes per pixel := 4",
        "number of dimensions := 3",
    ]
    for i, label in enumerate("xyz"):
        lines += [
            f"matrix axis label [{i + 1}] := {label}",
            f"!matrix size [{i + 1}] := {int(geometry.shape[i])}",
            f"scaling factor (mm/pixel) [{i + 1}] := {float(geometry.voxel_size[i])!r}",
        ]
    lines += [f"first pixel offset (mm) [{i + 1}] := {float(geometry.first_pixel_offset[i])!r}" for i in range(3)]
    lines += ["number of time frames := 1", "!END OF INTERFILE :="]
    path.write_text("\n".join(lines) + "\n")
    return path


def _int_list(value: str) -> list[int]:
    return [int(v) for v in re.findall(r"-?\d+", value)]


@dataclasses.dataclass
class ProjData:
    """STIR projection data read by :func:`read_projdata`.

    Parameters
    ----------
    lor_descriptor : TabulatedSinogramLORDescriptor
        the LORs (in mm, gantry-centred frame, symmetry axis 2), sinogram
        order ``VRP``
    tof_parameters : TOFParameters or None
        the TOF parameters, None for non-TOF data
    data : numpy.ndarray or None
        the data (float32) in the order of ``lor_descriptor``: shape
        ``(num_views, num_rad, num_planes)`` plus a last TOF axis for TOF
        data; a read-only memmap if read with a ``cache_dir``; None if read
        with ``read_data=False``
    header : dict[str, str]
        the Interfile header (see :func:`read_header`)
    segment_ring_differences : list[tuple[int, int]]
        (minimum, maximum) ring difference of every segment, in plane order
    segment_planes : list[slice]
        the planes of every segment
    """

    lor_descriptor: object
    tof_parameters: object
    data: np.ndarray | None
    header: dict[str, str]
    segment_ring_differences: list[tuple[int, int]]
    segment_planes: list[slice]


def read_projdata(
    path: str | os.PathLike,
    xp: ModuleType | None = None,
    dev: str | None = None,
    read_data: bool = True,
    cache_dir: str | os.PathLike | None = None,
    views: "Sequence[int] | None" = None,
) -> ProjData:
    """Read STIR projection data (``.hs`` header + raw data) of a (block-)cylindrical scanner.

    Supported: non-arc-corrected projection data of STIR's ``Cylindrical``
    scanner geometry, non-TOF or TOF (odd number of TOF bins), any number of
    views (incl. mashed views) and tangential positions, any ring difference
    range per segment (incl. axial compression / span and GE's layout); and
    non-TOF projection data of STIR's ``BlocksOnCylindrical`` geometry
    without view mashing or axial compression (span 1), e.g. the NeuroLF.

    **LORs.**  The LOR of every bin is computed with STIR's formulas
    (``ProjDataInfoCylindricalNoArcCorr``, STIR 6.3), from the values of the
    header only (never from built-in scanner defaults): view angle
    :math:`\\phi_v = v \\pi / n_v + \\phi_0` (``View offset``), tangential
    position :math:`s_i = R \\sin(i \\pi / N)` with
    :math:`i = -\\lfloor n_r / 2 \\rfloor, \\dots` (:math:`R` = inner ring
    radius + average depth of interaction, :math:`N` detectors per ring),
    axial position :math:`m = a \\Delta_a - m_0` (:math:`\\Delta_a` = ring
    spacing, halved for segments with more than one ring difference;
    :math:`m_0` centres the segment on the gantry) and average ring
    difference :math:`\\delta` of the segment.  The endpoints are placed on
    the detector cylinder (radius :math:`R`), where the axial coordinates
    are :math:`m \\pm \\delta \\Delta_r / 2` -- the same lines as STIR's (which
    clips them to the FOV cylinder), and the same LOR midpoints for TOF.
    Coordinates are in mm in STIR's ``(x, y, z)`` frame, centred on the
    gantry; use :attr:`ImageGeometry.gantry_origin` as image origin.

    **BlocksOnCylindrical.**  The crystals sit on flat blocks
    (``GeometryBlocksOnCylindrical``, STIR 6.3): buckets of blocks of crystals
    with the crystal and block spacings of the header, each bucket a flat
    face at distance :math:`R` from the axis, the buckets rotated by
    :math:`2\\pi / n_\\mathrm{buckets}` starting at the ``View offset``
    (STIR's intrinsic tilt); rings in axial blocks, centred on the gantry.
    The LOR of a bin connects the centres of its two crystals: the detector
    pair of (view, tangential position) as for cylindrical scanners, the
    ring pair of (segment, axial position) with the segment's ring
    difference.  The axial block gaps make the ring positions non-uniform,
    which the plane tables of the descriptor represent exactly.

    **TOF.**  ``tofbin_width`` = TOF mashing factor :math:`\\times` unmashed bin
    size, :math:`\\sigma` = timing resolution (FWHM) / 2.355, both converted
    with :math:`c/2`; Gaussian kernel truncated at :math:`4 \\sigma` (as
    STIR).  The LOR start / end points are STIR's ``p2`` / ``p1``: STIR
    calls parallelproj's TOF projectors with ``(p2, p1)``, so the TOF bins
    keep STIR's order.

    **Data layout.**  The data are reordered from STIR's
    ``[TOF][segment][view][axial][tangential]`` (with a different number of
    axial positions per segment) to ``(view, radial, plane[, TOF])`` -- the
    sinogram order ``VRP`` (planes innermost) with the TOF axis last, the
    fastest layout for projections, with every view contiguous for view
    subsets.  The planes
    are the axial positions of all segments, in the order of the file
    (segments with increasing ring difference).

    Parameters
    ----------
    path : str or os.PathLike
        the ``.hs`` header; the data file (``name of data file``) is read
        relative to the header's directory
    xp : ModuleType or None, optional
        array module of the LOR descriptor (tables), by default NumPy
    dev : str or None, optional
        device of the LOR descriptor, by default the default device of ``xp``
    read_data : bool, optional
        read the data, by default True; False only reads the geometry
    cache_dir : str or os.PathLike or None, optional
        if given, the reordered data are written once to a ``.npy`` file in
        this directory (reused on later reads of the same, unchanged file)
        and returned as a read-only memmap -- for data sets larger than the
        memory; by default (None) the reordered data are kept in memory
    views : sequence of int or None, optional
        read only the data of these views (in this order), e.g. a view
        subset of a large data set; the LOR descriptor still describes all
        views -- project with ``proj.views = views``.  By default (None) all
        views.

    Returns
    -------
    ProjData
        the LOR descriptor, TOF parameters, data and header
    """
    from ..pet_lors import SinogramSpatialAxisOrder, TabulatedSinogramLORDescriptor
    from ..tof import TOFParameters

    path = Path(path)
    h = read_header(path)
    xp_ = np if xp is None else xp

    geometry = h.get("scanner geometry (blocksoncylindrical/cylindrical/generic)", "Cylindrical").strip().lower()
    if geometry not in ("cylindrical", "blocksoncylindrical"):
        raise NotImplementedError(f"scanner geometry '{geometry}' is not supported (only 'Cylindrical' and 'BlocksOnCylindrical')")
    if "arc" in h.get("applied corrections", "").lower():
        raise NotImplementedError("arc-corrected projection data are not supported")
    if int(_get(h, "number of time frames", "1")) != 1:
        raise ValueError("only single-frame projection data are supported")

    ndim = int(_get(h, "number of dimensions"))
    labels = {i: h.get(f"matrix axis label[{i}]", "").strip().lower() for i in range(1, ndim + 1)}
    expected = {1: "tangential coordinate", 2: "axial coordinate", 3: "view", 4: "segment", 5: "timing positions"}
    if ndim not in (4, 5) or any(labels[i] != expected[i] for i in labels):
        raise ValueError(f"unsupported projection data layout: {ndim} dimensions with axis labels {labels}")

    num_rad = int(_get(h, "matrix size[1]"))
    num_axial = _int_list(_get(h, "matrix size[2]"))
    num_views = int(_get(h, "matrix size[3]"))
    num_segments = int(_get(h, "matrix size[4]"))
    rd_min = _int_list(_get(h, "minimum ring difference per segment"))
    rd_max = _int_list(_get(h, "maximum ring difference per segment"))
    if not (len(num_axial) == len(rd_min) == len(rd_max) == num_segments):
        raise ValueError("inconsistent number of segments in the header")
    num_tof = int(_get(h, "matrix size[5]")) if ndim == 5 else 1

    for dmin, dmax in zip(rd_min, rd_max):
        if dmin > dmax:
            raise ValueError(f"minimum ring difference {dmin} > maximum ring difference {dmax}")
    segment_planes = []
    for n_ax in num_axial:
        start = sum(sl.stop - sl.start for sl in segment_planes)
        segment_planes.append(slice(start, start + n_ax))

    if geometry == "cylindrical":
        t_start, t_end, z_start, z_end = _cylindrical_lor_tables(h, num_views, num_rad, num_axial, rd_min, rd_max)
    else:
        if ndim == 5:
            raise NotImplementedError("TOF projection data of BlocksOnCylindrical scanners are not supported")
        t_start, t_end, z_start, z_end = _blocks_lor_tables(h, num_views, num_rad, num_axial, rd_min, rd_max)

    lor_descriptor = TabulatedSinogramLORDescriptor(
        xp_,
        dev,
        transaxial_start=t_start,
        transaxial_end=t_end,
        plane_start_z=z_start,
        plane_end_z=z_end,
        symmetry_axis=2,
        sinogram_order=SinogramSpatialAxisOrder.VRP,
    )

    # --- TOF
    tof_parameters = None
    if ndim == 5:
        mash = int(_get(h, "tof mashing factor"))
        max_bins = int(_get(h, "maximum number of (unmashed) tof time bins"))
        if max_bins // mash != num_tof:
            raise ValueError(f"{num_tof} TOF bins in the data, but {max_bins} // {mash} in the scanner parameters")
        if num_tof % 2 == 0:
            raise NotImplementedError("an even number of TOF bins is not supported")
        bin_ps = float(_get(h, "size of unmashed tof time bins (ps)"))
        fwhm_ps = float(_get(h, "tof timing resolution (ps)"))
        tof_parameters = TOFParameters(
            num_tofbins=num_tof,
            tofbin_width=mash * bin_ps * _C_MM_PER_PS_DIV2,
            sigma_tof=fwhm_ps * _C_MM_PER_PS_DIV2 / 2.355,
            num_sigmas=4.0,
            tofcenter_offset=0.0,
        )

    if views is not None:
        views = [int(v) for v in views]
        if any(v < 0 or v >= num_views for v in views):
            raise ValueError(f"views must be in [0, {num_views - 1}]")
    data = _read_projdata_values(path, h, num_tof, num_views, num_axial, num_rad, cache_dir, views) if read_data else None

    return ProjData(
        lor_descriptor=lor_descriptor,
        tof_parameters=tof_parameters,
        data=data,
        header=h,
        segment_ring_differences=list(zip(rd_min, rd_max)),
        segment_planes=segment_planes,
    )


def _cylindrical_lor_tables(h, num_views, num_rad, num_axial, rd_min, rd_max):
    """LOR endpoint tables of STIR's ProjDataInfoCylindricalNoArcCorr (STIR 6.3).

    Returns transaxial start / end (view, radial, 2) and plane start / end z
    (plane): STIR's p2 (start) and p1 (end) on the detector cylinder.
    """
    num_det = int(_get(h, "number of detectors per ring"))
    radius = 10 * (float(_get(h, "inner ring diameter (cm)")) / 2 + float(_get(h, "average depth of interaction (cm)", "0")))
    ring_spacing = 10 * float(_get(h, "distance between rings (cm)"))
    view_offset = np.deg2rad(float(_get(h, "view offset (degrees)", "0")))

    # --- transaxial tables (view, radial, 2): STIR's p2 (start) and p1 (end) on the detector cylinder
    phi = np.arange(num_views) * np.pi / num_views + view_offset
    i_rad = np.arange(num_rad) - num_rad // 2
    s_rad = radius * np.sin(i_rad * np.pi / num_det)
    a_rad = np.sqrt(radius**2 - s_rad**2)
    cphi, sphi = np.cos(phi)[:, None], np.sin(phi)[:, None]
    p1 = np.stack([s_rad * cphi + a_rad * sphi, s_rad * sphi - a_rad * cphi], axis=-1)
    p2 = np.stack([s_rad * cphi - a_rad * sphi, s_rad * sphi + a_rad * cphi], axis=-1)

    # --- axial tables (plane): m -/+ delta * ring_spacing / 2 for p1 / p2
    z_p1, z_p2 = [], []
    for n_ax, dmin, dmax in zip(num_axial, rd_min, rd_max):
        sampling = ring_spacing / (2 if dmax != dmin else 1)
        m = np.arange(n_ax) * sampling - (n_ax - 1) * sampling / 2
        delta = (dmin + dmax) / 2
        z_p1.append(m - delta * ring_spacing / 2)
        z_p2.append(m + delta * ring_spacing / 2)
    return p2, p1, np.concatenate(z_p2), np.concatenate(z_p1)


def _blocks_crystal_positions(h):
    """crystal positions of STIR's GeometryBlocksOnCylindrical (STIR 6.3), in mm.

    Returns the (x, y) position of every detector of a ring (num_det, 2) and
    the z position of every ring (num_rings,), in the gantry-centred frame.
    """
    num_det = int(_get(h, "number of detectors per ring"))
    num_rings = int(_get(h, "number of rings"))
    radius = 10 * (float(_get(h, "inner ring diameter (cm)")) / 2 + float(_get(h, "average depth of interaction (cm)", "0")))
    tilt = np.deg2rad(float(_get(h, "view offset (degrees)", "0")))  # STIR's intrinsic azimuthal tilt
    nct = int(_get(h, "number of crystals per block in transaxial direction"))
    nca = int(_get(h, "number of crystals per block in axial direction"))
    nbt = int(_get(h, "number of blocks per bucket in transaxial direction"))
    nba = int(_get(h, "number of blocks per bucket in axial direction"))
    cs_t = 10 * float(_get(h, "distance between crystals in transaxial direction (cm)"))
    cs_a = 10 * float(_get(h, "distance between crystals in axial direction (cm)"))
    bs_t = 10 * float(_get(h, "distance between blocks in transaxial direction (cm)"))
    bs_a = 10 * float(_get(h, "distance between blocks in axial direction (cm)"))
    if num_det % (nct * nbt) != 0 or num_rings % (nca * nba) != 0:
        raise ValueError("the numbers of detectors per ring / rings are not multiples of the bucket sizes")
    num_buckets_t = num_det // (nct * nbt)
    num_buckets_a = num_rings // (nca * nba)

    # transaxial: buckets of flat blocks; a bucket starts perpendicular to the y axis at y = -radius
    csi = np.pi / num_buckets_t
    gap_t = bs_t - nct * cs_t
    csi_minus_gaps = csi - (csi / bs_t * 2) * (cs_t / 2 + gap_t)
    k = np.arange(num_det)
    bucket, block, crystal = k // (nct * nbt), (k % (nct * nbt)) // nct, k % nct
    x0 = -(((nbt - 1) / 2) * bs_t + ((nct - 1) / 2) * cs_t) + block * bs_t + crystal * cs_t
    y0 = -radius
    alpha = tilt + bucket * 2 * np.pi / num_buckets_t + csi_minus_gaps
    xy = np.stack([-np.sin(alpha) * y0 + np.cos(alpha) * x0, np.cos(alpha) * y0 + np.sin(alpha) * x0], axis=-1)

    # axial: blocks of crystals, centred on the gantry
    gap_a = bs_a - (nca - 1) * cs_a
    r = np.arange(num_rings)
    z = -(bs_a * nba * num_buckets_a - gap_a) / 2 + (r // nca) * bs_a + (r % nca) * cs_a
    return xy, z


def _blocks_lor_tables(h, num_views, num_rad, num_axial, rd_min, rd_max):
    """LOR endpoint tables of STIR's ProjDataInfoBlocksOnCylindricalNoArcCorr (STIR 6.3).

    The LOR of a bin connects the centres of its two crystals.  The detector
    pair of (view, tangential position) is STIR's (as for cylindrical
    scanners), the ring pair of (segment, axial position) has the ring
    difference of the segment (span 1 only).
    """
    num_det = int(_get(h, "number of detectors per ring"))
    num_rings = int(_get(h, "number of rings"))
    if num_views != num_det // 2:
        raise NotImplementedError("mashed views of BlocksOnCylindrical scanners are not supported")
    xy, z = _blocks_crystal_positions(h)

    v = np.arange(num_views)[:, None]
    t = (np.arange(num_rad) - num_rad // 2)[None, :]
    det_a = (v + (t >> 1) + num_det) % num_det
    det_b = (v - ((t + 1) >> 1) + num_det // 2) % num_det

    z_a, z_b = [], []
    for n_ax, dmin, dmax in zip(num_axial, rd_min, rd_max):
        if dmin != dmax:
            raise NotImplementedError("axial compression (span > 1) of BlocksOnCylindrical scanners is not supported")
        if n_ax != num_rings - abs(dmin):
            raise ValueError(f"{n_ax} axial positions for ring difference {dmin}, expected {num_rings - abs(dmin)}")
        ax = np.arange(n_ax)
        ring_a, ring_b = (ax, ax + dmin) if dmin >= 0 else (ax - dmin, ax)
        z_a.append(z[ring_a])
        z_b.append(z[ring_b])
    return xy[det_a], xy[det_b], np.concatenate(z_a), np.concatenate(z_b)


def _select_views(block: np.ndarray, views: list[int] | None) -> np.ndarray:
    """the given views of a (view, axial, radial) block of a memmap (reads only those)"""
    return block if views is None else block[views]


def _read_projdata_values(path, h, num_tof, num_views, num_axial, num_rad, cache_dir, views=None):
    """STIR [TOF][segment][view][axial][tangential] -> (view, radial, plane[, TOF])"""
    dtype = _dtype(h)
    data_file = path.parent / _get(h, "name of data file")
    byte_offset = int(_get(h, "data offset in bytes[1]", h.get("data offset in bytes", "0")))
    num_planes = sum(num_axial)
    count = num_tof * num_views * num_planes * num_rad
    if data_file.stat().st_size - byte_offset < count * dtype.itemsize:
        raise ValueError(f"{data_file} is smaller than the {count} values described by the header")
    num_out_views = num_views if views is None else len(views)
    out_shape = (num_out_views, num_rad, num_planes) + ((num_tof,) if num_tof > 1 else ())
    scale = 1.0
    for key in ("image scaling factor[1]", "data rescale factor"):
        if key in h:
            scale *= float(h[key])

    cache_file = None
    if cache_dir is not None:
        st = data_file.stat()
        key = f"v2|{data_file.resolve()}|{st.st_size}|{st.st_mtime_ns}|{byte_offset}|{dtype.str}|{scale}|{views}"
        import hashlib

        cache_file = Path(cache_dir) / f"stir_projdata_{hashlib.sha1(key.encode()).hexdigest()[:16]}.npy"
        if cache_file.exists():
            arr = np.load(cache_file, mmap_mode="r")
            if arr.shape == out_shape:
                return arr
            del arr  # release the memory map of the stale file (Windows cannot replace an open file)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(f".{os.getpid()}.tmp.npy")
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=out_shape)
    else:
        out = np.empty(out_shape, dtype=np.float32)

    raw = np.memmap(data_file, dtype=dtype, mode="r", offset=byte_offset, shape=(count,))
    seg_size = [num_views * n * num_rad for n in num_axial]
    tof_size = sum(seg_size)
    plane = 0
    for iseg, n_ax in enumerate(num_axial):
        seg_offset = sum(seg_size[:iseg])
        block = np.stack(
            [
                _select_views(
                    raw[t * tof_size + seg_offset : t * tof_size + seg_offset + seg_size[iseg]].reshape(num_views, n_ax, num_rad),
                    views,
                )
                for t in range(num_tof)
            ],
            axis=-1,
        )  # (view, axial, radial, TOF)
        block = np.swapaxes(block, 1, 2)  # (view, radial, axial, TOF)
        if num_tof == 1:
            block = block[..., 0]
        out[:, :, plane : plane + n_ax, ...] = block if scale == 1.0 else block * np.float32(scale)
        plane += n_ax
    del raw

    if cache_file is None:
        return out
    out.flush()
    del out
    os.replace(tmp, cache_file)
    return np.load(cache_file, mmap_mode="r")
