"""STIR Interfile files.

Interfile is a text header (``.hv`` for images, ``.hs`` for projection data)
of ``key := value`` lines, plus a raw binary data file.  This module reads the
headers and images written by STIR (``!version of keys := STIR6.0``), e.g. the
images of the PETRIC challenge data sets.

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

Only the keys used by STIR for single-frame 3D images are supported; anything
else raises a ``ValueError`` instead of being guessed.
"""

from __future__ import annotations

import dataclasses
import os
import re
from pathlib import Path
from types import ModuleType

import numpy as np

from .._backend import Array, to_numpy_array

__all__ = ["ImageGeometry", "read_header", "read_image", "write_image"]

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

    @property
    def origin(self) -> tuple[float, float, float]:
        """coordinates of voxel ``[0, 0, 0]`` -- the ``img_origin`` of the
        parallelproj projectors -- in this image's own frame (same as
        ``first_pixel_offset``)"""
        return self.first_pixel_offset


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
        with the suffix ``.v``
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
            f"!matrix size [{i + 1}] := {geometry.shape[i]}",
            f"scaling factor (mm/pixel) [{i + 1}] := {geometry.voxel_size[i]!r}",
        ]
    lines += [f"first pixel offset (mm) [{i + 1}] := {geometry.first_pixel_offset[i]!r}" for i in range(3)]
    lines += ["number of time frames := 1", "!END OF INTERFILE :="]
    path.write_text("\n".join(lines) + "\n")
    return path
