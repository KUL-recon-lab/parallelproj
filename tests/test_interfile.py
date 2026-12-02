"""parallelproj.io.interfile: STIR Interfile images (#208)."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from parallelproj import to_numpy_array
from parallelproj.io import interfile

from .config import pytestmark  # noqa: F401

# the header of a PETRIC2 image (Siemens_mMR_NEMA_IQ/OSEM_image.hv), with a small matrix
PETRIC_HEADER = """!INTERFILE  :=
!imaging modality := PT
originating system := 2008
!version of keys := STIR6.0
name of data file := {data}
!GENERAL DATA :=
!GENERAL IMAGE DATA :=
!type of data := PET
imagedata byte order := LITTLEENDIAN
number of radionuclides := 1
radionuclide name[1] := ^18^Fluorine
radionuclide halflife (sec)[1] := 6584.04
radionuclide branching factor[1] := 0.9686
!PET STUDY (General) :=
!PET data type := Image
process status := Reconstructed
!number format := float
!number of bytes per pixel := 4
number of dimensions := 3
matrix axis label [1] := x
!matrix size [1] := 6
scaling factor (mm/pixel) [1] := 2.08626
matrix axis label [2] := y
!matrix size [2] := 4
scaling factor (mm/pixel) [2] := 2.08626
matrix axis label [3] := z
!matrix size [3] := 3
scaling factor (mm/pixel) [3] := 2.03125
first pixel offset (mm) [1] := -6.25878
first pixel offset (mm) [2] := -4.17252
first pixel offset (mm) [3] := 1.52588e-05
number of time frames := 1
!END OF INTERFILE :=
"""


def _coded_stir_array(nx, ny, nz, dtype="<f4"):
    """STIR order [z][y][x] with value 100 z + 10 y + x"""
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    return (100 * z + 10 * y + x).astype(dtype)


def test_read_petric_header_and_axis_order(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    (tmp_path / "img.hv").write_text(PETRIC_HEADER.format(data="img.v"))
    _coded_stir_array(6, 4, 3).tofile(tmp_path / "img.v")

    h = interfile.read_header(tmp_path / "img.hv")
    assert h["matrix size[1]"] == "6" and h["number format"] == "float" and h["interfile"] == ""

    img, geom = interfile.read_image(tmp_path / "img.hv", xp=xp, dev=dev)
    assert geom.shape == (6, 4, 3)
    assert geom.voxel_size == (2.08626, 2.08626, 2.03125)
    assert geom.first_pixel_offset == (-6.25878, -4.17252, 1.52588e-05)
    assert geom.origin == geom.first_pixel_offset
    a = to_numpy_array(img)
    assert a.shape == (6, 4, 3) and a.dtype == np.float32 and a.flags.c_contiguous
    i, j, k = np.meshgrid(np.arange(6), np.arange(4), np.arange(3), indexing="ij")
    np.testing.assert_array_equal(a, 100 * k + 10 * j + i)  # ours[i, j, k] = stir[k, j, i]

    # NumPy by default
    a_np, _ = interfile.read_image(tmp_path / "img.hv")
    assert isinstance(a_np, np.ndarray)


def test_write_read_roundtrip(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    rng = np.random.default_rng(0)
    geom = interfile.ImageGeometry((5, 7, 3), (2.0, 2.5, 3.0), (-4.0, -7.5, 0.0))
    img = xp.asarray(rng.random(geom.shape), dtype=xp.float32, device=dev)
    hv = interfile.write_image(tmp_path / "out.hv", img, geom)
    assert hv.with_suffix(".v").exists()

    back, geom2 = interfile.read_image(hv, xp=xp, dev=dev)
    assert geom2 == geom
    np.testing.assert_array_equal(to_numpy_array(back), to_numpy_array(img))
    # on disk in STIR order [z][y][x]
    raw = np.fromfile(hv.with_suffix(".v"), dtype="<f4").reshape(3, 7, 5)
    np.testing.assert_array_equal(np.transpose(raw, (2, 1, 0)), to_numpy_array(img))

    with pytest.raises(ValueError, match="shape"):
        interfile.write_image(tmp_path / "bad.hv", img[:-1, ...], geom)


def test_big_endian_integer_offset_and_scaling(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    header = PETRIC_HEADER.format(data="img.raw").replace(
        "imagedata byte order := LITTLEENDIAN", "imagedata byte order := BIGENDIAN"
    ).replace("!number format := float", "!number format := signed integer").replace(
        "!number of bytes per pixel := 4", "!number of bytes per pixel := 2\ndata offset in bytes[1] := 16"
    ).replace("number of time frames := 1", "number of time frames := 1\nimage scaling factor[1] := 0.5\n; a comment := ignored")
    (tmp_path / "img.hv").write_text(header)
    with open(tmp_path / "img.raw", "wb") as f:
        f.write(b"\0" * 16)
        _coded_stir_array(6, 4, 3, dtype=">i2").tofile(f)
    a, _ = interfile.read_image(tmp_path / "img.hv")
    i, j, k = np.meshgrid(np.arange(6), np.arange(4), np.arange(3), indexing="ij")
    np.testing.assert_array_equal(a, 0.5 * (100 * k + 10 * j + i))
    assert "a comment" not in interfile.read_header(tmp_path / "img.hv")


@pytest.mark.parametrize(
    "old, new, match",
    [
        ("number of dimensions := 3", "number of dimensions := 4", "3D"),
        ("number of time frames := 1", "number of time frames := 2", "single-frame"),
        ("matrix axis label [1] := x", "matrix axis label [1] := z", "axis label"),
        ("!number format := float", "!number format := complex", "number format"),
        ("imagedata byte order := LITTLEENDIAN", "imagedata byte order := MIDDLEENDIAN", "byte order"),
        ("!matrix size [2] := 4", "", "matrix size"),
    ],
)
def test_invalid_headers(tmp_path: Path, old: str, new: str, match: str, xp: ModuleType, dev: str) -> None:
    (tmp_path / "img.hv").write_text(PETRIC_HEADER.format(data="img.v").replace(old, new))
    _coded_stir_array(6, 4, 3).tofile(tmp_path / "img.v")
    with pytest.raises(ValueError, match=match):
        interfile.read_image(tmp_path / "img.hv")


def test_not_interfile_and_short_data(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    (tmp_path / "x.hv").write_text("hello := world\n")
    with pytest.raises(ValueError, match="not an Interfile header"):
        interfile.read_header(tmp_path / "x.hv")
    (tmp_path / "img.hv").write_text(PETRIC_HEADER.format(data="img.v"))
    _coded_stir_array(6, 4, 2).tofile(tmp_path / "img.v")  # one plane missing
    with pytest.raises(ValueError, match="expected 72"):
        interfile.read_image(tmp_path / "img.hv")
