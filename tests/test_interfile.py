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


# ---------------------------------------------------------------------------
# projection data (.hs)
# ---------------------------------------------------------------------------

# a small TOF projection data header in the format of the PETRIC2 Vision 600 data:
# 3 segments with ring differences {-3,-2}, {-1..1}, {2,3}; 4 rings
PROJ_HEADER = """!INTERFILE  :=
!imaging modality := PT
name of data file := {data}
originating system := test
!version of keys := STIR6.0
!GENERAL DATA :=
!GENERAL IMAGE DATA :=
!type of data := PET
imagedata byte order := LITTLEENDIAN
!PET STUDY (General) :=
!PET data type := Emission
applied corrections := {{None}}
!number format := float
!number of bytes per pixel := 4
number of dimensions := {ndim}
{tof_axis}matrix axis label [4] := segment
!matrix size [4] := 3
matrix axis label [3] := view
!matrix size [3] := 4
matrix axis label [2] := axial coordinate
!matrix size [2] := {{ 2,7,2}}
matrix axis label [1] := tangential coordinate
!matrix size [1] := 6
minimum ring difference per segment := {{ -3,-1,2}}
maximum ring difference per segment := {{ -2,1,3}}
Scanner parameters:=
  Scanner type := test
  Number of rings                          := 4
  Number of detectors per ring             := 16
  Inner ring diameter (cm)                 := 20
  Average depth of interaction (cm)        := 0.5
  Distance between rings (cm)              := 0.4
  Default bin size (cm)                    := 0.2
  View offset (degrees)                    := {view_offset}
  Maximum number of non-arc-corrected bins := 6
  Default number of arc-corrected bins     := 6
{tof_scanner}  Scanner geometry (BlocksOnCylindrical/Cylindrical/Generic)  := {geometry}
End scanner parameters:=
number of time frames := 1
!END OF INTERFILE :=
"""

NUM_AX = [2, 7, 2]


def _proj_header(data="p.s", tof=True, view_offset=0, geometry="Cylindrical", tof_bins=3, mash=2):
    tof_axis = f"matrix axis label [5] := timing positions\n!matrix size [5] := {tof_bins}\nTOF mashing factor := {mash}\n" if tof else ""
    tof_scanner = (
        "  Maximum number of (unmashed) TOF time bins := 7\n"
        "  Size of unmashed TOF time bins (ps)        := 50\n"
        "  TOF timing resolution (ps)                 := 200\n"
        if tof
        else ""
    )
    return PROJ_HEADER.format(data=data, ndim=5 if tof else 4, tof_axis=tof_axis, view_offset=view_offset,
                              tof_scanner=tof_scanner, geometry=geometry)


def _coded_stir_projdata(num_tof):
    """STIR order [TOF][segment][view][axial][tangential], value 10000 t + 1000 seg + 100 view + 10 ax + tang"""
    parts = []
    for t in range(num_tof):
        for seg, n_ax in enumerate(NUM_AX):
            v, a, r = np.meshgrid(np.arange(4), np.arange(n_ax), np.arange(6), indexing="ij")
            parts.append((10000 * t + 1000 * seg + 100 * v + 10 * a + r).ravel())
    return np.concatenate(parts).astype("<f4")


@pytest.mark.parametrize("tof", [False, True])
def test_read_projdata_layout(tmp_path: Path, xp: ModuleType, dev: str, tof: bool) -> None:
    (tmp_path / "p.hs").write_text(_proj_header(tof=tof))
    _coded_stir_projdata(3 if tof else 1).tofile(tmp_path / "p.s")
    pd = interfile.read_projdata(tmp_path / "p.hs", xp=xp, dev=dev)

    ld = pd.lor_descriptor
    assert ld.sinogram_order.name == "VRP"
    assert ld.spatial_sinogram_shape == (4, 6, 11)
    assert pd.data.shape == (4, 6, 11) + ((3,) if tof else ())
    assert pd.segment_ring_differences == [(-3, -2), (-1, 1), (2, 3)]
    assert pd.segment_planes == [slice(0, 2), slice(2, 9), slice(9, 11)]
    # our (view, radial, plane[, TOF]) = STIR [TOF][segment][view][axial][tangential]
    for plane, (seg, ax) in enumerate([(s, a) for s, n in enumerate(NUM_AX) for a in range(n)]):
        for t in range(3 if tof else 1):
            v, r = np.meshgrid(np.arange(4), np.arange(6), indexing="ij")
            expected = 10000 * t + 1000 * seg + 100 * v + 10 * ax + r
            got = pd.data[:, :, plane, t] if tof else pd.data[:, :, plane]
            np.testing.assert_array_equal(got, expected)

    if tof:
        tp = pd.tof_parameters
        c2 = 0.299792458 / 2
        assert tp.num_tofbins == 3
        assert tp.tofbin_width == pytest.approx(2 * 50 * c2)
        assert float(tp.sigma_tof) == pytest.approx(200 * c2 / 2.355)
        assert tp.num_sigmas == 4.0
    else:
        assert pd.tof_parameters is None


def test_read_projdata_lor_geometry(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    """LORs from STIR's formulas, computed by hand"""
    (tmp_path / "p.hs").write_text(_proj_header(tof=False, view_offset=30))
    _coded_stir_projdata(1).tofile(tmp_path / "p.s")
    ld = interfile.read_projdata(tmp_path / "p.hs", xp=xp, dev=dev, read_data=False).lor_descriptor
    xs, xe = (to_numpy_array(c) for c in ld.get_lor_coordinates())  # (view, radial, plane, 3)
    R, N, rs = 100.0 + 5.0, 16, 4.0  # mm: inner radius + DOI, detectors per ring, ring spacing

    for view in range(4):
        phi = view * np.pi / 4 + np.deg2rad(30)
        for rad in range(6):
            s = R * np.sin((rad - 3) * np.pi / N)  # tangential positions -3 .. 2
            a = np.sqrt(R**2 - s**2)
            p1 = [s * np.cos(phi) + a * np.sin(phi), s * np.sin(phi) - a * np.cos(phi)]
            p2 = [s * np.cos(phi) - a * np.sin(phi), s * np.sin(phi) + a * np.cos(phi)]
            np.testing.assert_allclose(xs[view, rad, 0, :2], p2, atol=1e-3)  # start = STIR's p2
            np.testing.assert_allclose(xe[view, rad, 0, :2], p1, atol=1e-3)
            np.testing.assert_allclose(np.hypot(*xs[view, rad, 0, :2]), R, atol=1e-3)

    # axial: segment 1 (ring differences -1..1): 7 axial positions, sampling rs / 2, delta 0
    z_mid = (np.arange(7) - 3) * rs / 2
    np.testing.assert_allclose(xs[0, 0, 2:9, 2], z_mid, atol=1e-4)
    np.testing.assert_allclose(xe[0, 0, 2:9, 2], z_mid, atol=1e-4)
    # segment 0 (ring differences -3, -2): 2 axial positions, sampling rs / 2, delta -2.5
    m = (np.arange(2) - 0.5) * rs / 2
    np.testing.assert_allclose(xs[0, 0, 0:2, 2], m - 2.5 * rs / 2, atol=1e-4)  # p2: m + delta rs / 2
    np.testing.assert_allclose(xe[0, 0, 0:2, 2], m + 2.5 * rs / 2, atol=1e-4)  # p1: m - delta rs / 2


def test_read_projdata_cache(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    (tmp_path / "p.hs").write_text(_proj_header(tof=True))
    _coded_stir_projdata(3).tofile(tmp_path / "p.s")
    in_memory = interfile.read_projdata(tmp_path / "p.hs").data
    cached = interfile.read_projdata(tmp_path / "p.hs", cache_dir=tmp_path / "cache").data
    assert isinstance(cached, np.memmap) and not cached.flags.writeable
    np.testing.assert_array_equal(cached, in_memory)
    files = list((tmp_path / "cache").glob("stir_projdata_*.npy"))
    assert len(files) == 1
    mtime = files[0].stat().st_mtime_ns
    again = interfile.read_projdata(tmp_path / "p.hs", cache_dir=tmp_path / "cache").data  # reused
    np.testing.assert_array_equal(again, in_memory)
    assert files[0].stat().st_mtime_ns == mtime


def test_projdata_with_projector(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    """the descriptor and TOF parameters work with the projector and the image geometry"""
    import parallelproj.projectors as ppp

    (tmp_path / "p.hs").write_text(_proj_header(tof=True))
    _coded_stir_projdata(3).tofile(tmp_path / "p.s")
    pd = interfile.read_projdata(tmp_path / "p.hs", xp=xp, dev=dev)
    geom = interfile.ImageGeometry((21, 21, 7), (5.0, 5.0, 2.0), (-50.0, -50.0, 0.0))
    assert geom.gantry_origin == (-50.0, -50.0, -6.0)
    proj = ppp.RegularPolygonPETProjector(pd.lor_descriptor, geom.shape, geom.voxel_size, img_origin=geom.gantry_origin)
    proj.tof_parameters = pd.tof_parameters
    assert proj.out_shape == pd.data.shape
    x = xp.ones(geom.shape, dtype=xp.float32, device=dev)
    y = to_numpy_array(proj(x))
    assert y.shape == pd.data.shape and y.max() > 0
    # a centred uniform image: the TOF profile of central LORs is symmetric
    np.testing.assert_allclose(y[:, 3, 5, 0], y[:, 3, 5, 2], rtol=1e-4)


@pytest.mark.parametrize(
    "kwargs, change, error, match",
    [
        (dict(geometry="Generic"), None, NotImplementedError, "scanner geometry"),
        (dict(tof_bins=2, mash=3), None, NotImplementedError, "even number"),
        (dict(tof_bins=3, mash=3), None, ValueError, "TOF bins"),
        (dict(), ("applied corrections := {None}", "applied corrections := {arc correction}"), NotImplementedError, "arc-corrected"),
        (dict(), ("matrix axis label [3] := view", "matrix axis label [3] := angle"), ValueError, "layout"),
        (dict(), ("maximum ring difference per segment := { -2,1,3}", "maximum ring difference per segment := { -2,1}"), ValueError, "segments"),
        (dict(), ("maximum ring difference per segment := { -2,1,3}", "maximum ring difference per segment := { -4,1,3}"), ValueError, "minimum ring difference"),
        (dict(), ("number of time frames := 1", "number of time frames := 2"), ValueError, "single-frame"),
    ],
)
def test_read_projdata_invalid(tmp_path: Path, xp: ModuleType, dev: str, kwargs, change, error, match) -> None:
    text = _proj_header(**kwargs)
    if change is not None:
        text = text.replace(*change)
    (tmp_path / "p.hs").write_text(text)
    _coded_stir_projdata(3).tofile(tmp_path / "p.s")
    with pytest.raises(error, match=match):
        interfile.read_projdata(tmp_path / "p.hs")


def test_read_projdata_short_file(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    (tmp_path / "p.hs").write_text(_proj_header(tof=True))
    _coded_stir_projdata(2).tofile(tmp_path / "p.s")  # one TOF bin missing
    with pytest.raises(ValueError, match="smaller"):
        interfile.read_projdata(tmp_path / "p.hs")
    assert interfile.read_projdata(tmp_path / "p.hs", read_data=False).data is None


def test_read_projdata_scaling_and_stale_cache(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    (tmp_path / "p.hs").write_text(
        _proj_header(tof=True).replace("number of time frames := 1", "number of time frames := 1\ndata rescale factor := 2")
    )
    _coded_stir_projdata(3).tofile(tmp_path / "p.s")
    plain = _coded_stir_projdata(3)
    scaled = interfile.read_projdata(tmp_path / "p.hs").data
    assert float(scaled.max()) == 2 * float(plain.max())

    cached = interfile.read_projdata(tmp_path / "p.hs", cache_dir=tmp_path / "c").data
    (cache_file,) = (tmp_path / "c").glob("stir_projdata_*.npy")
    del cached
    np.save(cache_file, np.zeros((2, 2), dtype=np.float32))  # stale file with the wrong shape
    again = interfile.read_projdata(tmp_path / "p.hs", cache_dir=tmp_path / "c").data
    np.testing.assert_array_equal(again, scaled)


def test_read_projdata_views(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    (tmp_path / "p.hs").write_text(_proj_header(tof=True))
    _coded_stir_projdata(3).tofile(tmp_path / "p.s")
    full = interfile.read_projdata(tmp_path / "p.hs").data
    sub = interfile.read_projdata(tmp_path / "p.hs", views=[3, 1])
    np.testing.assert_array_equal(sub.data, full[[3, 1]])
    assert sub.lor_descriptor.num_views == 4  # the descriptor describes all views
    cached = interfile.read_projdata(tmp_path / "p.hs", views=[3, 1], cache_dir=tmp_path / "c").data
    np.testing.assert_array_equal(cached, full[[3, 1]])
    with pytest.raises(ValueError, match="views"):
        interfile.read_projdata(tmp_path / "p.hs", views=[4])


# ---------------------------------------------------------------------------
# projection data of BlocksOnCylindrical scanners
# ---------------------------------------------------------------------------

# the scanner of the PETRIC2 NeuroLF data (STIR 6.3 header), span 1
NEUROLF_SCANNER = """  Scanner type := NeuroLF_15mm
  Number of rings                          := 48
  Number of detectors per ring             := 256
  Inner ring diameter (cm)                 := 26.8
  Average depth of interaction (cm)        := 0.826007
  Distance between rings (cm)              := 0.3313
  Default bin size (cm)                    := 0.16565
  View offset (degrees)                    := -178.143
  Maximum number of non-arc-corrected bins := 180
  Default number of arc-corrected bins     := 180
  Number of blocks per bucket in transaxial direction         := 4
  Number of blocks per bucket in axial direction              := 6
  Number of crystals per block in axial direction             := 8
  Number of crystals per block in transaxial direction        := 8
  Number of detector layers                                   := 1
  Scanner geometry (BlocksOnCylindrical/Cylindrical/Generic)  := BlocksOnCylindrical
  Distance between crystals in axial direction (cm)           := 0.3313
  Distance between crystals in transaxial direction (cm)      := 0.3313
  Distance between blocks in axial direction (cm)             := 2.736
  Distance between blocks in transaxial direction (cm)        := 2.736
"""

# a small BlocksOnCylindrical scanner: 4 buckets of 2 blocks of 2 crystals (16 detectors), 4 rings in 2 axial blocks
SMALL_BLOCKS_SCANNER = """  Scanner type := test
  Number of rings                          := 4
  Number of detectors per ring             := 16
  Inner ring diameter (cm)                 := 20
  Average depth of interaction (cm)        := 0.5
  Distance between rings (cm)              := 0.4
  Default bin size (cm)                    := 0.2
  View offset (degrees)                    := 10
  Maximum number of non-arc-corrected bins := 6
  Default number of arc-corrected bins     := 6
  Number of blocks per bucket in transaxial direction         := 2
  Number of blocks per bucket in axial direction              := 1
  Number of crystals per block in axial direction             := 2
  Number of crystals per block in transaxial direction        := 2
  Scanner geometry (BlocksOnCylindrical/Cylindrical/Generic)  := BlocksOnCylindrical
  Distance between crystals in axial direction (cm)           := 0.4
  Distance between crystals in transaxial direction (cm)      := 0.5
  Distance between blocks in axial direction (cm)             := 1.0
  Distance between blocks in transaxial direction (cm)        := 1.2
"""


def _blocks_header(scanner, num_rings, num_views, num_rad, data="p.s", ring_diffs=None, extra=""):
    ring_diffs = list(range(-(num_rings - 1), num_rings)) if ring_diffs is None else ring_diffs
    num_ax = [num_rings - abs(d) for d in ring_diffs]
    lst = lambda v: "{ " + ",".join(str(i) for i in v) + "}"  # noqa: E731
    return f"""!INTERFILE  :=
!imaging modality := PT
name of data file := {data}
!version of keys := STIR6.0
!GENERAL DATA :=
!GENERAL IMAGE DATA :=
!type of data := PET
imagedata byte order := LITTLEENDIAN
!PET STUDY (General) :=
!PET data type := Emission
applied corrections := {{None}}
!number format := float
!number of bytes per pixel := 4
number of dimensions := 4
{extra}matrix axis label [4] := segment
!matrix size [4] := {len(ring_diffs)}
matrix axis label [3] := view
!matrix size [3] := {num_views}
matrix axis label [2] := axial coordinate
!matrix size [2] := {lst(num_ax)}
matrix axis label [1] := tangential coordinate
!matrix size [1] := {num_rad}
minimum ring difference per segment := {lst(ring_diffs)}
maximum ring difference per segment := {lst(ring_diffs)}
Scanner parameters:=
{scanner}End scanner parameters:=
number of time frames := 1
!END OF INTERFILE :=
""", num_ax


# LORs of the NeuroLF data computed by STIR 6.3 (ProjDataInfo.get_LOR, intersected with a cylinder of radius 200 mm):
# (segment, axial position, view, tangential index from 0), and the two (x, y, z) points in mm
NEUROLF_STIR_LORS = [
    ((0, 0, 0, 0), (132.0089, 150.2453, -79.9960), (122.8232, -157.8432, -79.9960)),
    ((0, 0, 37, 90), (155.4224, -125.8724, -79.9960), (-155.4225, 125.8724, -79.9960)),
    ((1, 0, 100, 179), (-10.6059, -199.7186, -82.3048), (198.2078, 26.7148, -74.4963)),
    ((1, 20, 64, 45), (-182.4001, 82.0378, -12.8644), (188.3342, 67.3071, -7.8686)),
    ((10, 3, 127, 133), (59.5273, -190.9359, -78.6500), (83.5357, 181.7190, -27.6119)),
    ((47, 0, 5, 10), (114.0120, 164.3206, -152.0164), (129.7188, -152.2269, 164.7588)),
    ((-47, 0, 90, 170), (-51.0750, -193.3684, 152.0150), (200.0000, 0.0486, -164.7605)),
    ((25, 11, 50, 95), (181.8444, -83.2623, 60.0263), (-188.3937, 67.1403, -59.7834)),
]


def _cylinder_intersections(p, q, radius):
    u = q - p
    a = u[0] ** 2 + u[1] ** 2
    b = 2 * (p[0] * u[0] + p[1] * u[1])
    c = p[0] ** 2 + p[1] ** 2 - radius**2
    disc = np.sqrt(b**2 - 4 * a * c)
    return p + (-b - disc) / (2 * a) * u, p + (-b + disc) / (2 * a) * u


def test_read_projdata_blocks_neurolf_matches_stir(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    """the LORs of the NeuroLF header are STIR's (reference values computed with STIR 6.3)"""
    text, num_ax = _blocks_header(NEUROLF_SCANNER, 48, 128, 180)
    (tmp_path / "p.hs").write_text(text)
    pd = interfile.read_projdata(tmp_path / "p.hs", xp=xp, dev=dev, read_data=False)
    ld = pd.lor_descriptor
    assert ld.spatial_sinogram_shape == (128, 180, 48 * 48)
    assert len(pd.segment_planes) == 95 and pd.segment_ring_differences[0] == (-47, -47)
    xs, xe = (to_numpy_array(c).astype(np.float64) for c in ld.get_lor_coordinates())
    first_plane = {d: sl.start for d, sl in zip(range(-47, 48), pd.segment_planes)}
    for (seg, ax, view, rad), s1, s2 in NEUROLF_STIR_LORS:
        plane = first_plane[seg] + ax
        e1, e2 = _cylinder_intersections(xs[view, rad, plane], xe[view, rad, plane], 200.0)
        ref = np.array([s1, s2])
        # the same line (the order of the two points does not matter for non-TOF data)
        err = min(np.abs(np.array([e1, e2]) - ref).max(), np.abs(np.array([e2, e1]) - ref).max())
        assert err < 0.01, (seg, ax, view, rad, err)


def test_read_projdata_blocks_crystal_geometry(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    """crystals on flat blocks: block faces at the effective radius, crystal and block spacing, ring positions"""
    from parallelproj.io.interfile import _blocks_crystal_positions

    text, _ = _blocks_header(SMALL_BLOCKS_SCANNER, 4, 8, 6)
    h = interfile.read_header(_write(tmp_path / "p.hs", text))
    xy, z = _blocks_crystal_positions(h)
    assert xy.shape == (16, 2)
    radius = 100.0 + 5.0
    for bucket in range(4):  # 2 blocks of 2 crystals per bucket, all on one flat face
        c = xy[4 * bucket : 4 * bucket + 4]
        face = c[1] - c[0]
        normal = np.array([-face[1], face[0]]) / np.linalg.norm(face)
        np.testing.assert_allclose(np.abs(c @ normal), radius, atol=1e-6)  # face at distance R from the axis
        np.testing.assert_allclose(np.linalg.norm(np.diff(c, axis=0), axis=1), [5.0, 12.0 - 5.0, 5.0], atol=1e-6)
    # buckets rotated by 90 degrees
    np.testing.assert_allclose(np.linalg.norm(xy[:4], axis=1), np.linalg.norm(xy[4:8], axis=1), atol=1e-6)
    # rings: 2 axial blocks of 2 crystals (spacing 4 mm, block spacing 10 mm), centred on the gantry
    np.testing.assert_allclose(z, [-7.0, -3.0, 3.0, 7.0], atol=1e-6)


def _write(path, text):
    path.write_text(text)
    return path


def test_read_projdata_blocks_layout_and_lors(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    from parallelproj.io.interfile import _blocks_crystal_positions

    text, num_ax = _blocks_header(SMALL_BLOCKS_SCANNER, 4, 8, 6)
    (tmp_path / "p.hs").write_text(text)
    parts = []  # STIR order [segment][view][axial][tangential], value 1000 seg + 100 view + 10 ax + tang
    for seg, n_ax in enumerate(num_ax):
        v, a, r = np.meshgrid(np.arange(8), np.arange(n_ax), np.arange(6), indexing="ij")
        parts.append((1000 * seg + 100 * v + 10 * a + r).ravel())
    np.concatenate(parts).astype("<f4").tofile(tmp_path / "p.s")
    pd = interfile.read_projdata(tmp_path / "p.hs", xp=xp, dev=dev)
    assert pd.tof_parameters is None
    assert pd.data.shape == (8, 6, 16)
    assert pd.segment_ring_differences == [(d, d) for d in range(-3, 4)]
    for plane, (seg, ax) in enumerate([(s, a) for s, n in enumerate(num_ax) for a in range(n)]):
        v, r = np.meshgrid(np.arange(8), np.arange(6), indexing="ij")
        np.testing.assert_array_equal(pd.data[:, :, plane], 1000 * seg + 100 * v + 10 * ax + r)

    # LORs connect the crystal pairs of STIR's (view, tangential) -> detector mapping and the rings of the segment
    xy, z = _blocks_crystal_positions(pd.header)
    xs, xe = (to_numpy_array(c) for c in pd.lor_descriptor.get_lor_coordinates())
    for view in range(8):
        for rad in range(6):
            t = rad - 3
            det_a, det_b = (view + (t >> 1)) % 16, (view - ((t + 1) >> 1) + 8) % 16
            np.testing.assert_allclose(xs[view, rad, 0, :2], xy[det_a], atol=1e-4)
            np.testing.assert_allclose(xe[view, rad, 0, :2], xy[det_b], atol=1e-4)
    # segment -3 (plane 0): rings 3 -> 0; segment +3 (last plane): rings 0 -> 3; segment 0: same ring
    np.testing.assert_allclose([xs[0, 0, 0, 2], xe[0, 0, 0, 2]], [z[3], z[0]], atol=1e-5)
    np.testing.assert_allclose([xs[0, 0, -1, 2], xe[0, 0, -1, 2]], [z[0], z[3]], atol=1e-5)
    seg0 = pd.segment_planes[3]
    np.testing.assert_allclose(to_numpy_array(pd.lor_descriptor.plane_start_z)[seg0], z, atol=1e-5)
    np.testing.assert_allclose(to_numpy_array(pd.lor_descriptor.plane_end_z)[seg0], z, atol=1e-5)


@pytest.mark.parametrize(
    "kwargs, change, error, match",
    [
        (dict(num_views=4), None, NotImplementedError, "mashed views"),
        (dict(ring_diffs=[-1, 0, 1]), ("maximum ring difference per segment := { -1,0,1}", "maximum ring difference per segment := { 0,0,1}"), NotImplementedError, "span"),
        (dict(), ("!matrix size [2] := { 1,2,3,4,3,2,1}", "!matrix size [2] := { 1,2,3,3,3,2,1}"), ValueError, "axial positions"),
        (dict(num_views=9), ("Number of detectors per ring             := 16", "Number of detectors per ring             := 18"), ValueError, "multiples"),
        (dict(extra="matrix axis label [5] := timing positions\n!matrix size [5] := 1\n"), ("number of dimensions := 4", "number of dimensions := 5"), NotImplementedError, "TOF"),
    ],
)
def test_read_projdata_blocks_invalid(tmp_path: Path, xp: ModuleType, dev: str, kwargs, change, error, match) -> None:
    kwargs = dict(kwargs)
    num_views = kwargs.pop("num_views", 8)
    text, _ = _blocks_header(SMALL_BLOCKS_SCANNER, 4, num_views, 6, **kwargs)
    if change is not None:
        assert change[0] in text
        text = text.replace(*change)
    (tmp_path / "p.hs").write_text(text)
    with pytest.raises(error, match=match):
        interfile.read_projdata(tmp_path / "p.hs", read_data=False)


def test_write_image_array_scalars(tmp_path: Path, xp: ModuleType, dev: str) -> None:
    """geometry given as array scalars (e.g. ``tuple(np.asarray(...))``) gives
    a readable header with plain numbers (#231)"""
    v = xp.asarray([2.0, 2.5, 3.0], dtype=xp.float64, device=dev)
    o = xp.asarray([-4.0, -7.5, 0.0], dtype=xp.float64, device=dev)
    shape = (np.int64(5), np.int32(7), 3.0)
    geom = interfile.ImageGeometry(shape, tuple(v[i] for i in range(3)), tuple(o[i] for i in range(3)))
    assert geom.shape == (5, 7, 3) and all(type(n) is int for n in geom.shape)
    assert all(type(x) is float for x in geom.voxel_size + geom.first_pixel_offset)
    assert geom == interfile.ImageGeometry((5, 7, 3), (2.0, 2.5, 3.0), (-4.0, -7.5, 0.0))

    img = xp.ones(geom.shape, dtype=xp.float32, device=dev)
    hv = interfile.write_image(tmp_path / "s.hv", img, geom)
    text = hv.read_text()
    assert "np." not in text and "tensor" not in text and "Array" not in text
    assert "scaling factor (mm/pixel) [2] := 2.5" in text
    assert "first pixel offset (mm) [1] := -4.0" in text
    _, geom2 = interfile.read_image(hv)
    assert geom2 == geom


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(shape=(5, 7), voxel_size=(1.0, 1.0, 1.0), first_pixel_offset=(0.0, 0.0, 0.0)),
        dict(shape=(5, 7, 2.5), voxel_size=(1.0, 1.0, 1.0), first_pixel_offset=(0.0, 0.0, 0.0)),
        dict(shape=(5, 0, 3), voxel_size=(1.0, 1.0, 1.0), first_pixel_offset=(0.0, 0.0, 0.0)),
        dict(shape=(5, 7, 3), voxel_size=(1.0, -1.0, 1.0), first_pixel_offset=(0.0, 0.0, 0.0)),
        dict(shape=(5, 7, 3), voxel_size=(1.0, 1.0, 1.0), first_pixel_offset=(0.0, float("nan"), 0.0)),
    ],
)
def test_image_geometry_validation(xp: ModuleType, dev: str, kwargs) -> None:
    with pytest.raises(ValueError):
        interfile.ImageGeometry(**kwargs)


@pytest.mark.parametrize("name", ["img.v", "img.V"])
def test_write_image_rejects_data_suffix(tmp_path: Path, xp: ModuleType, dev: str, name) -> None:
    geom = interfile.ImageGeometry((2, 2, 2), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match=r"\.hv"):
        interfile.write_image(tmp_path / name, xp.ones((2, 2, 2), device=dev), geom)
    assert not (tmp_path / name).exists()
