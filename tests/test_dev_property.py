"""Every object with a device exposes it as ``dev``, as the device object of
its arrays (``array_api_compat.device``), whatever form of ``dev`` was passed
by the user (e.g. ``"cuda"`` for torch, ``None`` for array-api-strict)."""

from __future__ import annotations

import array_api_compat
import numpy as onp

import parallelproj.operators as ppo
import parallelproj.pet_lors as ppl
import parallelproj.pet_scanners as pps

from .config import pytestmark
from .test_projector_inputs import _all_projectors, _block_projector


def _objects(xp, dev) -> dict:
    scanner = pps.DemoPETScannerGeometry(
        xp, dev, num_rings=4, num_sides=16, radius=180, symmetry_axis=2
    )
    lor_desc = ppl.RegularPolygonPETLORDescriptor(
        scanner, ppl.Michelogram(4, 3, span=1), radial_trim=51
    )
    block_desc = _block_projector(xp, dev).lor_descriptor
    a = xp.asarray(onp.ones((3, 2)), device=dev)
    objs = {
        "scanner module": scanner.modules[0],
        "scanner": scanner,
        "polygon LOR descriptor": lor_desc,
        "tabulated LOR descriptor": ppl.TabulatedSinogramLORDescriptor.from_lor_descriptor(
            lor_desc
        ),
        "block scanner": block_desc.scanner,
        "block LOR descriptor": block_desc,
        "axial compression": ppl.SinogramAxialCompressionOperator(lor_desc, target_span=3),
        "segment selection": ppl.SinogramSegmentSelectionOperator(lor_desc, [0]),
        "mashing": ppl.SinogramMashingOperator(lor_desc, transaxial_factor=2),
        "sinogram resolution": ppl.SinogramResolutionOperator(lor_desc),
        "matrix": ppo.MatrixOperator(a),
        "elementwise": ppo.ElementwiseMultiplicationOperator(a),
    }
    objs.update(_all_projectors(xp, dev))
    return objs


def test_dev_is_device_object(xp, dev) -> None:
    expected = array_api_compat.device(xp.zeros(1, device=dev))
    for name, obj in _objects(xp, dev).items():
        # the device object itself (not a string such as "cuda"), usable as device=
        assert obj.dev == expected, name
        assert array_api_compat.device(xp.zeros(1, device=obj.dev)) == expected, name
        # objects that expose their namespace: xp and dev together create arrays
        # on the object's device
        if hasattr(obj, "xp"):
            z = obj.xp.zeros(1, device=obj.dev)
            assert array_api_compat.device(z) == expected, name
