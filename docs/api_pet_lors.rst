:tocdepth: 2

PET LOR / sinogram descriptors ``parallelproj.pet_lors``
--------------------------------------------------------

A LOR / sinogram descriptor maps detector lines of response to sinogram bins and
is the link between a scanner geometry and a projector (see :doc:`quickstart`).
For cylindrical scanners use :class:`.RegularPolygonPETLORDescriptor` together
with a :class:`.Michelogram` (the axial plane layout); for modular block / panel
scanners use :class:`.EqualBlockPETLORDescriptor`.
For sinograms whose LORs are given as tables -- e.g. data preprocessed by other
software, with mashed views, arbitrary axial compression or detectors in blocks --
use :class:`.TabulatedSinogramLORDescriptor` (transaxial endpoints per view and
radial bin, axial endpoints per plane, in mm); it works with the same projector.
:class:`.SinogramSpatialAxisOrder` controls the ordering of the sinogram axes;
the fastest order for projections is ``VRP`` (planes innermost) with the scanner
axis as the last image axis (``benchmarks/05_sinogram_order_petric_scanners.py``).

.. automodule:: parallelproj.pet_lors
