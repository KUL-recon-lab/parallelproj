:tocdepth: 2

Input / output ``parallelproj.io``
----------------------------------

Reading data written by other software.  :mod:`parallelproj.io.interfile`
reads (and writes) STIR Interfile images (``.hv``) and reads STIR projection
data (``.hs``) of cylindrical and block-cylindrical (``BlocksOnCylindrical``)
scanners -- e.g. the PETRIC challenge data sets.
Images are returned in parallelproj's axis order ``(x, y, z)`` (STIR stores
``[z][y][x]``); projection data as a :class:`.TabulatedSinogramLORDescriptor`
(LORs in mm, computed with STIR's formulas from the header), the TOF
parameters and the data in the ``VRP`` layout (TOF last), ready for
:class:`.RegularPolygonPETProjector` with the image origin
:attr:`.ImageGeometry.gantry_origin`.  See the module documentation for the
conventions.

.. automodule:: parallelproj.io.interfile
