:tocdepth: 2

Input / output ``parallelproj.io``
----------------------------------

Reading data written by other software.  :mod:`parallelproj.io.interfile`
reads (and writes) STIR Interfile images (``.hv``) -- e.g. the images of the
PETRIC challenge data sets.  Images are returned in parallelproj's axis order
``(x, y, z)`` (STIR stores ``[z][y][x]``); see the module documentation for
the conventions.

.. automodule:: parallelproj.io.interfile
