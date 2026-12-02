"""Reading (and writing) data files of other software.

- :mod:`parallelproj.io.interfile`: STIR Interfile images (``.hv``) and, in
  a later version, projection data (``.hs``).
"""

from . import interfile

__all__ = ["interfile"]
