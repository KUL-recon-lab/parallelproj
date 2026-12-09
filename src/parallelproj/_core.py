"""Import of the compiled projector backend ``parallelproj_core``.

``parallelproj`` itself is pure Python.  The backend comes from libparallelproj,
either as the conda-forge package ``parallelproj-core`` or as one of the pip
wheels ``parallelproj-core`` (CPU), ``parallelproj-core-cuda12`` and
``parallelproj-core-cuda13``, which all install the same module.  This module
turns a missing backend into an error message that says how to install it, and
warns if more than one of the pip wheels is installed.
"""

from __future__ import annotations

import warnings
from importlib import metadata
from types import ModuleType

#: pip distributions that provide the module ``parallelproj_core``
BACKEND_DISTRIBUTIONS = (
    "parallelproj-core",
    "parallelproj-core-cuda12",
    "parallelproj-core-cuda13",
)

INSTALL_HELP = """\
parallelproj needs {missing}, which is not installed.
Install parallelproj with its dependencies:

  conda install -c conda-forge parallelproj   # strongly recommended: picks the CPU or CUDA build automatically
or, if conda is not available (e.g. on Google Colab):
  pip install "parallelproj[cpu]"             # CPU
  pip install "parallelproj[cuda12]"          # NVIDIA GPU with a CUDA 12 driver (Linux x86_64)
  pip install "parallelproj[cuda13]"          # NVIDIA GPU with a CUDA 13 driver (>= 580, Linux x86_64)

See https://parallelproj.readthedocs.io/en/stable/installation.html"""


def install_error(missing: str) -> ImportError:
    """ImportError for a missing dependency, with the install instructions."""
    return ImportError(INSTALL_HELP.format(missing=missing))


def installed_backend_distributions() -> list[str]:
    """Names of the installed distributions of ``BACKEND_DISTRIBUTIONS``."""
    found = []
    for name in BACKEND_DISTRIBUTIONS:
        try:
            metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        found.append(name)
    return found


def import_parallelproj_core() -> ModuleType:
    """Import ``parallelproj_core``; ImportError with install instructions if it is missing."""
    try:
        import parallelproj_core
    except ModuleNotFoundError as err:
        if err.name != "parallelproj_core":  # missing dependency of the backend itself
            raise
        raise install_error("its compiled projector backend, the module parallelproj_core") from None

    found = installed_backend_distributions()
    if len(found) > 1:
        warnings.warn(
            f"more than one projector backend is installed ({', '.join(found)}). They "
            "install the same module parallelproj_core and overwrite each other's files, "
            "so which one is used depends on the installation order. Keep only one, e.g. "
            f"pip uninstall {' '.join(found)}, then install the one you need "
            f"(parallelproj_core.cuda_enabled = {parallelproj_core.cuda_enabled}).",
            RuntimeWarning,
            stacklevel=3,
        )
    return parallelproj_core
