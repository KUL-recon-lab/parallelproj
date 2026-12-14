"""Import of the compiled projector backend ``parallelproj_core``.

``parallelproj`` itself is pure Python.  The backend comes from libparallelproj,
either as the conda-forge package ``parallelproj-core`` or as one of the pip
wheels ``parallelproj-core`` (CPU), ``parallelproj-core-cuda12`` and
``parallelproj-core-cuda13``, which all install the same module.  This module
turns a missing backend into an error message that says how to install it,
checks its version and warns if more than one of the pip wheels is installed.
``import parallelproj`` runs this check (:func:`import_parallelproj_core`).
"""

from __future__ import annotations

import warnings
from importlib import metadata
from types import ModuleType

#: supported versions of the backend, as in the pip extras of pyproject.toml
#: (tests/test_packaging.py checks that they agree)
BACKEND_REQUIREMENT = ">=3.0,<4"
BACKEND_MAJOR = 3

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


def backend_version_error(found: str) -> ImportError:
    """ImportError for an installed backend of an unsupported version."""
    return ImportError(
        f"parallelproj needs its compiled projector backend parallelproj_core "
        f"{BACKEND_REQUIREMENT}, but version {found} is installed.  Update it:\n\n"
        "  conda install -c conda-forge parallelproj   # conda: updates parallelproj-core too\n"
        "or with pip (the extra you installed):\n"
        '  pip install -U "parallelproj[cpu]"          # or [cuda12] / [cuda13]\n\n'
        "See https://parallelproj.readthedocs.io/en/stable/installation.html"
    )


def check_backend_version(core: ModuleType) -> None:
    """Raise :func:`backend_version_error` unless ``core`` is version 3.x."""
    found = str(getattr(core, "__version__", "unknown"))
    major = getattr(core, "version_major", None)
    if major is None:  # fall back to parsing __version__
        try:
            major = int(found.split(".")[0])
        except ValueError:
            major = None
    if major != BACKEND_MAJOR:
        raise backend_version_error(found)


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

    check_backend_version(parallelproj_core)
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
