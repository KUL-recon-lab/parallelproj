from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("parallelproj")
except PackageNotFoundError:
    __version__ = "unknown"


try:
    from ._backend import Array, empty_cuda_cache, to_numpy_array
except ModuleNotFoundError as _err:
    # e.g. ``pip install parallelproj`` without an extra such as [cpu]
    if _err.name not in ("numpy", "array_api_compat"):
        raise
    from ._core import install_error

    raise install_error(f"the Python package {_err.name}") from None

# import the compiled backend right away: a missing backend or one of an
# unsupported version raises an ImportError that says how to fix it (and more
# than one installed pip backend warns), instead of failing later in the
# projectors.  Importing it takes only a few ms.
from ._core import import_parallelproj_core as _import_parallelproj_core

_import_parallelproj_core()
del _import_parallelproj_core

#: Human-readable citation. ``import parallelproj`` stays silent; if you use
#: parallelproj in your research, please cite this paper (see also ``__bibtex__``).
__citation__ = (
    "Schramm G, Thielemans K. PARALLELPROJ - an open-source framework for fast "
    "calculation of projections in tomography. Frontiers in Nuclear Medicine, "
    "3 (2023). doi:10.3389/fnume.2023.1324562"
)

#: BibTeX entry for parallelproj (see ``__citation__`` for the plain-text form).
__bibtex__ = """@article{Schramm2023,
  author  = {Schramm, Georg and Thielemans, Kris},
  title   = {PARALLELPROJ---an open-source framework for fast calculation of projections in tomography},
  journal = {Frontiers in Nuclear Medicine},
  year    = {2023},
  volume  = {3},
  doi     = {10.3389/fnume.2023.1324562}
}"""

__all__ = [
    "__version__",
    "__citation__",
    "__bibtex__",
    "Array",
    "empty_cuda_cache",
    "to_numpy_array",
]
