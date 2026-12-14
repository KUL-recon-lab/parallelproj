"""Packaging: the pip extras and the import of the compiled backend."""

from __future__ import annotations

import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

import parallelproj._core as core

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _split(requirement: str) -> tuple[str, str]:
    """'numpy>=1.26' -> ('numpy', '>=1.26')"""
    m = re.fullmatch(r"([A-Za-z0-9_.\-]+)\s*(.*)", requirement.strip())
    assert m, requirement
    return m.group(1).lower(), m.group(2).replace(" ", "")


@pytest.mark.skipif(not PYPROJECT.exists(), reason="needs the source tree")
def test_extras_match_pixi_run_dependencies():
    """every pip extra = backend wheel + the run-dependencies of the conda package"""
    project = tomllib.loads(PYPROJECT.read_text())
    conda = {
        k.lower(): ("" if v == "*" else v.replace(" ", ""))
        for k, v in project["tool"]["pixi"]["package"]["run-dependencies"].items()
    }
    core_min = conda.pop("parallelproj-core")
    extras = project["project"]["optional-dependencies"]
    assert project["project"]["dependencies"] == []
    assert set(extras) == {"cpu", "cuda12", "cuda13"}

    for extra, requirements in extras.items():
        reqs = dict(_split(r) for r in requirements)
        backend = "parallelproj-core" if extra == "cpu" else f"parallelproj-core-{extra}"
        assert backend in reqs, extra
        # same lower bound of the backend as the conda package
        assert reqs.pop(backend).split(",")[0] == core_min, extra
        assert reqs == conda, extra


def test_missing_backend_gives_install_instructions(monkeypatch):
    monkeypatch.setitem(sys.modules, "parallelproj_core", None)  # "not installed"
    with pytest.raises(ImportError, match=r'pip install "parallelproj\[cuda12\]"'):
        core.import_parallelproj_core()


def test_warning_for_several_backend_wheels(monkeypatch):
    def distribution(name):
        if name in ("parallelproj-core", "parallelproj-core-cuda12"):
            return object()
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(core.metadata, "distribution", distribution)
    assert core.installed_backend_distributions() == [
        "parallelproj-core",
        "parallelproj-core-cuda12",
    ]
    with pytest.warns(RuntimeWarning, match="more than one projector backend"):
        core.import_parallelproj_core()


def test_missing_dependency_of_backend_is_reraised(monkeypatch):
    """a missing dependency *of* parallelproj_core is not reported as a missing backend"""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "parallelproj_core":
            raise ModuleNotFoundError("No module named 'some_dependency'", name="some_dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ModuleNotFoundError, match="some_dependency"):
        core.import_parallelproj_core()


@pytest.mark.parametrize(
    "missing, error, match",
    [
        ("numpy", ImportError, r'(?s)needs the Python package numpy.*pip install "parallelproj\[cpu\]"'),
        ("parallelproj._backend", ModuleNotFoundError, r"parallelproj\._backend"),
    ],
)
def test_import_parallelproj_without_dependencies(monkeypatch, missing, error, match):
    """``pip install parallelproj`` without an extra: import explains what to install
    (only for missing numpy / array-api-compat, other errors are re-raised)"""
    import importlib

    import parallelproj

    try:
        with monkeypatch.context() as m:
            m.delitem(sys.modules, "parallelproj._backend")
            m.setitem(sys.modules, missing, None)  # "not installed"
            with pytest.raises(error, match=match):
                importlib.reload(parallelproj)
    finally:
        importlib.reload(parallelproj)  # restore the package


@pytest.mark.skipif(not PYPROJECT.exists(), reason="needs the source tree")
def test_backend_requirement_matches_extras():
    """the version range checked at import = the one of the pip extras"""
    extras = tomllib.loads(PYPROJECT.read_text())["project"]["optional-dependencies"]
    for extra, requirements in extras.items():
        reqs = dict(_split(r) for r in requirements)
        backend = "parallelproj-core" if extra == "cpu" else f"parallelproj-core-{extra}"
        assert reqs[backend] == core.BACKEND_REQUIREMENT, extra
    assert core.BACKEND_REQUIREMENT.startswith(f">={core.BACKEND_MAJOR}.0,<")


@pytest.mark.parametrize(
    "attrs, ok",
    [
        ({"__version__": "3.1.0", "version_major": 3}, True),
        ({"__version__": "3.0.0"}, True),  # no version_major: parse __version__
        ({"__version__": "2.1.0", "version_major": 2}, False),
        ({"__version__": "2.0.3"}, False),
        ({"__version__": "4.0.0", "version_major": 4}, False),
        ({}, False),  # no version information at all (very old backend)
    ],
)
def test_backend_version_check(attrs, ok):
    import types

    fake = types.SimpleNamespace(**attrs)
    if ok:
        core.check_backend_version(fake)
    else:
        with pytest.raises(ImportError, match=r"(?s)parallelproj_core >=3\.0,<4.*pip install -U"):
            core.check_backend_version(fake)


def _reload_parallelproj_with(monkeypatch, core_module):
    """reload parallelproj with ``sys.modules["parallelproj_core"] = core_module``"""
    import importlib

    import parallelproj

    try:
        with monkeypatch.context() as m:
            m.setitem(sys.modules, "parallelproj_core", core_module)
            importlib.reload(parallelproj)
    finally:
        importlib.reload(parallelproj)  # restore the package


def test_import_parallelproj_without_backend(monkeypatch):
    """``import parallelproj`` itself (not only the projectors) needs the backend"""
    with pytest.raises(ImportError, match=r"(?s)compiled projector backend.*pip install"):
        _reload_parallelproj_with(monkeypatch, None)  # "not installed"


def test_import_parallelproj_with_old_backend(monkeypatch):
    import types

    old = types.SimpleNamespace(__version__="2.1.0", version_major=2)
    with pytest.raises(ImportError, match="version 2.1.0 is installed"):
        _reload_parallelproj_with(monkeypatch, old)
