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
    """'numpy>=1.23' -> ('numpy', '>=1.23')"""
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
