"""Google Colab support for the gallery examples (used by docs/conf.py and
scripts/make_colab_notebooks.py).

- every example notebook starts with a setup cell (``setup_cell``): it installs
  parallelproj with pip -- ``parallelproj[cuda12]`` on an NVIDIA GPU runtime,
  ``parallelproj[cpu]`` otherwise -- in the version the notebook belongs to, and
  downloads the files the examples of its section need (e.g. ``*_utils.py``) from
  the same git ref;
- CI (.github/workflows/colab_notebooks.yml) converts the examples to notebooks and
  publishes them to the branch ``colab-notebooks``, from where Colab opens them;
- every example page of the docs links to its notebook (``colab_url``, "Open in
  Colab" badge); the downloadable notebooks of the docs have the same setup cell.

Which version (``notebook_target``) follows from ``[project].version`` in
pyproject.toml, so the docs, the downloadable notebooks and the Colab notebooks
always agree:

- release version (X.Y.Z, X.Y.ZrcN, ...; a release tag; Read the Docs "stable" /
  "vX.Y.Z"): notebooks in ``vX.Y.Z/``, files from tag ``vX.Y.Z``,
  ``parallelproj==X.Y.Z`` from PyPI (from the tag on GitHub if that version is not
  on PyPI);
- dev version X.Y.Z.devN (main; Read the Docs "latest"): notebooks in ``main/``,
  files and parallelproj itself from the main branch on GitHub (pure Python, so
  pip installs it from git), i.e. exactly the code of the "latest" docs.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO = "KUL-recon-lab/parallelproj"
NOTEBOOK_BRANCH = "colab-notebooks"
PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
EXAMPLES = Path(__file__).resolve().parent / "examples"

#: files (paths in the repository) that the examples of a section need besides
#: parallelproj, in addition to the helper modules ``docs/examples/<section>/*_utils.py``
SECTION_FILES = {
    "07_real_data": ["scripts/download_petric_data.py"],
}

#: extra setup code of a section (runs after the downloads)
SECTION_SETUP = {
    # the default data set of the PETRIC examples (a few hundred MB)
    "07_real_data": """\
if not os.path.exists("data/Siemens_mMR_NEMA_IQ/prompts.hs"):
    print("downloading the PETRIC data set Siemens_mMR_NEMA_IQ (PETRIC 1) ...")
    subprocess.run([sys.executable, "download_petric_data.py", "Siemens_mMR_NEMA_IQ",
                    "--version", "1", "--outdir", "data"], check=True)
""",
}


def project_version() -> str:
    return tomllib.loads(PYPROJECT.read_text())["project"]["version"]


def notebook_target(version: str | None = None) -> tuple[str, str | None]:
    """(git ref, pinned version) of the notebooks for a parallelproj version
    (default: pyproject.toml): ("vX.Y.Z", "X.Y.Z") for a release, ("main", None)
    for a dev version"""
    version = version or project_version()
    if ".dev" in version:
        return "main", None
    return f"v{version}", version


def colab_url(ref: str, notebook: str) -> str:
    """Colab URL of a published notebook; notebook: path relative to the examples
    folder, e.g. "03_algorithms/00_run_mlem_osem.ipynb\""""
    return f"https://colab.research.google.com/github/{REPO}/blob/{NOTEBOOK_BRANCH}/{ref}/{notebook}"


def section_files(section: str | None) -> list[str]:
    """repository paths of the files the examples of a section need"""
    if section is None:
        return []
    files = [f"docs/examples/{section}/{p.name}" for p in sorted((EXAMPLES / section).glob("*_utils.py"))]
    return files + SECTION_FILES.get(section, [])


def setup_cell(ref: str, version: str | None = None, section: str | None = None) -> str:
    """source of the first notebook cell

    ref: git ref the files (and, without version, parallelproj) come from
    version: install parallelproj==version from PyPI (release notebooks); None:
        install parallelproj from the git ref (dev notebooks, main)
    section: examples section (e.g. "07_real_data"), for the files its examples need
    """
    git = f"git+https://github.com/{REPO}@{ref}"
    files = section_files(section)
    lines = [
        f'''\
# Setup, e.g. on Google Colab (Runtime -> Change runtime type -> GPU to run on a GPU):
# installs parallelproj with pip - "parallelproj[cuda12]" if an NVIDIA GPU is available,
# otherwise "parallelproj[cpu]" - in the version of this notebook{", and downloads the files the example needs" if files else ""}.
# Other installation options (conda-forge, pip): https://parallelproj.readthedocs.io
import os, shutil, subprocess, sys, urllib.request

VERSION = {version!r}  # parallelproj version of this notebook (None: from {ref} on GitHub)
GIT = {git!r}


def installed():  # (parallelproj version, parallelproj_core.cuda_enabled), without importing here
    r = subprocess.run([sys.executable, "-c", "import parallelproj as p, parallelproj_core as c; "
                        "print(p.__version__, c.cuda_enabled)"], capture_output=True, text=True)
    return r.stdout.split() if r.returncode == 0 else None


gpu = shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
extra = "cuda12" if gpu else "cpu"
have = installed()
if have is None or (VERSION and have[0] != VERSION):
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    if not (VERSION and subprocess.run([*pip, f"parallelproj[{{extra}}]=={{VERSION}}"], capture_output=True).returncode == 0):
        if VERSION:
            print(f"NOTE: parallelproj {{VERSION}} is not available on PyPI (yet), installing it from GitHub")
        subprocess.run([*pip, f"parallelproj[{{extra}}] @ {{GIT}}"], check=True)'''
    ]
    if files:
        lines.append(f'''\
for f in {files!r}:
    if not os.path.exists(os.path.basename(f)):
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/{REPO}/{ref}/{{f}}", os.path.basename(f))''')
    if section in SECTION_SETUP:
        lines.append(SECTION_SETUP[section].rstrip("\n"))
    lines.append('''\
v, cuda = installed()
print(f"parallelproj {v}, CUDA backend {'enabled' if cuda in ('1', 'True') else 'disabled'} ({'GPU' if gpu else 'CPU'} runtime)")''')
    return "\n".join(lines) + "\n"


def example_section(path: str) -> str | None:
    """section of an example from a path like ".../07_real_data/00_petric_data.py\""""
    m = re.search(r"(\d{2}_[A-Za-z0-9_]+)[\\/][^\\/]+$", path)
    return m.group(1) if m else None
