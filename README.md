[![conda-forge version](https://img.shields.io/conda/vn/conda-forge/parallelproj.svg)](https://anaconda.org/conda-forge/parallelproj)
[![PyPI version](https://img.shields.io/pypi/v/parallelproj.svg)](https://pypi.org/project/parallelproj/)
[![documentation](https://readthedocs.org/projects/parallelproj/badge/?version=stable)](https://parallelproj.readthedocs.io/en/stable/)
[![license: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/KUL-recon-lab/parallelproj/blob/main/LICENSE)
[![codecov](https://codecov.io/gh/KUL-recon-lab/parallelproj/graph/badge.svg)](https://codecov.io/gh/KUL-recon-lab/parallelproj)

<p align="center">
<img src="https://raw.githubusercontent.com/KUL-recon-lab/parallelproj/main/docs/_static/parallelproj-logo.png" width="350">
</p>

**parallelproj - high-level python routines for tomographic reconstruction**


**parallelproj** provides simple and fast high-level python routines for tomographic reconstruction
that are [python array API](https://data-apis.org/array-api/latest/) 
compatible meaning that they can be used with a variety of python
array libraries (e.g. numpy, cupy, **pytorch**) and devices (CPU and CUDA GPUs).

<br/>

**If you are using parallelproj, we recommend to read and cite our publication** 
  - G. Schramm, K. Thielemans: "**PARALLELPROJ - An open-source framework for fast calculation of projections in tomography**", Front. Nucl. Med., Volume 3 - 2023, doi: 10.3389/fnume.2023.1324562, [link to paper](https://www.frontiersin.org/articles/10.3389/fnume.2023.1324562/abstract), [link to arxiv version](https://arxiv.org/abs/2212.12519)

<br/>

## Installation, Documentation & Examples (for users)

We **strongly recommend** installing `parallelproj` from **conda-forge**, which picks the CPU
or CUDA build of the compiled backend automatically:

```bash
conda create -n parallelproj -c conda-forge parallelproj
```

`parallelproj` and its backend are also on PyPI, as a backup for environments without conda
(mainly Google Colab); the extra selects the backend (CPU, or NVIDIA GPUs with a CUDA 12 / 13
driver):

```bash
pip install "parallelproj[cpu]"      # or "parallelproj[cuda12]", "parallelproj[cuda13]"
```

Full installation instructions, the API reference and the example gallery are in the
official documentation on Read the Docs: **https://parallelproj.readthedocs.io/en/stable/**

You can also run every example in your browser — nothing to install — with its
"Open in Colab" button in the
[example gallery](https://parallelproj.readthedocs.io/en/stable/auto_examples/index.html)
(Google Colab, CPU or GPU runtime),
or start from the minimal [quickstart example](https://github.com/KUL-recon-lab/parallelproj/blob/main/docs/quickstart_minimal.py).

<br/>

## Contributing & development

Contributions are welcome! Development uses [pixi](https://pixi.sh) (`pixi shell`,
`pixi run test`, `pixi run docs`). See **[CONTRIBUTING.md](https://github.com/KUL-recon-lab/parallelproj/blob/main/CONTRIBUTING.md)** for the
full development setup, coding conventions, testing/coverage and the pull-request
workflow.

> **Note:** this repository is the pure-Python front end. The compiled projection kernels
> live in the separate [`libparallelproj`](https://github.com/KUL-recon-lab/libparallelproj)
> project (distributed as `parallelproj-core` on conda-forge and PyPI), so changes to the C/CUDA
> Joseph projectors must be made there — editing this clone does not rebuild the backend.
