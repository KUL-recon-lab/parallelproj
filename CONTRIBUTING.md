# Contributing to parallelproj

Thanks for your interest in improving parallelproj! Bug reports, feature
requests, documentation fixes and pull requests are all welcome.

By contributing, you agree that your contributions are licensed under the
project's [Apache-2.0](./LICENSE) license.

## Scope: what belongs in this repository

This repository is the **pure-Python front end**. The compiled C/CUDA Joseph
projection kernels live in the separate
[`libparallelproj`](https://github.com/KUL-recon-lab/libparallelproj) project and
are distributed as the `parallelproj-core` package on conda-forge.

- Pure-Python features (scanners, LOR/sinogram descriptors, operators,
  projectors' Python API, algorithms, examples, docs) go **here**.
- Changes to the C/CUDA projectors must be made in `libparallelproj` — editing
  this clone does **not** rebuild the backend.

## Development setup

We use [pixi](https://pixi.sh), which builds a fully reproducible environment
from the lock file. The local clone is registered as a path dependency, so
`import parallelproj` resolves to your working tree (no manual environment setup
or `PYTHONPATH` needed).

```bash
git clone https://github.com/KUL-recon-lab/parallelproj.git
cd parallelproj
```

Use `pixi shell` to drop into a terminal that has all dependencies (and the local
`parallelproj`) available, picking the environment that matches your hardware:

```bash
pixi shell -e test         # CPU (incl. pytest, array-api-strict, CPU pytorch)
pixi shell -e cuda12       # CUDA 12 stack (adds cupy and CUDA pytorch)
pixi shell -e cuda13       # CUDA 13 stack
```

(A plain `pixi shell` uses the minimal `default` environment, which has no test
dependencies.)

Inside that shell you can run scripts, tests or the examples directly (e.g.
`python <script>`, `ipython`, `pytest`). The environment is built automatically
on first use. Exit with `exit` or `Ctrl+D`.

Common tasks can also be run without an explicit shell via `pixi run`. Several
environments provide the same task, so the environment has to be named with `-e`
(a bare `pixi run test` stops with "the task 'test' is ambiguous"):

```bash
pixi run -e test test         # run the test suite (CPU)
pixi run -e cuda13 test       # the same incl. the GPU tests (or -e cuda12)
pixi run -e test test-cov     # tests with a coverage report
pixi run -e docs docs         # build the HTML documentation
pixi run -e docs docs-fast    # build docs without executing examples (fast prose/structure check)
```

The test tasks also activate the repo-tracked git hooks (see below); you can
activate them explicitly with `pixi run setup-hooks`.

## Coding conventions

- **Array-API compatibility.** parallelproj is backend-agnostic: code must work
  across NumPy, `array_api_strict`, PyTorch and CuPy. Use the array namespace
  (`xp`) and `array_api_compat` helpers rather than NumPy-only operations
  (e.g. `xp.astype(a, ...)` / `xp.mean(a, ...)` instead of `a.astype(...)` /
  `a.mean()`). The test suite parametrizes over `(xp, dev)` to enforce this.
- **`from __future__ import annotations`** at the top of every module.
- **Docstrings** are NumPy-style (rendered by Sphinx + napoleon). Public
  classes/functions should be documented so they appear correctly in the API
  reference.
- **Formatting** follows `black`; keep type hints where practical.

## Tests

- Run with `pixi run -e test test` (or `-e cuda13` / `-e cuda12` on a GPU
  machine). GPU-only paths self-skip when no CUDA device is
  present.
- New code should come with tests in `tests/`. Tests are parametrized over array
  backends and devices via `from .config import pytestmark` — follow the
  existing modules for the pattern.
- The project aims to keep test coverage at ~100% (`pixi run -e test test-cov`, and
  Codecov enforces no decrease). Genuinely untestable or examples-only code is
  excluded from the coverage target (e.g. `parallelproj._examples_utils`, via
  `[tool.coverage.run] omit` in `pyproject.toml` and `ignore` in `codecov.yml`).

## Documentation and examples

- Update [`docs/changelog.rst`](./docs/changelog.rst) for any user-facing change.
- The example gallery lives in `docs/examples/` (sphinx-gallery). Files named
  `NN_run_*.py` are **executed** when the docs are built (including on Read the
  Docs); other example files are rendered but not executed. Shared example
  helpers are imported from `parallelproj._examples_utils` (shipped inside the
  package) — no `PYTHONPATH` or separate download is needed.
- Build locally with `pixi run -e docs docs`, or `pixi run -e docs docs-fast` for a quick
  prose/structure check (it uses `-W --keep-going` to mirror Read the Docs
  strictness).

## Git hooks

The repository tracks its hooks in `.githooks/` (currently a pre-push
version/tag consistency check). They are activated automatically by the test
tasks (`pixi run -e test test`), or explicitly via `pixi run setup-hooks`.

## Pull request workflow

1. Create a topic branch and keep the PR focused on a single change.
2. Add or update tests, and make sure `pixi run -e test test` passes and coverage holds.
3. Make sure `pixi run -e docs docs-fast` builds cleanly.
4. Update `docs/changelog.rst`.
5. Open a pull request describing the change and its motivation. CI runs the
   test suite and uploads coverage.

## Releases (maintainers)

Releases are tag-driven. `main` is protected, so version changes go through pull
requests:

1. Open a pull request that sets `[project].version` in `pyproject.toml` to the release
   version (e.g. `3.0.0`) and finalizes `docs/changelog.rst`; merge it.
2. On the up-to-date `main`, tag the release:

   ```bash
   pixi run release-dry-run   # validate version, print what would happen
   pixi run release           # tag HEAD, push the tag (refuses if the tag already exists)
   ```

3. **Right away**, open and merge a pull request that sets `[project].version` to the
   next dev version, `X.(Y+1).0.dev0` (e.g. `3.1.0.dev0`; `release.py` prints it). Until
   then the "latest" docs and their Colab links of `main` present themselves as the
   release. (The Colab notebooks of the release are safe either way: pushes to `main`
   only ever write `main/`.)

A release reaches users through two channels:

- **PyPI** (automatic): the tag starts `.github/workflows/pypi.yml`, which builds the
  wheel and sdist, tests them with `pip install "parallelproj[cpu]"` in a fresh venv,
  and uploads them to PyPI (trusted publishing, no API tokens) and to TestPyPI. Dev
  versions (`X.Y.Z.devN`) only go to TestPyPI. A version on PyPI cannot be replaced, only
  yanked: a broken release needs a new patch release. To test the pipeline without a
  release, add the label `testpypi` to a pull request (from a branch of this
  repository), or run the workflow manually (Actions -> PyPI -> Run workflow, "Upload to
  TestPyPI"): it uploads `X.Y.Z.dev<run number>` to TestPyPI, and the summary of the run
  shows the pip command to install it (e.g. on Colab).
- **conda-forge**: the
  [parallelproj feedstock](https://github.com/conda-forge/parallelproj-feedstock) bot
  opens a version-bump PR after the release; check its dependency list against
  `[tool.pixi.package.run-dependencies]` before merging it.

The pip extras `[cpu]`, `[cuda12]`, `[cuda13]` in `[project.optional-dependencies]` list
the same runtime dependencies as `[tool.pixi.package.run-dependencies]`
(`tests/test_packaging.py` checks this): change both together.

The "Colab notebooks" workflow publishes the notebooks to the `colab-notebooks` branch.
The folder follows from what triggered the run: a release tag `vX.Y.Z` writes `vX.Y.Z/`
(installing `parallelproj==X.Y.Z`; the tag must match `[project].version`), a push to
`main` always writes `main/` (installing parallelproj from `main`). For a pull
request that changes the examples or the Colab setup, it publishes them to `pr-<number>/`,
installing parallelproj from the pull-request branch; the Colab links are in the summary
of the workflow run. When the pull request is closed or merged, the "Colab notebooks
cleanup" workflow removes `pr-<number>/` again.

### One-time PyPI setup (repository admins)

1. GitHub -> Settings -> Environments: create `pypi` (deployments restricted to tags
   `v*`) and `testpypi` (no restriction; manual TestPyPI runs start from `main`).
2. On [pypi.org](https://pypi.org/manage/account/publishing/) and
   [test.pypi.org](https://test.pypi.org/manage/account/publishing/), add a (pending)
   trusted publisher for the project `parallelproj`: owner `KUL-recon-lab`, repository
   `parallelproj`, workflow `pypi.yml`, environment `pypi` / `testpypi`.

## Reporting issues

Please use the GitHub issue tracker for bug reports and feature requests. For
bugs, include a minimal reproduction, the parallelproj and `parallelproj-core`
versions, the array backend/device, and the full error message where relevant.
