Installation
============

``parallelproj`` is a **pure Python** package for PET image reconstruction.
It relies on two lower-level dependencies:

- `libparallelproj <https://libparallelproj.readthedocs.io>`_ -- a compiled C++/CUDA library providing the core projector implementations
- `parallelproj-core <https://libparallelproj.readthedocs.io>`_ -- a minimal Python interface to ``libparallelproj``

Both are installed automatically with ``parallelproj`` (from conda-forge, or
from PyPI with pip) and are documented at
`libparallelproj.readthedocs.io <https://libparallelproj.readthedocs.io>`_.

**Requirements:** Python ≥ 3.12 on Linux, macOS or Windows.  CUDA builds of
the backend are available for NVIDIA GPUs on Linux and Windows.  Nothing needs
to be compiled.

Recommended: conda-forge
^^^^^^^^^^^^^^^^^^^^^^^^

We recommend installing ``parallelproj`` from **conda-forge** into a dedicated
environment.  conda-forge automatically picks the right build of the backend:
the CUDA build if your system has an NVIDIA GPU driver, the CPU build
otherwise.  (``parallelproj`` and its backend are also on PyPI, but only as a
backup for environments without conda such as Google Colab, see
:ref:`installation-pip`.)  If you don't have ``conda`` yet, install
`Miniforge <https://github.com/conda-forge/miniforge>`_ (a minimal conda
installer configured for conda-forge).

.. code-block:: console

   $ conda create -n parallelproj -c conda-forge parallelproj
   $ conda activate parallelproj

To use ``parallelproj`` with **PyTorch** or **CuPy** (e.g. to run on the GPU),
add them to the environment:

.. code-block:: console

   $ conda install -n parallelproj -c conda-forge pytorch
   $ conda install -n parallelproj -c conda-forge cupy  # NVIDIA GPUs (Linux, Windows) only

**A specific CUDA version.**  To pin the CUDA version of the backend (e.g. to
match an older driver), add ``cuda-version``:

.. code-block:: console

   $ conda create -n parallelproj -c conda-forge parallelproj cuda-version=12.9

**CPU only.**  To install the CPU build of the backend even on a machine with a
GPU:

.. code-block:: console

   $ conda create -n parallelproj -c conda-forge parallelproj "libparallelproj=*=cpu*"

.. _installation-pip:

Backup: pip (e.g. Google Colab)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. important::
    We **strongly recommend conda-forge** (see above).  The PyPI packages are a
    backup for environments without conda, mainly
    `Google Colab <https://colab.research.google.com>`_: the pip wheels of the
    backend cover fewer platforms than the conda-forge builds (no macOS on
    Intel, CUDA only on Linux x86_64), and pip does not choose the CPU or CUDA
    build for you.  On Intel Macs, ``pip install "parallelproj[cpu]"`` tries to
    build ``parallelproj-core`` from its source distribution (which needs a C++
    compiler and CMake); use conda-forge there.

``parallelproj`` and its compiled backend (the ``parallelproj-core*`` wheels of
`libparallelproj <https://libparallelproj.readthedocs.io>`_) are also on PyPI.
Install ``parallelproj`` with **one** of the following extras, which select the
backend:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - command
     - backend
   * - ``pip install "parallelproj[cpu]"``
     - CPU (Linux x86_64 / aarch64, macOS arm64, Windows)
   * - ``pip install "parallelproj[cuda12]"``
     - NVIDIA GPU, any CUDA 12 driver (Linux x86_64), e.g. Google Colab
   * - ``pip install "parallelproj[cuda13]"``
     - NVIDIA GPU, CUDA 13 driver (>= 580, Linux x86_64)

The CUDA wheels bring the CUDA runtime with them; only the NVIDIA driver is
needed.  Install only one of the three extras: their backends provide the same
module ``parallelproj_core`` and overwrite each other (``parallelproj`` warns if
more than one is installed).  A plain ``pip install parallelproj`` without an
extra installs no backend, and ``import parallelproj`` then explains what to
install.

To use the GPU from Python, also install `CuPy <https://cupy.dev>`_ or
`PyTorch <https://pytorch.org>`_ with CUDA support (both are preinstalled on
Colab's GPU runtimes), for the CUDA major version of your extra:
``pip install cupy-cuda12x`` with ``[cuda12]``, ``pip install cupy-cuda13x``
with ``[cuda13]``.

On **Google Colab**, choose *Runtime -> Change runtime type -> GPU* and run

.. code-block:: text

   !pip install "parallelproj[cuda12]"

.. code-block:: python

   import parallelproj_core
   print(parallelproj_core.cuda_enabled)  # 1 on a GPU runtime

Every example of the :doc:`gallery <auto_examples/index>` has an *Open in
Colab* button that opens it as a notebook with this setup.

Verifying the installation
^^^^^^^^^^^^^^^^^^^^^^^^^^

First check that the backend imports and report whether it was compiled with CUDA support:

.. code-block:: python

   import parallelproj
   print(parallelproj.__version__)  # print version of parallelproj python package

   import parallelproj_core
   print(parallelproj_core.__version__)  # print version of compiled projector backend core library
   print(parallelproj_core.cuda_enabled)  # 1 = CUDA enabled, 0 = CPU only

Then confirm that the full stack works end to end by building a small projector
and running a forward and back projection (the minimal example of the
:doc:`quickstart`):

.. literalinclude:: quickstart_minimal.py
    :language: python
