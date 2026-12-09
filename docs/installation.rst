Installation
============

``parallelproj`` is a **pure Python** package for PET image reconstruction.
It relies on two lower-level dependencies:

- `libparallelproj <https://libparallelproj.readthedocs.io>`_ -- a compiled C++/CUDA library providing the core projector implementations
- `parallelproj-core <https://libparallelproj.readthedocs.io>`_ -- a minimal Python interface to ``libparallelproj``

Both ``libparallelproj`` and ``parallelproj-core`` are available on **conda-forge** and are documented at `libparallelproj.readthedocs.io <https://libparallelproj.readthedocs.io>`_.

.. note::
    We strongly recommend installing ``parallelproj`` from **conda-forge**, which automatically pulls in the correct pre-compiled ``libparallelproj`` variant (CPU or CUDA) for your system.

**Requirements**

- **Python ≥ 3.12**.
- A platform for which ``libparallelproj`` is built on conda-forge (Linux, macOS and Windows; CUDA builds are available on the platforms supported by the feedstock). conda-forge selects the right build automatically; you do not need to compile anything yourself.

.. note::
    ``parallelproj`` can also be installed with ``pip`` (from version 3.0), see
    :ref:`installation-pip` -- e.g. on Google Colab or other systems without conda.

.. tip::

   You can get **miniforge** (a minimal conda installer configured for conda-forge) `here <https://github.com/conda-forge/miniforge>`_.
   Alternatively, `pixi <https://pixi.sh>`_ is a modern, cross-platform package manager built on conda-forge that handles environments automatically.
   We recommend installing into a **dedicated virtual environment** regardless of the tool you choose.

Default install (auto CUDA detection)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following commands create a new environment and install the package along with all required compiled libraries.

.. tab-set::

    .. tab-item:: mamba

        .. code-block:: console

           $ mamba create -n parallelproj -c conda-forge parallelproj

    .. tab-item:: conda

        .. code-block:: console

           $ conda create -n parallelproj -c conda-forge parallelproj

    .. tab-item:: pixi

        Run the following from your project directory.  ``pixi`` ties the
        environment to the directory rather than a global name.

        .. code-block:: console

           $ pixi init -c conda-forge
           $ pixi add parallelproj

After creation, activate the environment:

.. tab-set::

    .. tab-item:: mamba

        .. code-block:: console

           $ mamba activate parallelproj

    .. tab-item:: conda

        .. code-block:: console

           $ conda activate parallelproj

    .. tab-item:: pixi

        .. code-block:: console

           $ pixi shell

.. tip::

   To use ``parallelproj`` with **PyTorch** or **CuPy**, add them as extra dependencies:

   .. tab-set::

       .. tab-item:: mamba

           .. code-block:: console

              $ mamba create -n parallelproj -c conda-forge parallelproj pytorch

           .. code-block:: console

              $ mamba create -n parallelproj -c conda-forge parallelproj cupy

       .. tab-item:: pixi

           .. code-block:: console

              $ pixi add pytorch

           .. code-block:: console

              $ pixi add cupy

Force a specific CUDA build
^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you need a particular CUDA toolkit version of ``libparallelproj``, you can pin it explicitly when creating the environment.
Replace ``cuda129`` below with the CUDA version matching your system (e.g. ``cuda129``, ``cuda13``).

.. tab-set::

    .. tab-item:: mamba

        .. code-block:: console

           $ mamba create -n parallelproj-cuda129 -c conda-forge cuda-version=12.9 parallelproj

    .. tab-item:: conda

        .. code-block:: console

           $ conda create -n parallelproj-cuda129 -c conda-forge cuda-version=12.9 parallelproj

    .. tab-item:: pixi

        .. code-block:: console

           $ pixi add 'cuda-version=12.9' parallelproj

Force a CPU-only build
^^^^^^^^^^^^^^^^^^^^^^

To explicitly install the CPU-only variant of ``libparallelproj`` (e.g. on a machine without a GPU):

.. tab-set::

    .. tab-item:: mamba

        .. code-block:: console

           $ mamba create -n parallelproj-cpu -c conda-forge parallelproj "libparallelproj=*=cpu*"

    .. tab-item:: conda

        .. code-block:: console

           $ conda create -n parallelproj-cpu -c conda-forge parallelproj "libparallelproj=*=cpu*"

    .. tab-item:: pixi

        .. code-block:: console

           $ pixi add 'libparallelproj=*=cpu*' parallelproj

.. _installation-pip:

Installing with pip
^^^^^^^^^^^^^^^^^^^

conda-forge is the recommended route.  Where conda is not available (e.g. on
`Google Colab <https://colab.research.google.com>`_), install ``parallelproj``
from PyPI with **one** of the following extras, which select the compiled
backend (the ``parallelproj-core*`` wheels of
`libparallelproj <https://libparallelproj.readthedocs.io>`_):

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
Colab's GPU runtimes), e.g. ``pip install cupy-cuda12x``.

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
and running a forward and back projection (the same minimal example as the
:doc:`quickstart`).
