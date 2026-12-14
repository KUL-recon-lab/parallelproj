:tocdepth: 2

Array helpers ``parallelproj``
------------------------------

The top-level namespace: the array type used in the type hints of the API and
two helpers for arrays of any backend (NumPy, CuPy, PyTorch, ...).

.. code-block:: python

   from parallelproj import Array, empty_cuda_cache, to_numpy_array

.. autoclass:: parallelproj.Array

.. autofunction:: parallelproj.to_numpy_array

.. autofunction:: parallelproj.empty_cuda_cache
