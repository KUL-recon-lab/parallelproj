"""Array-API-compatible linear operator abstractions and concrete implementations.

Provides the :class:`LinearOperator` abstract base class -- with forward and
adjoint application, norm estimation via power iteration, and an adjointness
test -- together with concrete operators: dense matrix multiplication,
element-wise multiplication, Gaussian filtering, forward finite differences,
operator composition, and vertical stacking.  All implementations dispatch
correctly across NumPy, CuPy, and PyTorch.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import ModuleType
import abc
import itertools

import numpy as np
import array_api_compat

# GaussianFilterOperator filters GPU arrays (CuPy / PyTorch CUDA) with
# ``cupyx.scipy.ndimage`` and CPU arrays (NumPy, PyTorch CPU, array-api-strict)
# with ``scipy.ndimage``.  Two precautions keep it backend-robust:
#   * filter kwargs such as ``sigma`` are coerced to native Python values
#     (see ``_to_builtin``).  scipy builds the Gaussian kernel in ``sigma``'s
#     array namespace, so a *tensor* ``sigma`` yields a tensor kernel that
#     ``gaussian_filter1d`` then reverses with a negative-step slice
#     ``weights[::-1]`` -- unsupported by e.g. PyTorch.  This is the root cause
#     of the failure; it fires even for a plain NumPy input array.
#   * on the CPU path the input is additionally converted to a NumPy view, so
#     scipy never relies on its array-API *delegation* (scipy >= 1.16 /
#     ``SCIPY_ARRAY_API``) to compute natively in the input's namespace.
# Together the scipy call is always the canonical ``gaussian_filter(numpy,
# float)`` form, independent of scipy version and scipy / parallelproj import
# order.
import scipy.ndimage as ndimage
from array_api_compat import device, get_namespace

try:
    import cupy as cp
except Exception:
    cp = None

from parallelproj import Array, to_numpy_array


class LinearOperator(abc.ABC):
    """Abstract base class for array-API-compatible linear operators.

    Subclasses implement :meth:`_apply` (:math:`y = Ax`) and
    :meth:`_adjoint` (:math:`x = A^H y`).  The public :meth:`apply` and
    :meth:`adjoint` methods apply an optional scalar :attr:`scale` factor
    (:math:`\\alpha A` and :math:`\\overline{\\alpha} A^H`).  Utility methods
    :meth:`adjointness_test` and :meth:`norm` are provided for validation and
    step-size estimation.
    """

    def __init__(self) -> None:
        self._scale: float | complex = 1.0

    @property
    @abc.abstractmethod
    def in_shape(self) -> tuple[int, ...]:
        """shape of the input array"""
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def out_shape(self) -> tuple[int, ...]:
        """shape of the output array"""
        raise NotImplementedError

    @property
    def scale(self) -> float | complex:
        """scalar factor applied to the linear operator"""
        return self._scale

    @scale.setter
    def scale(self, value: float | complex):
        if not np.isscalar(value):
            raise ValueError("scale must be a scalar value")
        self._scale = complex(value) if isinstance(value, complex) else float(value)

    @abc.abstractmethod
    def _apply(self, x: Array) -> Array:
        """forward step :math:`y = Ax`"""
        raise NotImplementedError

    @abc.abstractmethod
    def _adjoint(self, y: Array) -> Array:
        """adjoint step :math:`x = A^H y`"""
        raise NotImplementedError

    def apply(self, x: Array) -> Array:
        """(scaled) forward step :math:`y = \\alpha A x`

        Parameters
        ----------
        x : Array

        Returns
        -------
        Array
        """
        if self._scale == 1.0:
            return self._apply(x)
        else:
            return self._scale * self._apply(x)

    def __call__(self, x: Array) -> Array:
        """alias to apply(x)"""
        return self.apply(x)

    def adjoint(self, y: Array) -> Array:
        """(scaled) adjoint step :math:`x = \\overline{\\alpha} A^H y`

        Parameters
        ----------
        y : Array

        Returns
        -------
        Array
        """

        if self._scale == 1.0:
            return self._adjoint(y)
        else:
            return self._scale.conjugate() * self._adjoint(y)

    @property
    def nonnegative(self) -> bool:
        """``True`` if all matrix elements are known to be :math:`\\geq 0`.

        Then :math:`|A| = A`, and :meth:`abs_apply` / :meth:`abs_adjoint` fall
        back to :meth:`apply` / :meth:`adjoint` (without the sign of the
        scale).  ``False`` (default) means unknown.  The PET projectors and
        :class:`GaussianFilterOperator` are non-negative, a
        :class:`CompositeLinearOperator` is non-negative if all its operators
        are.
        """
        return False

    def _abs_apply(self, x: Array) -> Array:
        """:math:`|A| x` without the scale (implemented by subclasses)."""
        if self.nonnegative:
            return self._apply(x)
        raise NotImplementedError(f"{type(self).__name__} does not implement abs_apply")

    def _abs_adjoint(self, y: Array) -> Array:
        """:math:`|A|^T y` without the scale (implemented by subclasses)."""
        if self.nonnegative:
            return self._adjoint(y)
        raise NotImplementedError(
            f"{type(self).__name__} does not implement abs_adjoint"
        )

    def abs_apply(self, x: Array) -> Array:
        """Apply the element-wise absolute operator, :math:`|\\alpha A|\\, x`.

        :math:`|A|` is the matrix of the absolute values of the elements of
        :math:`A`.  Together with :meth:`abs_adjoint` this is used for
        separable quadratic majorizers of composite functions (see
        :meth:`.C2Function.separable_majorizer_curvature`).

        Implemented for non-negative operators (:attr:`nonnegative`, e.g. the
        PET projectors, where :math:`|A| = A`), :class:`MatrixOperator`,
        :class:`ElementwiseMultiplicationOperator`,
        :class:`FiniteForwardDifference`, :class:`VstackOperator` and
        :class:`AdjointLinearOperator` of such operators; other operators
        raise :exc:`NotImplementedError`.

        Parameters
        ----------
        x : Array
            Array of shape :attr:`in_shape`.

        Returns
        -------
        Array
            Array of shape :attr:`out_shape`.
        """
        y = self._abs_apply(x)
        s = abs(self.scale)
        return y if s == 1.0 else s * y

    def abs_adjoint(self, y: Array) -> Array:
        """Apply the transpose of the element-wise absolute operator,
        :math:`|\\alpha A|^T y` (see :meth:`abs_apply`).

        Parameters
        ----------
        y : Array
            Array of shape :attr:`out_shape`.

        Returns
        -------
        Array
            Array of shape :attr:`in_shape`.
        """
        x = self._abs_adjoint(y)
        s = abs(self.scale)
        return x if s == 1.0 else s * x

    def _abs_sq_adjoint(self, y: Array) -> Array:
        """:math:`(|A|^2)^T y` without the scale (implemented by subclasses)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement abs_sq_adjoint"
        )

    def abs_sq_adjoint(self, y: Array) -> Array:
        """Adjoint of the element-wise squared absolute operator.

        Computes :math:`x_j = \\sum_i |\\alpha a_{ij}|^2 \\, y_i`, i.e. the
        transpose of the matrix :math:`|\\alpha A|^2` (element-wise squared
        absolute values of the scaled operator) applied to :math:`y`.  This
        is needed for exact Hessian diagonals of composite functions,
        :math:`\\operatorname{diag}(A^H \\operatorname{diag}(h) A) =
        (|A|^2)^T h` (see :meth:`.C2Function.hessian_diag`).

        Only implemented where it is cheap (e.g. :class:`MatrixOperator`,
        :class:`ElementwiseMultiplicationOperator`,
        :class:`FiniteForwardDifference`, :class:`VstackOperator` of such
        operators); other operators (e.g. the PET projectors) raise
        :exc:`NotImplementedError`.

        Parameters
        ----------
        y : Array
            Array of shape :attr:`out_shape`.

        Returns
        -------
        Array
            Array of shape :attr:`in_shape`.
        """
        x = self._abs_sq_adjoint(y)
        s = abs(self.scale) ** 2
        return x if s == 1.0 else s * x

    def _resolve_namespace_device(
        self, xp: ModuleType | None, dev: str | None
    ) -> tuple[ModuleType, str | None]:
        """Fill in ``xp`` / ``dev`` from the operator when not given.

        Many operators expose their array namespace (``xp`` / ``_xp``) and
        device (``dev`` / ``_dev``); for those, :meth:`adjointness_test` and
        :meth:`norm` can be called without arguments.  Backend-agnostic
        operators (e.g. :class:`FiniteForwardDifference`,
        :class:`CompositeLinearOperator`) expose neither, so ``xp`` must then be
        passed explicitly.
        """
        if xp is None:
            xp = getattr(self, "xp", None) or getattr(self, "_xp", None)
            if xp is None:
                raise ValueError(
                    "could not infer the array namespace from this operator; "
                    "pass `xp` explicitly (e.g. "
                    "`import array_api_compat.numpy as xp`)."
                )
        if dev is None:
            dev = getattr(self, "dev", None)
            if dev is None:
                dev = getattr(self, "_dev", None)
        return xp, dev

    def adjointness_test(
        self,
        xp: ModuleType | None = None,
        dev: str | None = None,
        verbose: bool = False,
        iscomplex: bool = False,
        dtype: type | None = None,
        **kwargs,
    ) -> bool:
        """test whether the adjoint is correctly implemented

        Parameters
        ----------
        xp : ModuleType, optional
            array module to use.  Defaults to the operator's own namespace
            (``self.xp``) when it exposes one; otherwise must be given.
        dev : str, optional
            device (cpu or cuda).  Defaults to the operator's own device
            (``self.dev``) when it exposes one, else the default device.
        verbose : bool, optional
            verbose output
        iscomplex : bool, optional
            use complex arrays
        dtype : type | None, optional
            data type of the arrays
        **kwargs : dict
            passed to np.isclose

        Returns
        -------
        bool
            whether the adjoint is correctly implemented
        """

        xp, dev = self._resolve_namespace_device(xp, dev)

        if dtype is None:
            if iscomplex:
                dtype = xp.complex128
            else:
                dtype = xp.float64

        x = xp.asarray(np.random.rand(*self.in_shape), device=dev, dtype=dtype)
        y = xp.asarray(np.random.rand(*self.out_shape), device=dev, dtype=dtype)

        if iscomplex:
            x = x + 1j * xp.asarray(
                np.random.rand(*self.in_shape), device=dev, dtype=dtype
            )

        if iscomplex:
            y = y + 1j * xp.asarray(
                np.random.rand(*self.out_shape), device=dev, dtype=dtype
            )

        x_fwd = self.apply(x)

        y_adj = self.adjoint(y)

        if iscomplex:
            ip1 = complex(xp.sum(xp.conj(x_fwd) * y))
            ip2 = complex(xp.sum(xp.conj(x) * y_adj))
        else:
            ip1 = float(xp.sum(x_fwd * y))
            ip2 = float(xp.sum(x * y_adj))

        if verbose:
            print(ip1, ip2)

        return bool(np.isclose(ip1, ip2, **kwargs))

    def norm(
        self,
        xp: ModuleType | None = None,
        dev: str | None = None,
        num_iter: int = 30,
        iscomplex: bool = False,
        verbose: bool = False,
        dtype: type | None = None,
    ) -> float:
        """estimate norm of the linear operator using power iterations

        Parameters
        ----------
        xp : ModuleType, optional
            array module to use.  Defaults to the operator's own namespace
            (``self.xp``) when it exposes one; otherwise must be given.
        dev : str, optional
            device (cpu or cuda).  Defaults to the operator's own device
            (``self.dev``) when it exposes one, else the default device.
        num_iter : int, optional
            number of power iterations
        iscomplex : bool, optional
            use complex arrays
        verbose : bool, optional
            verbose output
        dtype : type | None, optional
            data type of the power iterates, by default ``None`` (float64, or
            complex128 if ``iscomplex``).  The PET projectors compute in
            float32 and cast other inputs (see :mod:`parallelproj.projectors`).

        Returns
        -------
        float
            the norm of the linear operator
        """

        xp, dev = self._resolve_namespace_device(xp, dev)

        if dtype is None:
            dtype = xp.complex128 if iscomplex else xp.float64

        x = xp.asarray(np.random.rand(*self.in_shape), device=dev, dtype=dtype)

        if iscomplex:
            x = x + 1j * xp.asarray(
                np.random.rand(*self.in_shape), device=dev, dtype=dtype
            )

        # Power iteration: x converges to the dominant eigenvector of A^H A.
        # After each step x_prev is unit-norm, so ||A^H A x_prev|| = ||A||^2.
        # norm_squared holds ||x|| = ||A||^2; sqrt gives ||A||.
        for i in range(num_iter):
            x = self.adjoint(self.apply(x))
            norm_squared = xp.sqrt(xp.sum(xp.abs(x) ** 2))  # = ||A||^2 at convergence
            x /= float(norm_squared)

            if verbose:
                print(f"{(i+1):03} {float(xp.sqrt(norm_squared)):.2E}")

        return float(xp.sqrt(norm_squared))  # sqrt(||A||^2) = ||A||

    @property
    def H(self) -> AdjointLinearOperator:
        """adjoint operator :math:`A^H`"""
        return AdjointLinearOperator(self)


class AdjointLinearOperator(LinearOperator):
    """Adjoint of a linear operator

    Wraps an existing :class:`LinearOperator` so that ``__call__`` applies
    :math:`A^H` and ``adjoint`` applies :math:`A`.  The scale of this operator
    is always the complex conjugate of the wrapped operator's scale; setting
    the scale on either one propagates to the other.

    Use the :attr:`LinearOperator.H` property rather than constructing this
    class directly.
    """

    def __init__(self, operator: LinearOperator) -> None:
        """init method

        Parameters
        ----------
        operator : LinearOperator
            the operator whose adjoint is to be represented
        """
        super().__init__()
        self._operator = operator

    @property
    def in_shape(self) -> tuple[int, ...]:
        """Output shape of the wrapped operator (adjoint swaps in/out)."""
        return self._operator.out_shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """Input shape of the wrapped operator (adjoint swaps in/out)."""
        return self._operator.in_shape

    @property
    def scale(self) -> float | complex:
        """Complex conjugate of the wrapped operator's scale.

        Both ``A.H.scale`` and ``A.scale`` read from and write to the same
        underlying value on the wrapped operator, so they are always
        consistent:

        - ``A.H.scale`` returns ``conj(A.scale)``
        - ``A.H.scale = c`` sets ``A.scale = conj(c)``
        - Setting ``A.scale = c`` is automatically reflected in ``A.H.scale``

        The :meth:`apply` and :meth:`adjoint` methods on ``A.H`` read this
        property (not the instance variable ``_scale``) so the coupling is
        always active.
        """
        return self._operator.scale.conjugate()

    @scale.setter
    def scale(self, value: float | complex):
        # setting A.H.scale = a sets A.scale = conj(a)
        self._operator.scale = value.conjugate()

    def _apply(self, x: Array) -> Array:
        return self._operator._adjoint(x)

    def _adjoint(self, y: Array) -> Array:
        return self._operator._apply(y)

    @property
    def nonnegative(self) -> bool:
        """Same as the wrapped operator."""
        return self._operator.nonnegative

    def _abs_apply(self, x: Array) -> Array:
        return self._operator._abs_adjoint(x)

    def _abs_adjoint(self, y: Array) -> Array:
        return self._operator._abs_apply(y)

    def apply(self, x: Array) -> Array:
        """(scaled) forward step :math:`y = \\overline{\\alpha} A^H x`.

        Uses the property :attr:`scale` (= ``conj(A.scale)``) rather than the
        instance variable so that scale changes on either ``A`` or ``A.H``
        are always reflected.

        Parameters
        ----------
        x : Array

        Returns
        -------
        Array
        """
        s = self.scale
        if s == 1.0:
            return self._apply(x)
        return s * self._apply(x)

    def adjoint(self, y: Array) -> Array:
        """(scaled) adjoint step :math:`x = \\alpha A y`.

        Parameters
        ----------
        y : Array

        Returns
        -------
        Array
        """
        s = self.scale.conjugate()
        if s == 1.0:
            return self._adjoint(y)
        return s * self._adjoint(y)


class MatrixOperator(LinearOperator):
    """Linear Operator defined by dense matrix multiplication"""

    def __init__(self, A: Array) -> None:
        """init method

        Parameters
        ----------
        A : Array
            2D real or complex array representing the matrix
        """
        super().__init__()
        self._A = A

    @property
    def in_shape(self) -> tuple[int, ...]:
        """``(ncols,)`` — number of columns of the matrix."""
        return (self._A.shape[1],)

    @property
    def out_shape(self) -> tuple[int, ...]:
        """``(nrows,)`` — number of rows of the matrix."""
        return (self._A.shape[0],)

    @property
    def A(self) -> Array:
        """matrix of the operator"""
        return self._A

    @property
    def xp(self) -> ModuleType:
        """array module of the operator"""
        return array_api_compat.get_namespace(self._A)

    @property
    def iscomplex(self) -> bool:
        """bool whether the operator is complex"""
        return self.xp.isdtype(self._A.dtype, self.xp.complex64) or self.xp.isdtype(
            self._A.dtype, self.xp.complex128
        )

    def _apply(self, x: Array) -> Array:
        return self.xp.matmul(self._A, x)

    def _adjoint(self, y: Array) -> Array:
        if self.iscomplex:
            return self.xp.matmul(self.xp.conj(self._A).T, y)
        else:
            return self.xp.matmul(self._A.T, y)

    def _abs_apply(self, x: Array) -> Array:
        return self.xp.matmul(self.xp.abs(self._A), x)

    def _abs_adjoint(self, y: Array) -> Array:
        return self.xp.matmul(self.xp.abs(self._A).T, y)

    def _abs_sq_adjoint(self, y: Array) -> Array:
        return self.xp.matmul((self.xp.abs(self._A) ** 2).T, y)


class CompositeLinearOperator(LinearOperator):
    """Composite Linear Operator defined by a sequence of Linear Operators

    Given a Sequence of operators

    .. math::
            A^0, A^1, \\ldots, A^{n-1}

    the composite linear operator is defined as

    .. math::
        A(x) = A^0( A^1( ... ( A^{n-1}(x) ) ) )
    """

    def __init__(self, operators: Sequence[LinearOperator]):
        """init method

        Parameters
        ----------
        operators : Sequence[LinearOperator]
            Sequence of linear operators
        """
        super().__init__()
        self._operators = operators

    @property
    def in_shape(self) -> tuple[int, ...]:
        """Input shape of the innermost (last) operator."""
        return self._operators[-1].in_shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """Output shape of the outermost (first) operator."""
        return self._operators[0].out_shape

    @property
    def operators(self) -> Sequence[LinearOperator]:
        """tuple of linear operators"""
        return self._operators

    def _apply(self, x: Array) -> Array:
        y = x
        for op in reversed(self._operators):
            y = op(y)
        return y

    def _adjoint(self, y: Array) -> Array:
        x = y
        for op in self:
            x = op.adjoint(x)
        return x

    def __getitem__(self, i: int) -> LinearOperator:
        """get the i-th operator :math:`A_i`"""
        return self._operators[i]

    @property
    def nonnegative(self) -> bool:
        """``True`` if all operators are non-negative and have a non-negative
        real scale (then :math:`|A| = A`)."""
        return all(
            op.nonnegative and not isinstance(op.scale, complex) and op.scale >= 0
            for op in self._operators
        )


class ElementwiseMultiplicationOperator(LinearOperator):
    """Element-wise multiplication operator (multiplication with a diagonal matrix)"""

    def __init__(self, values: Array):
        """init method

        Parameters
        ----------
        values : Array
            values of the diagonal matrix
        """
        super().__init__()
        self._values = values

    @property
    def in_shape(self) -> tuple[int, ...]:
        """Shape of the diagonal values array (operator is square)."""
        return self._values.shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """Shape of the diagonal values array (operator is square)."""
        return self._values.shape

    @property
    def xp(self) -> ModuleType:
        """array module of the operator"""
        return array_api_compat.get_namespace(self._values)

    @property
    def values(self) -> Array:
        """values that get multiplied"""
        return self._values

    def _apply(self, x: Array) -> Array:
        return self._values * x

    def _adjoint(self, y: Array) -> Array:
        if self.iscomplex:
            return self.xp.conj(self._values) * y
        else:
            return self._values * y

    def _abs_apply(self, x: Array) -> Array:
        return self.xp.abs(self._values) * x

    def _abs_adjoint(self, y: Array) -> Array:
        return self.xp.abs(self._values) * y

    def _abs_sq_adjoint(self, y: Array) -> Array:
        return self.xp.abs(self._values) ** 2 * y

    @property
    def iscomplex(self) -> bool:
        """bool whether the operator is complex"""
        return self.xp.isdtype(
            self._values.dtype, self.xp.complex64
        ) or self.xp.isdtype(self._values.dtype, self.xp.complex128)


def _to_builtin(value):
    """Coerce an array/tensor-valued filter kwarg to native Python.

    scipy.ndimage builds the Gaussian kernel in the array namespace of
    ``sigma``, so a torch / CuPy / array-api tensor ``sigma`` yields a tensor
    kernel that ``gaussian_filter1d`` reverses with a negative-step slice
    (``weights[::-1]``), which PyTorch does not support.  Passing native Python
    scalars / lists avoids this for every backend.

    Plain Python scalars, strings and ``None`` are returned unchanged;
    lists / tuples are converted element-wise (preserving the container type);
    NumPy scalars and 0-d / 1-d arrays / tensors become a Python scalar or list.
    """
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(_to_builtin(v) for v in value)
    # numpy / torch / cupy / array-api arrays (to_numpy_array always returns a
    # NumPy ndarray, incl. a device->host copy for GPU arrays)
    return to_numpy_array(value).tolist()


#: for filters, scipy treats the ``grid-*`` modes as synonyms of these
_GAUSS_MODE_SYNONYMS = {
    "grid-mirror": "reflect",
    "grid-constant": "constant",
    "grid-wrap": "wrap",
}


def _separable_gaussian_filter(x, kwargs: dict, correlate1d, asarray):
    """Separable order-0 Gaussian filter built from 1-D correlations.

    Reproduces ``scipy.ndimage.gaussian_filter(x, **kwargs)`` for the
    keywords accepted by :class:`GaussianFilterOperator` (``sigma``,
    ``mode``, ``truncate``, ``radius``, ``axes``; ``order`` and ``cval`` are
    0).  The kernel is built in NumPy as in scipy and applied axis by axis
    with ``correlate1d``.  Used for CuPy arrays: ``cupyx.scipy.ndimage``
    < 14 does not support ``radius`` / ``axes`` and no version supports the
    mode ``"grid-constant"``, whereas ``correlate1d`` with the modes
    ``"reflect"``, ``"constant"`` and ``"wrap"`` is available in all versions.

    Parameters
    ----------
    x : Array
        input array
    kwargs : dict
        validated keyword arguments of :class:`GaussianFilterOperator`
    correlate1d : callable
        ``correlate1d(input, weights, axis=, output=, mode=)`` of the array
        library of ``x`` (``cupyx.scipy.ndimage`` or ``scipy.ndimage``)
    asarray : callable
        converts the NumPy kernel to the array library of ``x``
    """
    ndim = x.ndim
    axes = kwargs.get("axes")
    if axes is None:
        axes = tuple(range(ndim))
    else:
        axes = (axes,) if isinstance(axes, int) else tuple(axes)
        if any(not -ndim <= a < ndim for a in axes):
            raise ValueError(f"axes {axes} out of range for a {ndim}-d input")
        axes = tuple(a % ndim for a in axes)
        if len(set(axes)) != len(axes):
            raise ValueError(f"axes {axes} contain duplicates")
    n = len(axes)

    def _per_axis(name, default):
        v = kwargs.get(name, default)
        if isinstance(v, (list, tuple)):
            if len(v) != n:
                raise RuntimeError(
                    f"sequence argument {name!r} must have length {n} (number of "
                    "filtered axes)"
                )
            return list(v)
        return [v] * n

    sigmas = [float(s) for s in _per_axis("sigma", None)]
    modes = [_GAUSS_MODE_SYNONYMS.get(m, m) for m in _per_axis("mode", "reflect")]
    truncates = [float(t) for t in _per_axis("truncate", 4.0)]
    radii = _per_axis("radius", None)

    # scipy uses float32 weights for float32 input, float64 otherwise
    w_dtype = np.float32 if x.dtype == np.float32 else np.float64

    y = x
    for axis, sigma, mode, truncate, radius in zip(
        axes, sigmas, modes, truncates, radii
    ):
        if sigma <= 1e-15:  # scipy skips axes with (numerically) zero sigma
            continue
        r = int(truncate * sigma + 0.5) if radius is None else int(radius)
        k = np.arange(-r, r + 1, dtype=np.float64)
        w = np.exp(-0.5 / (sigma * sigma) * k * k)
        w /= w.sum()
        y = correlate1d(y, asarray(w.astype(w_dtype)), axis=axis, mode=mode)
    if y is x:
        y = x.copy()
    return y


class GaussianFilterOperator(LinearOperator):
    """Isotropic Gaussian smoothing operator (self-adjoint).

    Works with NumPy, CuPy, and PyTorch (CPU and CUDA) arrays.  GPU arrays
    (CuPy, and PyTorch CUDA round-tripped through CuPy via DLPack) are
    filtered on the GPU with a separable filter built from
    ``cupyx.scipy.ndimage.correlate1d`` (identical to scipy's kernel, and
    independent of the CuPy version, see :func:`_separable_gaussian_filter`);
    CPU arrays use ``scipy.ndimage.gaussian_filter``.  Routing the GPU path
    through ``cupyx`` makes it independent of scipy's array-API delegation, so it
    works regardless of the ``SCIPY_ARRAY_API`` env var or import order.
    The keyword arguments ``sigma``, ``mode``, ``truncate``, ``radius`` and
    ``axes`` are forwarded to ``gaussian_filter``.  Because the Gaussian
    kernel is symmetric, the adjoint equals the forward application for the
    boundary modes ``"reflect"`` (default, alias ``"grid-mirror"``),
    ``"constant"`` / ``"grid-constant"`` (zero padding) and ``"wrap"`` /
    ``"grid-wrap"`` (periodic).  The modes ``"nearest"`` and ``"mirror"``
    (not self-adjoint), derivative filters (``order != 0``, not self-adjoint
    and not non-negative) and ``cval != 0`` (affine, not linear) raise a
    ``ValueError``.
    """

    #: boundary modes for which the filter matrix is symmetric
    SELF_ADJOINT_MODES = (
        "reflect",
        "grid-mirror",
        "constant",
        "grid-constant",
        "wrap",
        "grid-wrap",
    )
    _ALLOWED_KWARGS = ("sigma", "mode", "truncate", "radius", "axes", "cval", "order")

    def __init__(self, in_shape: tuple[int, ...], **kwargs):
        """init method

        Parameters
        ----------
        in_shape : tuple[int, ...]
            shape of the input array
        **kwargs : dict
            passed to scipy.ndimage.gaussian_filter: ``sigma`` (required,
            standard deviation in pixels, scalar or per axis), and optionally
            ``mode`` (one of :attr:`SELF_ADJOINT_MODES`, scalar or per
            axis), ``truncate``, ``radius`` and ``axes``.  ``order`` and
            ``cval`` are accepted only with their default value ``0``.
            Array/tensor-valued arguments (e.g. a torch tensor ``sigma``) are
            coerced to native Python values so scipy builds the kernel in NumPy
            (see :func:`_to_builtin`).

        Raises
        ------
        TypeError
            for a missing ``sigma`` or an unsupported keyword (e.g. ``output``)
        ValueError
            for a mode that is not self-adjoint, ``order != 0`` or
            ``cval != 0``
        """
        super().__init__()
        self._in_shape = in_shape
        # coerce array/tensor kwargs (most importantly ``sigma``) to native
        # Python so scipy never builds the kernel in a tensor namespace.
        self._kwargs = {k: _to_builtin(v) for k, v in kwargs.items()}
        self._validate_kwargs(self._kwargs)

    @classmethod
    def _validate_kwargs(cls, kwargs: dict) -> None:
        unknown = sorted(set(kwargs) - set(cls._ALLOWED_KWARGS))
        if unknown:
            raise TypeError(
                f"GaussianFilterOperator does not support the keyword(s) {unknown}; "
                f"supported: {list(cls._ALLOWED_KWARGS)}"
            )
        if "sigma" not in kwargs:
            raise TypeError("GaussianFilterOperator requires the keyword 'sigma'")

        def _items(v):
            return list(v) if isinstance(v, (list, tuple)) else [v]

        for m in _items(kwargs.get("mode", "reflect")):
            if m not in cls.SELF_ADJOINT_MODES:
                raise ValueError(
                    f"mode={m!r} is not supported: the filter is only self-adjoint "
                    f"for the modes {list(cls.SELF_ADJOINT_MODES)}"
                )
        if any(o != 0 for o in _items(kwargs.get("order", 0))):
            raise ValueError(
                "order != 0 (derivative of Gaussian) is not supported: the filter "
                "is then neither self-adjoint nor non-negative"
            )
        if kwargs.get("cval", 0) != 0:
            raise ValueError(
                "cval != 0 is not supported: the filter would be affine, not linear"
            )

    @property
    def in_shape(self) -> tuple[int, ...]:
        """Shape of the input (and output) array (operator is square)."""
        return self._in_shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """Shape of the output (and input) array (operator is square)."""
        return self._in_shape

    @property
    def nonnegative(self) -> bool:
        """The Gaussian kernel is non-negative (:math:`|A| = A`)."""
        return True

    def _apply(self, x: Array) -> Array:
        xp = array_api_compat.get_namespace(x)
        dev = array_api_compat.device(x)

        # CuPy: filter on the GPU with cupyx.scipy.ndimage directly.  This does
        # not depend on scipy's array-API delegation (and hence neither on the
        # SCIPY_ARRAY_API env var nor on the scipy/parallelproj import order).
        if array_api_compat.is_cupy_array(x):
            return self._apply_cupy(x)

        # PyTorch CUDA: round-trip to CuPy via DLPack and filter with cupyx.
        if array_api_compat.is_torch_array(x) and x.device.type != "cpu":
            assert (
                cp is not None
            ), "cupy must be installed to use GaussianFilterOperator with PyTorch CUDA tensors"
            y_cp = self._apply_cupy(cp.from_dlpack(x.detach()))
            return xp.asarray(xp.from_dlpack(y_cp))

        # CPU arrays (NumPy, PyTorch CPU, array-api-strict): filter on a NumPy
        # view so scipy never delegates to the input's array namespace (scipy
        # >= 1.16 / SCIPY_ARRAY_API), then convert the result back.  ``sigma``
        # & co. were already coerced to native Python in __init__.  On CPU the
        # torch / array-api-strict <-> NumPy conversions are zero-copy (shared
        # buffer); only scipy's output allocation remains, as in the pure-NumPy
        # path.
        x_np = np.asarray(to_numpy_array(x))
        result = ndimage.gaussian_filter(x_np, **self._kwargs)
        return xp.asarray(result, device=dev, dtype=x.dtype)

    def _apply_cupy(self, x):
        # not cupyx's gaussian_filter: it lacks ``radius`` / ``axes`` before
        # CuPy 14 and the mode "grid-constant" in all versions
        from cupyx.scipy import ndimage as cupy_ndimage

        return _separable_gaussian_filter(
            x, self._kwargs, cupy_ndimage.correlate1d, cp.asarray
        )

    def _adjoint(self, y: Array) -> Array:
        # A Gaussian filter with a symmetric kernel is self-adjoint, so the
        # adjoint equals the forward application.
        return self._apply(y)


class VstackOperator(LinearOperator):
    """Stack multiple linear operators vertically into a single operator.

    All operators must share the same ``in_shape``.  Each operator's output
    is ravelled to a 1-D vector before concatenation, so ``out_shape`` is
    always ``(sum of all output sizes,)`` regardless of the individual output
    shapes.  The adjoint sums the individual adjoint outputs over all stacked
    operators.
    """

    def __init__(self, operators: tuple[LinearOperator, ...]) -> None:
        """init method

        Parameters
        ----------
        operators : tuple[LinearOperator, ...]
            tuple of linear operators
        """
        super().__init__()
        self._operators = operators
        self._in_shape = self._operators[0].in_shape
        if any(op.in_shape != self._in_shape for op in self._operators[1:]):
            raise ValueError(
                "all operators in VstackOperator must have the same in_shape"
            )
        self._out_shapes = tuple([x.out_shape for x in operators])
        self._raveled_out_shapes = tuple([int(np.prod(x)) for x in self._out_shapes])
        self._out_shape = (sum(self._raveled_out_shapes),)

        # setup the slices for slicing the raveled output array
        self._slices = []
        start = 0
        for length in self._raveled_out_shapes:
            end = start + length
            self._slices.append(slice(start, end, None))
            start = end
        self._slices = tuple(self._slices)

    @property
    def in_shape(self) -> tuple[int, ...]:
        """Common input shape shared by all stacked operators."""
        return self._in_shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """``(N,)`` — total size of all operator outputs ravelled and concatenated."""
        return self._out_shape

    def _apply(self, x: Array) -> Array:
        xp = array_api_compat.get_namespace(x)
        y = xp.zeros(self._out_shape, dtype=x.dtype, device=device(x))

        for i, op in enumerate(self._operators):
            y[self._slices[i]] = xp.reshape(op(x), (-1,))

        return y

    def _adjoint(self, y: Array) -> Array:
        xp = array_api_compat.get_namespace(y)
        x = xp.zeros(self._in_shape, dtype=y.dtype, device=device(y))

        for i, op in enumerate(self._operators):
            x += op.adjoint(xp.reshape(y[self._slices[i]], self._out_shapes[i]))

        return x

    def _abs_apply(self, x: Array) -> Array:
        xp = array_api_compat.get_namespace(x)
        y = xp.zeros(self._out_shape, dtype=x.dtype, device=device(x))

        for i, op in enumerate(self._operators):
            y[self._slices[i]] = xp.reshape(op.abs_apply(x), (-1,))

        return y

    def _abs_adjoint(self, y: Array) -> Array:
        xp = array_api_compat.get_namespace(y)
        x = xp.zeros(self._in_shape, dtype=y.dtype, device=device(y))

        for i, op in enumerate(self._operators):
            x += op.abs_adjoint(xp.reshape(y[self._slices[i]], self._out_shapes[i]))

        return x

    def _abs_sq_adjoint(self, y: Array) -> Array:
        xp = array_api_compat.get_namespace(y)
        x = xp.zeros(self._in_shape, dtype=y.dtype, device=device(y))

        for i, op in enumerate(self._operators):
            x += op.abs_sq_adjoint(
                xp.reshape(y[self._slices[i]], self._out_shapes[i])
            )

        return x


class LinearOperatorSequence(Sequence[LinearOperator]):
    """Sequence of linear operators

    .. math::
       A^0, A^1 \\ldots, A^{n-1}

    that can be evaluated independently.
    """

    def __init__(self, operators: Sequence[LinearOperator]) -> None:
        """init method

        Parameters
        ----------
        operators : Sequence[LinearOperator]
            Sequence of linear operators
        """
        self._operators = operators
        self._in_shape = self._operators[0].in_shape
        self._out_shapes = [x.out_shape for x in operators]
        self._len = len(operators)

    @property
    def in_shape(self) -> tuple[int, ...]:
        """shape of the input array"""
        return self._in_shape

    @property
    def out_shapes(self) -> list[tuple[int, ...]]:
        """shapes of the output array of all subset operators"""
        return self._out_shapes

    @property
    def operators(self) -> Sequence[LinearOperator]:
        """all subset operators"""
        return self._operators

    def __len__(self) -> int:
        """length of operator sequence"""
        return self._len

    def __getitem__(self, i: int) -> LinearOperator:
        """get the i-th linear operator :math:`A^i`"""
        return self._operators[i]

    def apply(self, x: Array) -> list[Array]:
        """Apply each operator independently: :math:`(A^0(x), A^1(x), \\ldots, A^{n-1}(x))`.

        Parameters
        ----------
        x : Array
            Input array of shape ``in_shape``.

        Returns
        -------
        list[Array]
            List of ``n`` output arrays, one per operator.
        """
        y = [op(x) for op in self]

        return y

    def __call__(self, x: Array) -> list[Array]:
        """Alias for :meth:`apply`."""
        return self.apply(x)

    def adjoint(self, y: list[Array]) -> Array:
        """Sum of adjoint outputs: :math:`\\sum_i (A^i)^H y^i`.

        Parameters
        ----------
        y : list[Array]
            List of ``n`` arrays, one per operator, each matching the
            corresponding operator's ``out_shape``.

        Returns
        -------
        Array
            Sum of all adjoint outputs, shape ``in_shape``.
        """
        result = self._operators[0].adjoint(y[0])
        for i, op in enumerate(self._operators[1:], start=1):
            result = result + op.adjoint(y[i])
        return result

    def norms(self, xp: ModuleType, dev: str) -> list[float]:
        """:math:`\\text{norm}(A^i)` for all :math:`i`

        Parameters
        ----------
        xp : ModuleType
            array module to use
        dev : str
            device (cpu or cuda)

        Returns
        -------
        list[float]
            norm of each operator in the sequence
        """
        return [op.norm(xp, dev) for op in self]


class FiniteForwardDifference(LinearOperator):
    """Forward finite-difference gradient operator for 1-D to 4-D images.

    Maps an image of shape ``in_shape`` to a gradient field of shape
    ``(ndim, *in_shape)`` where axis 0 enumerates the spatial directions.
    At each boundary the difference wraps to zero: the last difference along
    each axis is forced to zero in the forward pass (as if the image is padded
    with a copy of the border value, so the difference there vanishes).  The
    adjoint is the negative discrete divergence, consistent with the standard
    TV regularisation convention.  Self-adjointness is verified by
    :meth:`adjointness_test`.
    """

    def __init__(self, in_shape: tuple[int, ...]) -> None:
        """
        Parameters
        ----------
        in_shape : tuple[int, ...]
            Shape of the input image.  Must have 1 to 4 dimensions;
            raises ``ValueError`` for higher-dimensional inputs.
        """
        if len(in_shape) > 4:
            raise ValueError("only up to 4 dimensions supported")

        self._ndim = len(in_shape)
        self._in_shape = in_shape
        self._out_shape = (self.ndim,) + in_shape
        super().__init__()

    @property
    def in_shape(self) -> tuple[int, ...]:
        """shape of the input array"""
        return self._in_shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """shape of the output array"""
        return self._out_shape

    @property
    def ndim(self) -> int:
        """number of dimensions of the input array"""
        return self._ndim

    def _apply(self, x: Array) -> Array:
        xp = array_api_compat.get_namespace(x)

        g = xp.zeros(self.out_shape, dtype=x.dtype, device=device(x))

        if self.ndim == 1:
            g[0, :-1] = x[1:] - x[:-1]
        elif self.ndim == 2:
            g[0, :-1, :] = x[1:, :] - x[:-1, :]
            g[1, :, :-1] = x[:, 1:] - x[:, :-1]
        elif self.ndim == 3:
            g[0, :-1, :, :] = x[1:, :, :] - x[:-1, :, :]
            g[1, :, :-1, :] = x[:, 1:, :] - x[:, :-1, :]
            g[2, :, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
        elif self.ndim == 4:
            g[0, :-1, :, :, :] = x[1:, :, :, :] - x[:-1, :, :, :]
            g[1, :, :-1, :, :] = x[:, 1:, :, :] - x[:, :-1, :, :]
            g[2, :, :, :-1, :] = x[:, :, 1:, :] - x[:, :, :-1, :]
            g[3, :, :, :, :-1] = x[:, :, :, 1:] - x[:, :, :, :-1]

        return g

    def _adjoint(self, y: Array) -> Array:
        xp = array_api_compat.get_namespace(y)

        if self.ndim == 1:
            tmp0 = xp.asarray(y[0, ...], copy=True)
            tmp0[-1] = 0

            div0 = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))
            div0[1:] = -tmp0[1:] + tmp0[:-1]
            div0[0] = -tmp0[0]

            res = div0

        elif self.ndim == 2:
            tmp0 = xp.asarray(y[0, ...], copy=True)
            tmp1 = xp.asarray(y[1, ...], copy=True)
            tmp0[-1, :] = 0
            tmp1[:, -1] = 0

            div0 = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))
            div1 = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))

            div0[1:, :] = -tmp0[1:, :] + tmp0[:-1, :]
            div1[:, 1:] = -tmp1[:, 1:] + tmp1[:, :-1]

            div0[0, :] = -tmp0[0, :]
            div1[:, 0] = -tmp1[:, 0]

            res = div0 + div1

        elif self.ndim == 3:
            tmp0 = xp.asarray(y[0, ...], copy=True)
            tmp1 = xp.asarray(y[1, ...], copy=True)
            tmp2 = xp.asarray(y[2, ...], copy=True)
            tmp0[-1, :, :] = 0
            tmp1[:, -1, :] = 0
            tmp2[:, :, -1] = 0

            div0 = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))
            div1 = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))
            div2 = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))

            div0[1:, :, :] = -tmp0[1:, :, :] + tmp0[:-1, :, :]
            div1[:, 1:, :] = -tmp1[:, 1:, :] + tmp1[:, :-1, :]
            div2[:, :, 1:] = -tmp2[:, :, 1:] + tmp2[:, :, :-1]

            div0[0, :, :] = -tmp0[0, :, :]
            div1[:, 0, :] = -tmp1[:, 0, :]
            div2[:, :, 0] = -tmp2[:, :, 0]

            res = div0 + div1 + div2

        elif self.ndim == 4:
            tmp0 = xp.asarray(y[0, ...], copy=True)
            tmp1 = xp.asarray(y[1, ...], copy=True)
            tmp2 = xp.asarray(y[2, ...], copy=True)
            tmp3 = xp.asarray(y[3, ...], copy=True)
            tmp0[-1, :, :, :] = 0
            tmp1[:, -1, :, :] = 0
            tmp2[:, :, -1, :] = 0
            tmp3[:, :, :, -1] = 0

            div0 = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))
            div1 = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))
            div2 = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))
            div3 = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))

            div0[1:, :, :, :] = -tmp0[1:, :, :, :] + tmp0[:-1, :, :, :]
            div1[:, 1:, :, :] = -tmp1[:, 1:, :, :] + tmp1[:, :-1, :, :]
            div2[:, :, 1:, :] = -tmp2[:, :, 1:, :] + tmp2[:, :, :-1, :]
            div3[:, :, :, 1:] = -tmp3[:, :, :, 1:] + tmp3[:, :, :, :-1]

            div0[0, :, :, :] = -tmp0[0, :, :, :]
            div1[:, 0, :, :] = -tmp1[:, 0, :, :]
            div2[:, :, 0, :] = -tmp2[:, :, 0, :]
            div3[:, :, :, 0] = -tmp3[:, :, :, 0]

            res = div0 + div1 + div2 + div3
        else:
            raise ValueError("only up to 4 dimensions supported")

        return res

    def _abs_apply(self, x: Array) -> Array:
        # |G| x: the sums x[i + 1] + x[i] instead of the differences
        xp = array_api_compat.get_namespace(x)
        g = xp.zeros(self.out_shape, dtype=x.dtype, device=device(x))
        full = (slice(None),) * self.ndim
        for a in range(self.ndim):
            head = full[:a] + (slice(None, -1),) + full[a + 1 :]
            tail = full[:a] + (slice(1, None),) + full[a + 1 :]
            g[(a,) + head] = x[tail] + x[head]
        return g

    def _abs_sq_adjoint(self, y: Array) -> Array:
        # the elements of G are 0 and +-1, so |G|^2 = |G|
        return self._abs_adjoint(y)

    def _abs_adjoint(self, y: Array) -> Array:
        # every row of the forward difference matrix along axis a is
        # (... -1 ... +1 ...) (or zero for the last element along a), so
        # |G|^2 = |G| and |G|^T y adds the difference value of every
        # difference that involves a voxel (as the "-1" and the "+1" voxel)
        xp = array_api_compat.get_namespace(y)
        res = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))
        full = (slice(None),) * self.ndim
        for a in range(self.ndim):
            head = full[:a] + (slice(None, -1),) + full[a + 1 :]
            tail = full[:a] + (slice(1, None),) + full[a + 1 :]
            ya = y[a, ...]
            # voxel i is the "-1" voxel of difference i (i < n - 1) ...
            res[head] += ya[head]
            # ... and the "+1" voxel of difference i - 1 (i >= 1)
            res[tail] += ya[head]
        return res


class NeighbourDifference(LinearOperator):
    """Differences of every voxel with a configurable set of neighbours.

    Maps an image of shape ``in_shape`` to an array of shape
    ``(n_offsets, *in_shape)`` with

    .. math::

        (Dx)_{k, j} = x_{j + o_k} - x_j

    for the integer offsets :math:`o_k`, and 0 where :math:`j + o_k` is
    outside the image.  Only a **half neighbourhood** is used -- of the two
    offsets :math:`\\pm o` only the one whose first non-zero component is
    positive -- so that every unordered pair of neighbouring voxels appears
    exactly once (as in STIR's :math:`\\tfrac12 \\sum_j \\sum_{k \\in N_j}`).
    ``NeighbourDifference(shape, "axis")`` gives the same values as
    :class:`FiniteForwardDifference`.

    It is the neighbourhood structure of the priors:
    :class:`~parallelproj.functions.RelativeDifferencePrior` (``diff_op=``) and
    priors of differences ``C2AffineObjective(LogCosh(...), D)`` or
    ``C2AffineObjective(HalfSquaredL2Deviation(...), D)``.

    **Distance weighting.**  With ``distance_weighting="inverse"`` (or
    ``"inverse_squared"``), every offset gets the weight
    :math:`w_k = d_0 / d_k` (or :math:`(d_0 / d_k)^2`) with the neighbour
    distance :math:`d_k = \\| o_k \\odot \\text{voxel\\_size} \\|` and
    :math:`d_0` the smallest voxel size, so that non-isotropic voxels are
    accounted for.  The weights are **not** part of the operator (that would
    change the argument of non-quadratic potentials); they are available as
    :attr:`offset_weights` and :meth:`pair_weights`.
    :class:`~parallelproj.functions.RelativeDifferencePrior` uses them
    automatically; for log-cosh and quadratic priors pass
    ``weights=D.pair_weights(x)`` to the potential.

    Parameters
    ----------
    in_shape : tuple[int, ...]
        Image shape (1 to 4 dimensions).
    neighbourhood : str or sequence of tuples, optional
        ``"full"`` (default): all :math:`3^d - 1` neighbours (13 pair offsets
        in 3D, 4 in 2D); ``"axis"``: the nearest neighbours along the axes;
        ``"radius"``: all offsets with
        :math:`\\| o \\odot \\text{voxel\\_size} \\| \\leq` ``radius``; or an
        explicit sequence of integer offsets (each pair once: of :math:`o` and
        :math:`-o` only one is kept).
    voxel_size : sequence of float or None, optional
        Voxel size per axis (for the distances), default 1.
    distance_weighting : {None, "inverse", "inverse_squared"}, optional
        Weights of the offsets (default ``None``: all 1).
    radius : float or None, optional
        Radius (in the units of ``voxel_size``) for ``neighbourhood="radius"``.
    axes : sequence of int or None, optional
        Restrict the neighbourhood to offsets along these axes (e.g. ``(1,
        2)`` for in-plane neighbours of a 3D image).  Default: all axes.

    Examples
    --------
    >>> from parallelproj.operators import NeighbourDifference
    >>> D = NeighbourDifference((4, 5, 6), "full", voxel_size=(2.0, 2.0, 3.0),
    ...                         distance_weighting="inverse")
    >>> D.out_shape
    (13, 4, 5, 6)
    >>> D.offsets[:5]
    ((1, 0, 0), (0, 1, 0), (1, 1, 0), (1, -1, 0), (0, 0, 1))
    >>> [round(w, 4) for w in D.offset_weights[:5]]
    [1.0, 1.0, 0.7071, 0.7071, 0.6667]
    """

    def __init__(
        self,
        in_shape: tuple[int, ...],
        neighbourhood: str | Sequence[Sequence[int]] = "full",
        *,
        voxel_size: Sequence[float] | None = None,
        distance_weighting: str | None = None,
        radius: float | None = None,
        axes: Sequence[int] | None = None,
    ) -> None:
        in_shape = tuple(int(n) for n in in_shape)
        ndim = len(in_shape)
        if not 1 <= ndim <= 4:
            raise ValueError("only 1 to 4 dimensions supported")
        vs = np.ones(ndim) if voxel_size is None else np.asarray(voxel_size, dtype=float)
        if vs.shape != (ndim,) or np.any(vs <= 0):
            raise ValueError("voxel_size must have one positive value per axis")
        axes = tuple(range(ndim)) if axes is None else tuple(int(a) % ndim for a in axes)

        if isinstance(neighbourhood, str):
            if neighbourhood == "axis":
                cand = [tuple(int(a == d) for d in range(ndim)) for a in axes]
            elif neighbourhood == "full":
                cand = list(itertools.product((-1, 0, 1), repeat=ndim))
            elif neighbourhood == "radius":
                if radius is None or radius <= 0:
                    raise ValueError("neighbourhood='radius' needs radius > 0")
                reach = [int(np.floor(radius / v)) for v in vs]
                cand = [
                    o
                    for o in itertools.product(*(range(-r, r + 1) for r in reach))
                    if np.linalg.norm(np.asarray(o) * vs) <= radius * (1 + 1e-12)
                ]
            else:
                raise ValueError(f"unknown neighbourhood {neighbourhood!r}")
        else:
            cand = [tuple(int(v) for v in o) for o in neighbourhood]
            if any(len(o) != ndim for o in cand):
                raise ValueError(f"offsets must have {ndim} components")

        offsets: list[tuple[int, ...]] = []
        for o in cand:
            if not any(o):
                continue
            if any(o[d] != 0 for d in range(ndim) if d not in axes):
                continue
            first = next(v for v in o if v != 0)
            o = o if first > 0 else tuple(-v for v in o)
            if o not in offsets:
                offsets.append(o)
        if not offsets:
            raise ValueError("the neighbourhood contains no offsets")
        # deterministic order: by distance, then leading axes first (so that
        # "axis" has the channel order of FiniteForwardDifference)
        offsets.sort(key=lambda o: (round(float(np.linalg.norm(np.asarray(o) * vs)), 12), tuple(-v for v in o)))

        dist = tuple(float(np.linalg.norm(np.asarray(o) * vs)) for o in offsets)
        d0 = float(vs.min())
        if distance_weighting is None:
            w = tuple(1.0 for _ in offsets)
        elif distance_weighting == "inverse":
            w = tuple(d0 / d for d in dist)
        elif distance_weighting == "inverse_squared":
            w = tuple((d0 / d) ** 2 for d in dist)
        else:
            raise ValueError(f"unknown distance_weighting {distance_weighting!r}")

        self._in_shape = in_shape
        self._ndim = ndim
        self._offsets = tuple(offsets)
        self._distances = dist
        self._offset_weights = w
        self._voxel_size = tuple(float(v) for v in vs)
        self._distance_weighting = distance_weighting
        # aligned slices: x[nb] are the neighbours of the voxels x[ce]; an
        # offset at least as large as the image along an axis has no pairs
        # (empty slices, its output channel is 0)
        self._slices = []
        for o in self._offsets:
            ce, nb = [], []
            for n, v in zip(in_shape, o):
                m = max(n - abs(v), 0)  # number of pairs along this axis
                if v >= 0:
                    ce.append(slice(0, m))
                    nb.append(slice(n - m, n))
                else:
                    ce.append(slice(n - m, n))
                    nb.append(slice(0, m))
            self._slices.append((tuple(ce), tuple(nb)))
        super().__init__()

    @property
    def in_shape(self) -> tuple[int, ...]:
        """shape of the input array"""
        return self._in_shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """shape of the output array ``(n_offsets, *in_shape)``"""
        return (len(self._offsets),) + self._in_shape

    @property
    def ndim(self) -> int:
        """number of dimensions of the input array"""
        return self._ndim

    @property
    def offsets(self) -> tuple[tuple[int, ...], ...]:
        """integer offsets :math:`o_k` (one per output channel)"""
        return self._offsets

    @property
    def distances(self) -> tuple[float, ...]:
        """neighbour distances :math:`\\| o_k \\odot \\text{voxel\\_size} \\|`"""
        return self._distances

    @property
    def offset_weights(self) -> tuple[float, ...]:
        """distance weights :math:`w_k` of the offsets (all 1 without distance weighting)"""
        return self._offset_weights

    @property
    def voxel_size(self) -> tuple[float, ...]:
        """voxel size used for the distances"""
        return self._voxel_size

    def pair_slices(self) -> list[tuple[tuple[slice, ...], tuple[slice, ...]]]:
        """Aligned slices ``(center, neighbour)`` of every offset.

        For offset :math:`k`, ``x[neighbour]`` are the neighbours
        :math:`x_{j + o_k}` of the voxels ``x[center]`` (the pairs inside the
        image); :math:`(Dx)_k` is ``x[neighbour] - x[center]`` there and 0
        elsewhere.  Used to loop over the offsets without materialising
        :math:`Dx`.
        """
        return list(self._slices)

    def pair_weights(self, x: Array) -> Array:
        """:attr:`offset_weights` broadcast to :attr:`out_shape`.

        Same namespace, device and dtype as ``x`` (an array of the input or
        output shape); entries of pairs outside the image are 0.
        """
        xp = array_api_compat.get_namespace(x)
        w = xp.zeros(self.out_shape, dtype=x.dtype, device=device(x))
        for k, (ce, _) in enumerate(self._slices):
            w[(k,) + ce] = self._offset_weights[k]
        return w

    def _apply(self, x: Array) -> Array:
        xp = array_api_compat.get_namespace(x)
        g = xp.zeros(self.out_shape, dtype=x.dtype, device=device(x))
        for k, (ce, nb) in enumerate(self._slices):
            g[(k,) + ce] = x[nb] - x[ce]
        return g

    def _adjoint(self, y: Array) -> Array:
        xp = array_api_compat.get_namespace(y)
        res = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))
        for k, (ce, nb) in enumerate(self._slices):
            yk = y[(k,) + ce]
            res[nb] += yk
            res[ce] -= yk
        return res

    def _abs_apply(self, x: Array) -> Array:
        xp = array_api_compat.get_namespace(x)
        g = xp.zeros(self.out_shape, dtype=x.dtype, device=device(x))
        for k, (ce, nb) in enumerate(self._slices):
            g[(k,) + ce] = x[nb] + x[ce]
        return g

    def _abs_adjoint(self, y: Array) -> Array:
        xp = array_api_compat.get_namespace(y)
        res = xp.zeros(self.in_shape, dtype=y.dtype, device=device(y))
        for k, (ce, nb) in enumerate(self._slices):
            yk = y[(k,) + ce]
            res[nb] += yk
            res[ce] += yk
        return res

    def _abs_sq_adjoint(self, y: Array) -> Array:
        # the elements are 0 and +-1, so |D|^2 = |D|
        return self._abs_adjoint(y)


class GradientFieldProjectionOperator(LinearOperator):
    """Gradient field projection operator (self-adjoint).

    Projects a gradient field onto the subspace orthogonal to a normalised
    structural prior gradient :math:`\\xi_n`:

    .. math::
       P_{\\xi_n}x = x - \\langle \\xi_n, x \\rangle \\xi_n, \\qquad
       \\xi_n = g_n / \\| g_n \\|_{\\eta}

    where :math:`g_n` is the joint gradient field and :math:`\\eta` is a
    smoothing parameter for the pointwise gradient norm.  The operator is
    self-adjoint (its own adjoint) because orthogonal projection operators
    are symmetric.

    See Ehrhardt and Betcke, "Multicontrast MRI Reconstruction with
    Structure-Guided Total Variation" (doi: 10.1137/15M1047325).
    """

    def __init__(self, gradient_field: Array, eta: float = 0.0):
        """
        Parameters
        ----------
        gradient_field : Array
            a real gradient field. In 3D, the shape would be [3,n0,n1,n2].
            In 2D, the shape would be [2,n0,n1].
            This can be e.g. the output of the FiniteForwardDifference operator
            applied to a structural prior image.
        eta : float, optional
            smoothing parameter used in the pointwise gradient norm
            default 0.0
        """

        self._xp = get_namespace(gradient_field)
        self._dev = device(gradient_field)

        if self._xp.isdtype(gradient_field.dtype, "complex floating"):
            raise ValueError("complex gradient fields not supported")

        self._eta = eta

        self._in_shape = gradient_field.shape
        self._out_shape = gradient_field.shape

        gradient_field_float = self._xp.astype(gradient_field, self._xp.float64)

        norm = self._xp.sqrt(
            self._xp.sum(gradient_field_float**2, axis=0) + self._eta**2
        )
        inds = norm > 0
        self._normalized_gradient_field = self._xp.zeros(
            gradient_field.shape,
            dtype=self._xp.float64,
            device=self._dev,
        )

        for i in range(self.out_shape[0]):
            self._normalized_gradient_field[i, ...][inds] = (
                gradient_field_float[i, ...][inds] / norm[inds]
            )

        super().__init__()

    @property
    def in_shape(self) -> tuple[int, ...]:
        """Shape of the gradient field ``(ndim, *spatial_shape)``."""
        return self._in_shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        """Shape of the gradient field ``(ndim, *spatial_shape)`` (same as ``in_shape``)."""
        return self._out_shape

    @property
    def xp(self) -> ModuleType:
        """array module of the operator"""
        return self._xp

    @property
    def dev(self) -> str:
        """device of the operator"""
        return self._dev

    @property
    def eta(self) -> float:
        """smoothing parameter"""
        return self._eta

    @property
    def normalized_gradient_field(self) -> Array:
        """normalized gradient field"""
        return self._normalized_gradient_field

    def _apply(self, x: Array) -> Array:
        return (
            x
            - self._xp.sum(x * self._normalized_gradient_field, axis=0)
            * self._normalized_gradient_field
        )

    def _adjoint(self, y: Array) -> Array:
        return self._apply(y)
