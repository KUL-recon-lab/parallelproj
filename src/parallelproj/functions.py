"""Functions and proximal operators.

Provides a hierarchy of differentiable and non-differentiable scalar functions
-- including the negative Poisson log-likelihood, quadratic penalties, the relative
difference prior and the mixed L2-L1 norm -- together with their gradients, Hessian-vector products,
Hessian diagonals, and closed-form proximal operators where available.  All classes are
array-API compatible and work with NumPy, CuPy, and PyTorch.
"""

import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import ModuleType

from array_api_compat import device, get_namespace

from ._backend import Array
from .operators import LinearOperator


def _default_float_dtype(xp: ModuleType, x: Array):
    """default real floating dtype of the namespace (on the device of ``x``)"""
    try:
        return xp.__array_namespace_info__().default_dtypes(device=device(x))[
            "real floating"
        ]
    except Exception:  # pragma: no cover - namespaces without the info API
        return xp.float32


def _sum_float64(x: Array) -> float:
    """Sum of all elements, accumulated in float64 where the backend supports it.

    Objective values of large data sets (10^7 - 10^9 bins / events) are sums of
    many terms.  Accumulated in float32, their rounding error is larger than
    the change of the objective between late iterations (see
    :class:`NegPoissonLogL`).  The terms themselves stay in the input precision
    (no float64 copy of the data), only the accumulation is done in float64.
    Backends / devices without float64 (e.g. torch on Apple MPS) fall back to
    a sum in the input precision.
    """
    xp = get_namespace(x)
    try:
        return float(xp.sum(x, dtype=xp.float64))
    except (TypeError, ValueError, RuntimeError):
        return float(xp.sum(x))


def _sech2(xp: ModuleType, z: Array) -> Array:
    """element-wise :math:`\\operatorname{sech}^2(z) = 1 - \\tanh^2(z)`,
    computed as :math:`4 e^{-2|z|} / (1 + e^{-2|z|})^2`: ``1 - tanh(z)**2``
    loses all digits once ``tanh(z)`` rounds to 1 (float32: :math:`|z|
    \\gtrsim 9`) and is exactly 0 there"""
    e = xp.exp(-2 * xp.abs(z))
    return 4 * e / (1 + e) ** 2


def _log_cosh(xp: ModuleType, az: Array) -> Array:
    """element-wise :math:`\\log\\cosh(z)` of ``az = |z|`` without overflow
    (large ``az``) or cancellation (small ``az``)"""
    small = az < 1
    s = xp.sinh(xp.where(small, az, xp.zeros_like(az)) / 2)
    return xp.where(
        small,
        xp.log1p(2 * s * s),
        az + xp.log1p(xp.exp(-2 * az)) - math.log(2),
    )


def _log_ratio(x: Array, y: Array) -> Array:
    """Accurate :math:`\\log(x / y)` for :math:`y > 0`, :math:`x \\geq 0`.

    Near :math:`x = y` it uses ``log1p((x - y) / y)`` (the difference of nearby
    floats is exact, so small residuals keep their precision); elsewhere
    ``log(x / y)``, which stays accurate also for :math:`x \\ll y`, where
    ``(x - y) / y`` would round to -1.  ``x = 0`` gives ``-inf``.
    """
    xp = get_namespace(x, y)
    r = (x - y) / y
    near = xp.abs(r) < 0.5
    # mask the inputs of the branch that is not used, so that it can not
    # produce (and warn about) -inf / nan
    return xp.where(
        near,
        xp.log1p(xp.where(near, r, xp.zeros_like(r))),
        xp.log(xp.where(near, xp.ones_like(r), x / y)),
    )


class FunctionWithConjProx(ABC):
    """Abstract base class for functions with a closed-form proximal operator
    of their convex conjugate.

    This class is a standalone root -- it does **not** require the function to
    be differentiable.  Non-smooth functions (e.g. total variation, indicator
    functions) that admit a closed-form :math:`\\text{prox}_{\\sigma f^*}`
    should inherit directly from this class.

    Differentiable functions that additionally have a closed-form dual prox
    should use :class:`C1FunctionWithConjProx` or :class:`C2FunctionWithConjProx`
    instead.

    The public :meth:`prox_convex_conj` handles the :math:`\\beta` scaling
    automatically.  Subclasses implement only the *unscaled* private methods
    :meth:`_call` and :meth:`_prox_convex_conj`.

    A default :meth:`prox` is provided via Moreau's identity for convenience;
    subclasses may override it with a more efficient closed-form if available.

    Parameters
    ----------
    beta : float, optional
        Multiplicative scale factor :math:`\\beta`.  Defaults to ``1.0``.
    """

    def __init__(self, beta: float = 1.0):
        self._beta = beta

    @property
    def beta(self) -> float:
        """Multiplicative scale factor :math:`\\beta` (should be > 0)."""
        return self._beta

    @beta.setter
    def beta(self, value: float) -> None:
        self._beta = value

    @abstractmethod
    def _call(self, x: Array) -> float:
        """Unscaled function value f(x) (implemented by subclasses)."""

    def __call__(self, x: Array) -> float:
        """Evaluate :math:`\\beta f(x)`.

        Parameters
        ----------
        x : Array
            Point at which to evaluate the function.

        Returns
        -------
        float
            Scaled scalar function value :math:`\\beta f(x)`.
        """
        v = self._call(x)
        return v if self._beta == 1.0 else self._beta * v

    @abstractmethod
    def _prox_convex_conj(self, y: Array, sigma: float | Array) -> Array:
        """Unscaled proximal operator of the convex conjugate.

        Computes :math:`\\text{prox}_{\\sigma f^*}(y)` for the *unscaled*
        function :math:`f` (i.e. with :math:`\\beta = 1`).

        Parameters
        ----------
        y : Array
            Input array.
        sigma : float or Array
            Step-size parameter :math:`\\sigma > 0`.

        Returns
        -------
        Array
            :math:`\\text{prox}_{\\sigma f^*}(y)`.
        """

    def prox_convex_conj(self, y: Array, sigma: float | Array) -> Array:
        """Proximal operator of the convex conjugate of :math:`\\beta f`.

        Uses the identity

        .. math::

            \\text{prox}_{\\sigma (\\beta f)^*}(y)
            = \\beta \\, \\text{prox}_{(\\sigma / \\beta)\\, f^*}(y / \\beta)

        to reduce to the unscaled :meth:`_prox_convex_conj`.

        Parameters
        ----------
        y : Array
            Input array.
        sigma : float or Array
            Step-size parameter :math:`\\sigma > 0`.

        Returns
        -------
        Array
            :math:`\\text{prox}_{\\sigma (\\beta f)^*}(y)`.
        """
        if self._beta == 1.0:
            return self._prox_convex_conj(y, sigma)
        return self._beta * self._prox_convex_conj(y / self._beta, sigma / self._beta)

    def prox(self, x: Array, sigma: float | Array) -> Array:
        """Proximal operator of :math:`\\beta f` via Moreau's identity.

        .. math::

            \\text{prox}_{\\sigma (\\beta f)}(x)
            = x - \\sigma \\, \\text{prox}_{(1/\\sigma)(\\beta f)^*}(x / \\sigma)

        where the inner prox uses step-size :math:`1/\\sigma`.

        Subclasses with a cheaper closed-form direct prox may override this.

        Parameters
        ----------
        x : Array
            Input array.
        sigma : float or Array
            Step-size parameter :math:`\\sigma > 0`.

        Returns
        -------
        Array
            :math:`\\text{prox}_{\\sigma (\\beta f)}(x)`.
        """
        return x - sigma * self.prox_convex_conj(x / sigma, 1.0 / sigma)


class FunctionWithProx(ABC):
    """Abstract base class for functions with a closed-form proximal operator.

    This class is a standalone root -- it does **not** require the function to
    be differentiable.  Functions (e.g. indicator functions, L1 norm) that
    admit a closed-form :math:`\\text{prox}_{\\sigma f}` should inherit
    directly from this class.

    The public :meth:`prox` handles the :math:`\\beta` scaling automatically.
    Subclasses implement only the *unscaled* private methods :meth:`_call` and
    :meth:`_prox`.

    A default :meth:`prox_convex_conj` is provided via Moreau's identity for
    convenience; subclasses may override it with a more efficient closed-form
    if available.

    Parameters
    ----------
    beta : float, optional
        Multiplicative scale factor :math:`\\beta`.  Defaults to ``1.0``.
    """

    def __init__(self, beta: float = 1.0):
        self._beta = beta

    @property
    def beta(self) -> float:
        """Multiplicative scale factor :math:`\\beta` (should be > 0)."""
        return self._beta

    @beta.setter
    def beta(self, value: float) -> None:
        self._beta = value

    @abstractmethod
    def _call(self, x: Array) -> float:
        """Unscaled function value f(x) (implemented by subclasses)."""

    def __call__(self, x: Array) -> float:
        """Evaluate :math:`\\beta f(x)`.

        Parameters
        ----------
        x : Array
            Point at which to evaluate the function.

        Returns
        -------
        float
            Scaled scalar function value :math:`\\beta f(x)`.
        """
        v = self._call(x)
        return v if self._beta == 1.0 else self._beta * v

    @abstractmethod
    def _prox(self, x: Array, sigma: float | Array) -> Array:
        """Unscaled proximal operator.

        Computes :math:`\\text{prox}_{\\sigma f}(x)` for the *unscaled*
        function :math:`f` (i.e. with :math:`\\beta = 1`).

        Parameters
        ----------
        x : Array
            Input array.
        sigma : float or Array
            Step-size parameter :math:`\\sigma > 0`.

        Returns
        -------
        Array
            :math:`\\text{prox}_{\\sigma f}(x)`.
        """

    def prox(self, x: Array, sigma: float | Array) -> Array:
        """Proximal operator of :math:`\\beta f`.

        .. math::

            \\text{prox}_{\\sigma (\\beta f)}(x)
            = \\text{prox}_{(\\sigma \\beta) f}(x)

        so the effective step size passed to the unscaled :meth:`_prox` is
        :math:`\\sigma \\beta`.

        Parameters
        ----------
        x : Array
            Input array.
        sigma : float or Array
            Step-size parameter :math:`\\sigma > 0`.

        Returns
        -------
        Array
            :math:`\\text{prox}_{\\sigma (\\beta f)}(x)`.
        """
        if self._beta == 1.0:
            return self._prox(x, sigma)
        return self._prox(x, sigma * self._beta)

    def prox_convex_conj(self, y: Array, sigma: float | Array) -> Array:
        """Proximal operator of the convex conjugate of :math:`\\beta f`
        via Moreau's identity.

        .. math::

            \\text{prox}_{\\sigma (\\beta f)^*}(y)
            = y - \\sigma \\, \\text{prox}_{(1/\\sigma)(\\beta f)}(y / \\sigma)

        where the inner prox uses step-size :math:`1/\\sigma`.

        Subclasses with a cheaper closed-form dual prox may override this.

        Parameters
        ----------
        y : Array
            Input array.
        sigma : float or Array
            Step-size parameter :math:`\\sigma > 0`.

        Returns
        -------
        Array
            :math:`\\text{prox}_{\\sigma (\\beta f)^*}(y)`.
        """
        return y - sigma * self.prox(y / sigma, 1.0 / sigma)


class C1Function(ABC):
    """Abstract base class for continuously differentiable (C1) scalar functions
    with an optional scalar scale factor :math:`\\beta`.

    The public interface (:meth:`__call__`, :meth:`gradient`,
    :meth:`call_and_gradient`) evaluates :math:`\\beta f(x)`.  Subclasses only
    implement the *unscaled* private methods :meth:`_call` and
    :meth:`_gradient`; :math:`\\beta` is applied automatically.

    Parameters
    ----------
    beta : float, optional
        Multiplicative scale factor :math:`\\beta` applied to the function
        value and all derivatives.  Defaults to ``1.0``.
    """

    def __init__(self, beta: float = 1.0):
        self._beta = beta

    # ------------------------------------------------------------------
    # beta property
    # ------------------------------------------------------------------

    @property
    def beta(self) -> float:
        """Multiplicative scale factor :math:`\\beta` (should be > 0)."""
        return self._beta

    @beta.setter
    def beta(self, value: float) -> None:
        self._beta = value

    # ------------------------------------------------------------------
    # Abstract interface -- subclasses implement the *unscaled* versions
    # ------------------------------------------------------------------

    @abstractmethod
    def _call(self, x: Array) -> float:
        """Unscaled function value at x (implemented by subclasses)."""

    @abstractmethod
    def _gradient(self, x: Array) -> Array:
        """Unscaled gradient at x (implemented by subclasses)."""

    def _call_and_gradient(self, x: Array) -> tuple[float, Array]:
        """Unscaled function value and gradient at x.

        Subclasses may override this to share intermediate computations.
        """
        return self._call(x), self._gradient(x)

    # ------------------------------------------------------------------
    # Public interface -- applies self._beta
    # ------------------------------------------------------------------

    def __call__(self, x: Array) -> float:
        """Evaluate :math:`\\beta f(x)`.

        Parameters
        ----------
        x : Array
            Point at which to evaluate the function.

        Returns
        -------
        float
            Scaled scalar function value.
        """
        v = self._call(x)
        return v if self._beta == 1.0 else self._beta * v

    def gradient(self, x: Array) -> Array:
        """Gradient of :math:`\\beta f(x)`.

        Parameters
        ----------
        x : Array
            Point at which to evaluate the gradient.

        Returns
        -------
        Array
            Array of the same shape as x containing
            :math:`\\beta \\nabla f(x)`.
        """
        g = self._gradient(x)
        return g if self._beta == 1.0 else self._beta * g

    def call_and_gradient(self, x: Array) -> tuple[float, Array]:
        """Evaluate :math:`\\beta f(x)` and its gradient simultaneously.

        Parameters
        ----------
        x : Array
            Point at which to evaluate.

        Returns
        -------
        tuple[float, Array]
            Scaled function value and gradient.
        """
        v, g = self._call_and_gradient(x)
        return (v, g) if self._beta == 1.0 else (self._beta * v, self._beta * g)

    def __add__(self, other: "C1Function") -> "SumC1Function":
        """Return the sum ``self + other`` as a new function object.

        Parameters
        ----------
        other : C1Function
            Right-hand operand.

        Returns
        -------
        SumC1Function
            A :class:`SumC2Function` (subclass of :class:`SumC1Function`) when
            both operands are :class:`C2Function` instances; a plain
            :class:`SumC1Function` otherwise.
        """
        if isinstance(self, C2Function) and isinstance(other, C2Function):
            return SumC2Function([self, other])
        return SumC1Function([self, other])


class C2Function(C1Function):
    """Abstract base class for twice continuously differentiable (C2) scalar
    functions with an optional scalar scale factor :math:`\\beta`.

    Extends :class:`C1Function` with curvature information:

    - :meth:`hessian_vec_prod` returns the Hessian-vector product
      :math:`\\beta H_f(x)\\, v`,
    - :meth:`hessian_diag` returns the Hessian diagonal
      :math:`\\beta \\operatorname{diag}(H_f(x))`.

    For separable functions (:math:`H_f(x)` diagonal) both coincide in the
    sense :math:`H_f(x)\\, v = \\operatorname{diag}(H_f(x)) \\odot v`; for
    non-separable functions (e.g. :class:`C2AffineObjective`) they do not.
    Subclasses implement the unscaled :meth:`_hessian_vec_prod` and
    :meth:`_hessian_diag`, and separable subclasses set
    :attr:`is_separable`.
    """

    @property
    def is_separable(self) -> bool:
        """``True`` if :math:`f(x) = \\sum_i f_i(x_i)`, i.e. the Hessian is
        diagonal.  :meth:`C2AffineObjective.hessian_diag` requires a
        separable inner function.  ``False`` by default (subclasses that are
        separable override it)."""
        return False

    def _hessian_vec_prod(self, x: Array, v: Array) -> Array:
        """Unscaled Hessian-vector product (implemented by subclasses)."""
        legacy = getattr(type(self), "_hessian_diag_vec_prod", None)
        if legacy is not None:
            warnings.warn(
                f"{type(self).__name__} implements the deprecated "
                "_hessian_diag_vec_prod; implement _hessian_vec_prod (and "
                "_hessian_diag) instead",
                DeprecationWarning,
                stacklevel=3,
            )
            return legacy(self, x, v)
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _hessian_vec_prod"
        )

    def _hessian_diag(self, x: Array) -> Array:
        """Unscaled Hessian diagonal (implemented by subclasses)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _hessian_diag"
        )

    def hessian_vec_prod(self, x: Array, v: Array) -> Array:
        """Scaled Hessian-vector product :math:`\\beta H_f(x)\\, v`.

        Parameters
        ----------
        x : Array
            Point at which the Hessian is evaluated.
        v : Array
            Vector multiplied with the Hessian, same shape as x.

        Returns
        -------
        Array
            :math:`\\beta H_f(x)\\, v`, same shape as x.
        """
        h = self._hessian_vec_prod(x, v)
        return h if self._beta == 1.0 else self._beta * h

    def hessian_diag(self, x: Array) -> Array:
        """Scaled Hessian diagonal :math:`\\beta \\operatorname{diag}(H_f(x))`.

        For a convex function all diagonal elements are non-negative.

        Parameters
        ----------
        x : Array
            Point at which the Hessian is evaluated.

        Returns
        -------
        Array
            :math:`\\beta \\operatorname{diag}(H_f(x))`, same shape as x.

        Raises
        ------
        NotImplementedError
            If the diagonal is not available, e.g. for a
            :class:`C2AffineObjective` whose operator does not implement
            :meth:`.LinearOperator.abs_sq_adjoint`.
        """
        h = self._hessian_diag(x)
        return h if self._beta == 1.0 else self._beta * h

    def _separable_majorizer_curvature(self, x: Array) -> Array:
        """Unscaled separable majorizer curvature (implemented by subclasses)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement separable_majorizer_curvature"
        )

    def separable_majorizer_curvature(self, x: Array) -> Array:
        """Curvature of a separable quadratic majorizer of :math:`f` at
        :math:`x`.

        Returns :math:`c(x) \\geq 0` (scaled by :math:`\\beta`) such that for
        all :math:`z`

        .. math::

            f(z) \\leq f(x) + \\nabla f(x)^T (z - x)
            + \\tfrac{1}{2} \\sum_j c_j(x)\\, (z_j - x_j)^2 .

        Unlike the Hessian diagonal (:meth:`hessian_diag`), this is an upper
        bound everywhere, so e.g. :math:`z = x - \\nabla f(x) / c(x)` never
        increases :math:`f` (a majorize-minimize step) and :math:`x / c(x)`
        is a safe diagonal preconditioner.

        - separable functions: Huber's optimal curvature
          :math:`\\omega(t) = \\psi'(t) / t` for even convex :math:`\\psi`
          with non-increasing :math:`\\psi'(t)/t` (:class:`LogCosh`), the
          exact curvature for quadratics (:class:`HalfSquaredL2Deviation`),
        - :class:`C2AffineObjective` :math:`f(x) = g(Ax + s)`: De Pierro's
          separable surrogate :math:`|A|^T (c_g(Ax + s) \\odot |A| 1)`,
        - :class:`SumC2Function`: the sum of the curvatures of the terms,
        - :class:`RelativeDifferencePrior`: the tabulated optimal curvature
          of every pair term, summed over the pairs of a voxel.

        Other functions (e.g. :class:`NegPoissonLogL`) raise
        :exc:`NotImplementedError`.

        Parameters
        ----------
        x : Array
            Point of expansion.

        Returns
        -------
        Array
            Curvature :math:`c(x)`, same shape as x, non-negative.
        """
        c = self._separable_majorizer_curvature(x)
        return c if self._beta == 1.0 else self._beta * c

    def hessian_diag_vec_prod(self, x: Array, v: Array) -> Array:
        """Deprecated alias of :meth:`hessian_vec_prod`.

        .. deprecated:: 3.0
            The name suggested :math:`\\operatorname{diag}(H_f(x)) \\odot v`,
            but for non-separable functions (e.g. :class:`C2AffineObjective`)
            the full Hessian-vector product :math:`\\beta H_f(x)\\, v` was and
            is returned.  Use :meth:`hessian_vec_prod`, or
            ``hessian_diag(x) * v`` for the diagonal product.
        """
        warnings.warn(
            "hessian_diag_vec_prod is deprecated and returns the Hessian-vector "
            "product H(x) v; use hessian_vec_prod(x, v), or hessian_diag(x) * v "
            "for the diagonal product",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.hessian_vec_prod(x, v)


class C1FunctionWithConjProx(C1Function, FunctionWithConjProx):
    """Abstract base class for C1 functions that also admit a closed-form
    proximal operator of their convex conjugate.

    Use this as the base class when your function is differentiable **and**
    has a cheap closed-form :math:`\\operatorname{prox}_{\\sigma f^*}`.
    Subclasses must implement :meth:`_call`, :meth:`_gradient`, and
    :meth:`_prox_convex_conj`.  The :math:`\\beta` scaling and the public
    :meth:`prox_convex_conj` wrapper are inherited and require no override.

    See :class:`NegPoissonLogL` and :class:`HalfSquaredL2Deviation` for
    concrete examples.
    """


class C2FunctionWithConjProx(C2Function, C1FunctionWithConjProx):
    """Abstract base class for C2 functions that also admit a closed-form
    proximal operator of their convex conjugate.

    Combines :class:`C2Function` (Hessian-vector product and diagonal) with
    :class:`C1FunctionWithConjProx` (gradient, call, dual prox).
    Subclasses must implement :meth:`_call`, :meth:`_gradient`,
    :meth:`_hessian_vec_prod`, :meth:`_hessian_diag` and
    :meth:`_prox_convex_conj`.

    MRO: ``C2FunctionWithConjProx -> C2Function -> C1FunctionWithConjProx -> C1Function -> FunctionWithConjProx -> ABC``
    """


class NegPoissonLogL(C2FunctionWithConjProx):
    """Negative Poisson log-likelihood as a function of expected counts.

    Implements the negative Poisson log-likelihood in its **deviance**
    (generalised Kullback-Leibler divergence) form

    .. math::

        f(\\bar{y}) = \\sum_i \\bar{y}_i - y_i
            - y_i \\log \\frac{\\bar{y}_i}{y_i}
        \\qquad (\\text{terms with } y_i = 0: \\ \\bar{y}_i)

    and its gradient w.r.t. the expected counts :math:`\\bar{y}`:

    .. math::

        \\nabla_{\\bar{y}} f = 1 - \\frac{y}{\\bar{y}}.

    **Deviance form.**  :math:`f` differs from the textbook form
    :math:`\\sum_i \\bar{y}_i - y_i \\log \\bar{y}_i` only by the constant
    :math:`\\sum_i y_i \\log y_i - y_i` (deviance = textbook form + this
    constant), which does not depend on :math:`\\bar{y}`: gradient, Hessian, proximal operators and minimisers are
    identical.  Every term is :math:`\\geq 0` and :math:`0` at
    :math:`\\bar{y}_i = y_i`, so :math:`f \\geq 0` and the terms stay small
    near the fit.  The value is accumulated in float64 (where the backend
    supports it).  Both together make the value usable for convergence
    monitoring and line searches also for float32 data with 10^7 - 10^9 bins,
    where the textbook form summed in float32 loses all significant digits
    of the change between iterations.  *Changed in 3.0:* earlier versions
    returned the textbook form, so values differ from those of 2.0 by the
    constant above.

    This class operates directly on the predicted counts :math:`\\bar{y}`
    (passed as the argument ``x`` to the callable interface),
    independently of how they were computed. Use :class:`C2AffineObjective` to
    compose with a forward model :math:`\\bar{y}(x) = A x + s`.

    **Evaluation modes**

    ``exact=False`` (default, "safe epsilon" mode)
        All methods evaluate the *shifted Poisson* surrogate

        .. math::

            f_\\varepsilon(\\bar{y}) = \\sum_i \\bar{y}_i - y_i
                - (y_i + \\varepsilon)
                  \\log \\frac{\\bar{y}_i + \\varepsilon}{y_i + \\varepsilon}

        (deviance form, see above), i.e. exactly the Poisson log-likelihood
        of the shifted data
        evaluated at the shifted expectation, with gradient
        :math:`(\\bar{y} - y)/(\\bar{y} + \\varepsilon)` and
        Hessian diagonal :math:`(y + \\varepsilon)/(\\bar{y} + \\varepsilon)^2`,
        corresponding to a tiny known contamination :math:`\\varepsilon`
        added to both the data and the expectation.  It is smooth and finite
        for all :math:`\\bar{y} \\geq 0` (never ``nan`` / ``inf``; its domain
        is :math:`\\bar{y} > -\\varepsilon`, so :meth:`prox` can return values
        down to :math:`-\\varepsilon`), and the
        per-bin minimiser remains exactly at :math:`\\bar{y}_i = y_i`: the
        gradient error w.r.t. the unshifted log-likelihood is
        :math:`\\varepsilon (y - \\bar{y}) / (\\bar{y} (\\bar{y} +
        \\varepsilon))`, proportional to the residual and vanishing at the
        fit.  By default :math:`\\varepsilon` = ``rel_eps * mean(y)``.

    ``exact=True``
        The unmodified log-likelihood.  Bins with :math:`y_i = 0` (virtual
        bins without geometric sensitivity, and active bins that measured
        zero counts) are handled exactly via their analytic values
        (:math:`f_i = \\bar{y}_i`, gradient :math:`1`, Hessian diagonal
        :math:`0`), so this mode requires only :math:`\\bar{y}_i > 0` **in
        bins with** :math:`y_i > 0` -- guaranteed e.g. by a strictly
        positive contamination in all non-virtual bins.  If that requirement
        is violated, the value is :math:`+\\infty` and the gradient
        :math:`-\\infty` (mathematically correct: counts were observed where
        the model predicts none; numpy emits a ``RuntimeWarning``, cupy and
        torch produce the infinities silently).

    Use ``exact=True`` whenever :math:`\\bar{y}_i = 0` can be ruled out in
    every bin with counts; otherwise keep the default.

    .. note::

        Prox-driven algorithms (PDHG / SPDHG) never divide by
        :math:`\\bar{y}` -- the closed-form dual prox is stable even for
        zero-count bins -- so with a strictly positive contamination they
        should use ``exact=True`` and solve the exact problem.  In the
        default mode, :meth:`prox_convex_conj` is shifted consistently so
        that *all* methods of an instance refer to the same (surrogate)
        objective.

    **Choosing eps.**  The default ``rel_eps = 1e-6`` is appropriate for
    float32 data in units of counts (mean counts per bin roughly between
    0.01 and 1000, covering TOF and non-TOF PET): the bias stays orders of
    magnitude below Poisson noise while :math:`(y+\\varepsilon)/
    \\varepsilon^2` stays far from float32 overflow.  When several
    instances must sum exactly to a full objective (subset algorithms),
    derive one global ``eps = rel_eps * float(xp.mean(y_full))`` and pass it
    explicitly to every instance -- otherwise each subset derives a slightly
    different :math:`\\varepsilon` from its own data mean.

    Parameters
    ----------
    data : Array
        Measured data :math:`y` (non-negative).  Integer (or boolean) count
        data are cast to the default floating dtype of their namespace
        (float64 for NumPy, float32 for PyTorch); floating data are kept.
    beta : float, optional
        Multiplicative scale factor :math:`\\beta`.  Defaults to ``1.0``.
    exact : bool, optional
        If ``True``, evaluate the unmodified log-likelihood (with exact
        handling of bins where :math:`y_i = 0`).  Requires
        :math:`\\bar{y}_i > 0` in every bin with :math:`y_i > 0`.
        Defaults to ``False`` (shifted-Poisson surrogate, always finite).
    rel_eps : float, optional
        Relative epsilon used to derive :math:`\\varepsilon` =
        ``rel_eps * mean(y)`` in the default mode.  Ignored when
        ``exact=True`` or when ``eps`` is given.  Defaults to ``1e-6``.
    eps : float, optional
        Absolute :math:`\\varepsilon` override (must be > 0).  Useful to
        share one global epsilon across subset objectives.  Ignored when
        ``exact=True``.
    enable_extra_checks : bool, optional
        If ``True``, inspect ``x`` on every evaluation of the function value,
        gradient, or Hessian-diagonal product and emit a ``RuntimeWarning``
        for problematic inputs (negative values; in exact mode also
        non-positive values at bins with counts, which yield
        :math:`\\pm\\infty`).  Useful for debugging with cupy / torch, which
        -- unlike numpy -- produce ``nan`` / ``inf`` silently.  The checks
        cost one reduction and a device-to-host sync per call, so they are
        off by default.
    """

    def __init__(
        self,
        data: Array,
        beta: float = 1.0,
        exact: bool = False,
        rel_eps: float = 1e-6,
        eps: float | None = None,
        enable_extra_checks: bool = False,
    ):
        super().__init__(beta)
        xp = get_namespace(data)
        if not xp.isdtype(data.dtype, ("real floating", "complex floating")):
            # integer counts: mean / where / mixed-dtype arithmetic fail for
            # integer arrays in some namespaces (torch, array_api_strict)
            data = xp.astype(data, _default_float_dtype(xp, data))
        self._data = data
        self._exact = exact
        self._enable_extra_checks = enable_extra_checks

        if exact:
            self._eps = 0.0
            self._data_is_zero = data == 0
        else:
            self._data_is_zero = None
            if eps is None:
                if rel_eps <= 0:
                    raise ValueError("rel_eps must be > 0 in non-exact mode")
                xp = get_namespace(data)
                eps = rel_eps * float(xp.mean(data))
            if eps <= 0:
                raise ValueError(
                    "effective eps must be > 0 in non-exact mode -- this can "
                    "happen for all-zero data; pass eps explicitly or use "
                    "exact=True"
                )
            self._eps = float(eps)

    @property
    def exact(self) -> bool:
        """Whether the unmodified (exact) log-likelihood is evaluated."""
        return self._exact

    @property
    def eps(self) -> float:
        """Effective epsilon of the shifted-Poisson surrogate (``0.0`` in exact mode)."""
        return self._eps

    @property
    def enable_extra_checks(self) -> bool:
        """Whether input checks (with warnings) are performed on every evaluation."""
        return self._enable_extra_checks

    @enable_extra_checks.setter
    def enable_extra_checks(self, value: bool) -> None:
        self._enable_extra_checks = value

    def _check_x(self, x: Array) -> None:
        """Optional input validation, emits ``RuntimeWarning`` for problematic ``x``."""
        if not self._enable_extra_checks:
            return
        xp = get_namespace(x)
        if self._exact:
            if bool(xp.any((x <= 0) & ~self._data_is_zero)):
                warnings.warn(
                    "x is <= 0 at bins with positive measured data: function "
                    "value is +inf and gradient -inf there (model violation)",
                    RuntimeWarning,
                    stacklevel=3,
                )
            elif bool(xp.min(x) < 0):
                warnings.warn(
                    "x contains negative values at bins with zero measured "
                    "data: expected counts must be non-negative",
                    RuntimeWarning,
                    stacklevel=3,
                )
        elif bool(xp.min(x) < 0):
            warnings.warn(
                "x contains negative values: expected counts must be " "non-negative",
                RuntimeWarning,
                stacklevel=3,
            )

    def _call(self, x: Array) -> float:
        xp = get_namespace(x)
        self._check_x(x)
        # deviance form: per bin  (x - y) - y * log(x / y)  >= 0, with an
        # accurate log ratio (see _log_ratio); the sum is accumulated in
        # float64 (see _sum_float64)
        if self._exact:
            # bins with y = 0 contribute x; there, x and y are replaced by 1
            # inside the (discarded) log term to avoid 0/0 and log(0).  x = 0
            # at a bin with y > 0 gives log(0) = -inf, i.e. a value of +inf
            # (model violation), as in the textbook form.
            safe_y = xp.where(self._data_is_zero, xp.ones_like(x), self._data)
            safe_x = xp.where(self._data_is_zero, safe_y, x)
            terms = xp.where(
                self._data_is_zero,
                x,
                (x - self._data) - safe_y * _log_ratio(safe_x, safe_y),
            )
            return _sum_float64(terms)
        # shifted Poisson: data and expectation both shifted by eps
        # ((x + eps) - (y + eps) = x - y); y + eps > 0 everywhere
        y_shift = self._data + self._eps
        terms = (x - self._data) - y_shift * _log_ratio(x + self._eps, y_shift)
        return _sum_float64(terms)

    def _gradient(self, x: Array) -> Array:
        xp = get_namespace(x)
        self._check_x(x)
        if self._exact:
            # residual form (x - y)/x is better conditioned than 1 - y/x near
            # the fit (the subtraction of nearby floats is exact); bins with
            # y = 0 get their exact gradient value 1 via the outer where
            safe_x = xp.where(self._data_is_zero, xp.ones_like(x), x)
            return xp.where(
                self._data_is_zero, xp.ones_like(x), (x - self._data) / safe_x
            )
        return (x - self._data) / (x + self._eps)

    @property
    def is_separable(self) -> bool:
        """Always ``True`` (the function is a sum over its elements)."""
        return True

    def _hessian_diag(self, x: Array) -> Array:
        xp = get_namespace(x)
        self._check_x(x)
        if self._exact:
            safe_x = xp.where(self._data_is_zero, xp.ones_like(x), x)
            return self._data / (safe_x**2)
        return (self._data + self._eps) / ((x + self._eps) ** 2)

    def _hessian_vec_prod(self, x: Array, v: Array) -> Array:
        # separable: the Hessian is diagonal
        return self._hessian_diag(x) * v

    def _prox_convex_conj(self, y: Array, sigma: float | Array) -> Array:
        """Proximal operator of the convex conjugate of the negative Poisson log-likelihood.

        In exact mode:

        .. math::

            \\left(\\operatorname{prox}_{\\sigma f^*}(y)\\right)_i
            = \\frac{1}{2}\\left(y_i + 1 - \\sqrt{(y_i - 1)^2 + 4 \\sigma d_i}\\right)

        The formula contains no log or division and is stable for any
        :math:`d_i \\geq 0`.  For bins with :math:`d_i = 0` the loss is
        linear, :math:`f_i(\\bar{y}_i) = \\bar{y}_i`, whose conjugate is the
        indicator of :math:`(-\\infty, 1]` with prox :math:`\\min(y_i, 1)`
        -- which the formula already yields exactly when :math:`d_i = 0`.

        In the default mode the prox belongs to the shifted-Poisson
        surrogate :math:`f_\\varepsilon(t) = (t + \\varepsilon) -
        (d + \\varepsilon) \\log(t + \\varepsilon)`.  Writing
        :math:`f_\\varepsilon(t) = g(t + \\varepsilon)` with :math:`g` the
        standard loss for data :math:`d + \\varepsilon`, the shift rule
        :math:`\\operatorname{prox}_{\\sigma (g(\\cdot+\\varepsilon))^*}(v)
        = \\operatorname{prox}_{\\sigma g^*}(v + \\sigma\\varepsilon)`
        gives the same closed form evaluated at
        :math:`v + \\sigma\\varepsilon` with data :math:`d + \\varepsilon`.

        Parameters
        ----------
        y : Array
            Input array (dual variable), same shape as the data.
        sigma : float or Array
            Step-size parameter :math:`\\sigma > 0`.

        Returns
        -------
        Array
            :math:`\\operatorname{prox}_{\\sigma f^*}(y)`.
        """
        xp = get_namespace(y)
        if self._exact:
            return 0.5 * (y + 1 - xp.sqrt((y - 1) ** 2 + 4 * sigma * self._data))
        w = y + sigma * self._eps
        return 0.5 * (
            w + 1 - xp.sqrt((w - 1) ** 2 + 4 * sigma * (self._data + self._eps))
        )


class HalfSquaredL2Deviation(C2FunctionWithConjProx):
    """Half squared L2 deviation from reference data, with optional weights.

    Implements

    .. math::

        f(x) = \\frac{1}{2} \\sum_i w_i (x_i - d_i)^2

    where :math:`w_i = 1` when no weights are supplied (reducing to the
    standard :math:`\\tfrac{1}{2}\\|x - d\\|_2^2`).

    Gradient:

    .. math::

        \\nabla f(x) = w \\odot (x - d)

    Hessian (diagonal, the function is separable) and Hessian-vector
    product:

    .. math::

        \\operatorname{diag}(H_f(x)) = w, \\qquad H_f(x)\\, v = w \\odot v

    The :math:`\\tfrac{1}{2}` prefactor is chosen so that the gradient
    contains no factor of 2, keeping expressions clean when :math:`\\beta = 1`.

    Parameters
    ----------
    data : Array or None, optional
        Reference array :math:`d`.  ``None`` (default) is equivalent to
        :math:`d = 0` but avoids the subtraction entirely.
    weights : Array or None, optional
        Non-negative weight array :math:`w` of the same shape as ``data``
        (or ``x`` when ``data`` is ``None``).  ``None`` (default) is
        equivalent to unit weights but avoids the multiplication entirely.
    beta : float, optional
        Multiplicative scale factor :math:`\\beta`.  Defaults to ``1.0``.
    """

    def __init__(
        self,
        data: Array | None = None,
        weights: Array | None = None,
        beta: float = 1.0,
    ):
        super().__init__(beta)
        self._data = data
        self._weights = weights

    def _call(self, x: Array) -> float:
        xp = get_namespace(x)
        diff = x if self._data is None else x - self._data
        if self._weights is None:
            return 0.5 * _sum_float64(diff**2)
        return 0.5 * _sum_float64(self._weights * diff**2)

    def _gradient(self, x: Array) -> Array:
        xp = get_namespace(x)
        diff = xp.asarray(x, copy=True) if self._data is None else x - self._data
        if self._weights is None:
            return diff
        return self._weights * diff

    def _call_and_gradient(self, x: Array) -> tuple[float, Array]:
        xp = get_namespace(x)
        diff = xp.asarray(x, copy=True) if self._data is None else x - self._data
        if self._weights is None:
            return 0.5 * _sum_float64(diff**2), diff
        wdiff = self._weights * diff
        return 0.5 * _sum_float64(wdiff * diff), wdiff

    @property
    def is_separable(self) -> bool:
        """Always ``True`` (the function is a sum over its elements)."""
        return True

    def _hessian_diag(self, x: Array) -> Array:
        if self._weights is None:
            return get_namespace(x).ones_like(x)
        return self._weights * get_namespace(x).ones_like(x)

    def _hessian_vec_prod(self, x: Array, v: Array) -> Array:
        if self._weights is None:
            return v
        return self._weights * v

    def _separable_majorizer_curvature(self, x: Array) -> Array:
        # a separable quadratic is its own majorizer
        return self._hessian_diag(x)

    def _prox_convex_conj(self, y: Array, sigma: float | Array) -> Array:
        """Proximal operator of the convex conjugate of the half squared L2 deviation.

        For :math:`f(x) = \\frac{1}{2} \\sum_i w_i (x_i - d_i)^2` the
        convex conjugate is

        .. math::

            f^*(p) = \\langle p, d \\rangle + \\frac{1}{2} \\sum_i \\frac{p_i^2}{w_i}

        and its proximal operator is

        .. math::

            \\left(\\operatorname{prox}_{\\sigma f^*}(y)\\right)_i
            = \\frac{w_i (y_i - \\sigma d_i)}{w_i + \\sigma}

        which simplifies to :math:`(y_i - \\sigma d_i)/(1 + \\sigma)` for unit
        weights and to :math:`y_i / (1 + \\sigma)` when :math:`d = 0`.

        Parameters
        ----------
        y : Array
            Input array (dual variable).
        sigma : float or Array
            Step-size parameter :math:`\\sigma > 0`.

        Returns
        -------
        Array
            :math:`\\operatorname{prox}_{\\sigma f^*}(y)`.
        """
        numerator = y if self._data is None else y - sigma * self._data
        if self._weights is None:
            return numerator / (1 + sigma)
        return self._weights * numerator / (self._weights + sigma)


class LogCosh(C2Function):
    """Sum of scaled log-cosh values, a smooth approximation to the L1 norm.

    Implements

    .. math::

        f(x) = \\delta \\sum_i w_i \\log\\!\\left(\\cosh\\!\\left(\\frac{x_i}{\\delta}\\right)\\right)

    where :math:`\\delta > 0` is a transition scale parameter (default 1).
    The function satisfies :math:`f(0) = 0` and has two limiting regimes:

    * **Quadratic** for :math:`|x_i| \\ll \\delta`:
      :math:`\\delta\\log(\\cosh(u)) \\approx \\delta\\,u^2/2` with
      :math:`u = x_i/\\delta`, so
      :math:`f(x) \\approx \\tfrac{1}{2\\delta}\\sum_i x_i^2`.
    * **Linear** for :math:`|x_i| \\gg \\delta`:
      :math:`f(x) \\approx \\sum_i |x_i| - n\\,\\delta\\log 2 \\approx \\sum_i |x_i|`.

    The :math:`\\delta` prefactor ensures the asymptotic slope equals 1
    regardless of :math:`\\delta`, so the transition scale and the gradient
    magnitude at saturation are decoupled.

    Gradient:

    .. math::

        \\nabla f(x)_i = \\tanh\\!\\left(\\frac{x_i}{\\delta}\\right)

    Hessian (diagonal, the function is separable), applied to a vector
    :math:`v`:

    .. math::

        \\operatorname{diag}(H_f(x))_i \\cdot v_i
        = \\frac{1}{\\delta}\\,\\operatorname{sech}^2\\!\\left(\\frac{x_i}{\\delta}\\right) v_i
        = \\frac{1 - \\tanh^2(x_i/\\delta)}{\\delta}\\, v_i

    The function value is computed via the numerically stable identities

    .. math::

        \\log(\\cosh(z)) = |z| + \\log(1 + e^{-2|z|}) - \\log 2
        = \\log\\bigl(1 + 2\\sinh^2(z/2)\\bigr),
        \\quad z = x/\\delta

    (the first for :math:`|z| \\geq 1`, which avoids the overflow of
    :math:`\\cosh(z)` for large :math:`|z|`, the second for :math:`|z| < 1`,
    which avoids the cancellation of the first near :math:`z = 0`), and summed
    in float64 (see :func:`_sum_float64`).

    Parameters
    ----------
    delta : float or None, optional
        Transition scale :math:`\\delta > 0`.  ``None`` (default) is
        equivalent to :math:`\\delta = 1` but skips the division entirely.
    beta : float, optional
        Multiplicative scale factor :math:`\\beta`.  Defaults to ``1.0``.
    weights : Array or None, optional
        Element-wise weights :math:`w_i \\geq 0` (default ``None``: all 1),
        e.g. the distance weights of a :class:`.NeighbourDifference`
        operator ``D.pair_weights(x)`` for a log-cosh prior of
        neighbour differences.  All derivatives and the majorizer curvature
        are weighted in the same way.

    """

    def __init__(self, delta: float | None = None, beta: float = 1.0, weights: Array | None = None):
        self._delta = delta
        self._log2 = math.log(2)
        self._weights = weights
        super().__init__(beta)

    @property
    def weights(self) -> Array | None:
        """Element-wise weights :math:`w_i` (``None``: all 1)."""
        return self._weights

    def _w(self, a: Array) -> Array:
        return a if self._weights is None else self._weights * a

    def _raw_value(self, xp, az: Array) -> float:
        return _sum_float64(self._w(_log_cosh(xp, az)))

    @property
    def delta(self) -> float | None:
        """Transition scale :math:`\\delta`."""
        return self._delta

    def _call(self, x: Array) -> float:
        xp = get_namespace(x)
        z = x if self._delta is None else x / self._delta
        az = xp.abs(z)
        raw = self._raw_value(xp, az)
        return raw if self._delta is None else self._delta * raw

    def _gradient(self, x: Array) -> Array:
        xp = get_namespace(x)
        z = x if self._delta is None else x / self._delta
        return self._w(xp.tanh(z))

    def _call_and_gradient(self, x: Array) -> tuple[float, Array]:
        xp = get_namespace(x)
        z = x if self._delta is None else x / self._delta
        az = xp.abs(z)
        raw = self._raw_value(xp, az)
        return (raw if self._delta is None else self._delta * raw), self._w(xp.tanh(z))

    @property
    def is_separable(self) -> bool:
        """Always ``True`` (the function is a sum over its elements)."""
        return True

    def _hessian_diag(self, x: Array) -> Array:
        xp = get_namespace(x)
        z = x if self._delta is None else x / self._delta
        h = self._w(_sech2(xp, z))
        return h if self._delta is None else h / self._delta

    def _hessian_vec_prod(self, x: Array, v: Array) -> Array:
        # separable: the Hessian is diagonal
        return self._hessian_diag(x) * v

    def _separable_majorizer_curvature(self, x: Array) -> Array:
        # Huber's optimal curvature omega(t) = psi'(t) / t = tanh(t/d) / t
        # (>= psi''(t)); tanh(u)/u -> 1 - u^2/3 for u -> 0
        xp = get_namespace(x)
        u = x if self._delta is None else x / self._delta
        small = xp.abs(u) < 1e-4
        safe_u = xp.where(small, xp.ones_like(u), u)
        w = self._w(xp.where(small, 1 - u**2 / 3, xp.tanh(safe_u) / safe_u))
        return w if self._delta is None else w / self._delta


class PairPotential(ABC):
    """Pair potential :math:`\\psi(a, b)` of a :class:`PairwisePrior`.

    :math:`a` is the value of the neighbour :math:`x_{j + o_k}` and :math:`b`
    the value of the voxel :math:`x_j` (arrays of equal shape, evaluated
    element-wise).  Subclasses implement the value, the first and second
    derivatives and the curvature :math:`c^*(a, b)` of an **isotropic
    quadratic majorizer** of the pair term,

    .. math::

        \\psi(z) \\leq \\psi(\\bar z) + \\nabla \\psi(\\bar z)^T (z - \\bar z)
        + \\tfrac12\\, c^*(\\bar z)\\, \\| z - \\bar z \\|^2 \\quad \\text{for all } z,
        \\qquad \\bar z = (a, b),

    which gives the separable majorizer of the prior.
    """

    @abstractmethod
    def value(self, xp: ModuleType, a: Array, b: Array) -> Array:
        """:math:`\\psi(a, b)`"""

    @abstractmethod
    def derivatives(self, xp: ModuleType, a: Array, b: Array) -> tuple[Array, Array]:
        """:math:`(\\partial_a \\psi, \\partial_b \\psi)`"""

    @abstractmethod
    def second_derivatives(self, xp: ModuleType, a: Array, b: Array) -> tuple[Array, Array, Array]:
        """:math:`(\\partial_{aa} \\psi, \\partial_{ab} \\psi, \\partial_{bb} \\psi)`"""

    @abstractmethod
    def majorizer_curvature(self, xp: ModuleType, a: Array, b: Array) -> Array:
        """curvature :math:`c^*(a, b)` of an isotropic quadratic majorizer"""

    def value_and_derivatives(self, xp: ModuleType, a: Array, b: Array) -> tuple[Array, Array, Array]:
        """value and first derivatives (subclasses may share work)"""
        fa, fb = self.derivatives(xp, a, b)
        return self.value(xp, a, b), fa, fb


class DifferencePotential(PairPotential):
    """Pair potential of the difference, :math:`\\psi(a, b) = \\phi(a - b)`.

    Subclasses implement :math:`\\phi`, :math:`\\phi'`, :math:`\\phi''` and
    Huber's curvature :math:`\\omega(t) = \\phi'(t) / t` (for even, convex
    :math:`\\phi` with non-increasing :math:`\\phi'(t)/t`).  With De Pierro's
    decoupling :math:`(d_a - d_b)^2 \\leq 2 d_a^2 + 2 d_b^2`, the isotropic
    majorizer curvature of the pair term is :math:`2\\, \\omega(a - b)`.
    """

    @abstractmethod
    def phi(self, xp: ModuleType, t: Array) -> Array:
        """:math:`\\phi(t)`"""

    @abstractmethod
    def dphi(self, xp: ModuleType, t: Array) -> Array:
        """:math:`\\phi'(t)`"""

    @abstractmethod
    def d2phi(self, xp: ModuleType, t: Array) -> Array:
        """:math:`\\phi''(t)`"""

    @abstractmethod
    def omega(self, xp: ModuleType, t: Array) -> Array:
        """Huber's curvature :math:`\\omega(t) = \\phi'(t) / t`"""

    def value(self, xp, a, b):
        return self.phi(xp, a - b)

    def derivatives(self, xp, a, b):
        d = self.dphi(xp, a - b)
        return d, -d

    def second_derivatives(self, xp, a, b):
        h = self.d2phi(xp, a - b)
        return h, -h, h

    def majorizer_curvature(self, xp, a, b):
        return 2 * self.omega(xp, a - b)


class QuadraticPotential(DifferencePotential):
    """:math:`\\psi(a, b) = \\tfrac12 (a - b)^2` (quadratic prior)."""

    def phi(self, xp, t):
        return 0.5 * t * t

    def dphi(self, xp, t):
        return t

    def d2phi(self, xp, t):
        return xp.ones_like(t)

    def omega(self, xp, t):
        return xp.ones_like(t)


class LogCoshPotential(DifferencePotential):
    """:math:`\\psi(a, b) = \\delta \\log\\cosh((a - b) / \\delta)` (log-cosh prior).

    Quadratic for differences much smaller than :math:`\\delta`, like
    :math:`|a - b|` (edge preserving) for larger ones.

    Parameters
    ----------
    delta : float
        Transition scale :math:`\\delta > 0` (in units of the image).
    """

    def __init__(self, delta: float):
        if delta <= 0:
            raise ValueError("delta must be > 0")
        self._delta = float(delta)
        self._log2 = math.log(2)

    @property
    def delta(self) -> float:
        """Transition scale :math:`\\delta`."""
        return self._delta

    def phi(self, xp, t):
        return self._delta * _log_cosh(xp, xp.abs(t / self._delta))

    def dphi(self, xp, t):
        return xp.tanh(t / self._delta)

    def d2phi(self, xp, t):
        return _sech2(xp, t / self._delta) / self._delta

    def omega(self, xp, t):
        u = t / self._delta
        small = xp.abs(u) < 1e-4
        safe = xp.where(small, xp.ones_like(u), u)
        return xp.where(small, 1 - u**2 / 3, xp.tanh(safe) / safe) / self._delta


class RelativeDifferencePotential(PairPotential):
    """Relative difference potential :math:`\\psi(a, b) = \\dfrac{(a - b)^2}{a + b + \\gamma |a - b| + \\varepsilon}` (RDP).

    Defined for :math:`a, b \\geq 0`.  The majorizer curvature is the optimal
    one, :math:`c^* = H(r, t; \\gamma) / (a + b + \\varepsilon)` with
    :math:`r = \\min(a, b) / \\max(a, b)` and :math:`t = \\varepsilon / (a + b)`;
    :math:`H` is computed numerically and tabulated once per :math:`\\gamma`
    (``lut_nodes`` x ``lut_nodes`` nodes in :math:`r` and
    :math:`\\log_{10} t`), interpolated bilinearly and multiplied by a
    safety margin (at least 1.5 %).  The tables for
    :math:`\\gamma \\in \\{0, 1, 2, 4, 8, 16, 32\\}` (default ``lut_nodes``)
    ship with parallelproj (``_rdp_tables.json``, readable from any language);
    other values are computed on first use (about 20 s) and cached in memory
    and on disk in ``$PARALLELPROJ_CACHE_DIR`` or ``~/.cache/parallelproj``.

    Parameters
    ----------
    gamma : float
        Edge-preservation parameter :math:`\\gamma \\geq 0`.
    eps : float
        :math:`\\varepsilon > 0`, in units of the image.
    lut_nodes : int, optional
        Nodes per axis of the table of :math:`H` (default 33; only the default
        uses the shipped tables).
    """

    def __init__(self, gamma: float, eps: float, lut_nodes: int = 33):
        from . import _rdp_lut

        if eps <= 0:
            raise ValueError("eps must be > 0")
        if gamma < 0:
            raise ValueError("gamma must be >= 0")
        self._gamma = float(gamma)
        self._eps = float(eps)
        self._lut_np, self._lut_margin = _rdp_lut.build_table(self._gamma, int(lut_nodes))
        self._lt_range = _rdp_lut.LT_RANGE
        self._luts: dict = {}

    @property
    def gamma(self) -> float:
        """Edge-preservation parameter :math:`\\gamma`."""
        return self._gamma

    @property
    def eps(self) -> float:
        """Smoothing parameter :math:`\\varepsilon`."""
        return self._eps

    @property
    def lut_margin(self) -> float:
        """Relative safety margin included in the table of :math:`H`."""
        return self._lut_margin

    def _denominator(self, xp, a, b):
        return a + b + self._gamma * xp.abs(a - b) + self._eps

    def value(self, xp, a, b):
        u = a - b
        return u * u / self._denominator(xp, a, b)

    def derivatives(self, xp, a, b):
        u = a - b
        D2 = self._denominator(xp, a, b) ** 2
        g = self._gamma * xp.abs(u) + 2 * self._eps
        return u * (a + 3 * b + g) / D2, -u * (3 * a + b + g) / D2

    def value_and_derivatives(self, xp, a, b):
        u = a - b
        D = self._denominator(xp, a, b)
        g = self._gamma * xp.abs(u) + 2 * self._eps
        D2 = D * D
        return u * u / D, u * (a + 3 * b + g) / D2, -u * (3 * a + b + g) / D2

    def second_derivatives(self, xp, a, b):
        D3 = self._denominator(xp, a, b) ** 3
        ea = 2 * a + self._eps
        eb = 2 * b + self._eps
        return 2 * eb * eb / D3, -2 * ea * eb / D3, 2 * ea * ea / D3

    def _lut(self, xp, like: Array) -> Array:
        dev = getattr(like, "device", None)
        key = (xp.__name__, str(dev), str(like.dtype))
        if key not in self._luts:
            self._luts[key] = xp.asarray(self._lut_np.ravel(), dtype=like.dtype, device=dev)
        return self._luts[key]

    def majorizer_curvature(self, xp, a, b):
        # written to keep few temporaries alive at a time (#196)
        lut = self._lut(xp, a)
        n = self._lut_np.shape[0]
        lt_lo, lt_hi = self._lt_range
        # r = min / max (1 if both are 0)
        hi = xp.maximum(a, b)
        pos = hi > 0
        r = xp.where(pos, xp.minimum(a, b) / xp.where(pos, hi, xp.ones_like(hi)), xp.ones_like(hi))
        # inf / inf (diverged iterates) is NaN, which cannot be a table index
        r = xp.where(r == r, r, xp.ones_like(r))
        del hi, pos
        fx = xp.clip(r, 0.0, 1.0) * (n - 1)
        del r
        i0 = xp.clip(xp.floor(fx), 0, n - 2)
        dx = fx - i0
        del fx
        # log10 t = log10(eps / (a + b)), clamped to the table range
        s = a + b
        pos = s > 0
        lt = xp.where(pos, math.log10(self._eps) - xp.log10(xp.where(pos, s, xp.ones_like(s))), lt_hi * xp.ones_like(s))
        del pos
        fy = (xp.clip(lt, lt_lo, lt_hi) - lt_lo) * ((n - 1) / (lt_hi - lt_lo))
        del lt
        j0 = xp.clip(xp.floor(fy), 0, n - 2)
        dy = fy - j0
        del fy
        shape = s.shape
        lin = xp.reshape(xp.astype(i0, xp.int32) * n + xp.astype(j0, xp.int32), (-1,))
        del i0, j0

        def node(offset: int) -> Array:
            return xp.reshape(xp.take(lut, lin + offset), shape)

        H = node(0) * ((1 - dx) * (1 - dy))
        H = H + node(n) * (dx * (1 - dy))
        H = H + node(1) * ((1 - dx) * dy)
        H = H + node(n + 1) * (dx * dy)
        del lin, dx, dy
        return H / (s + self._eps)


class PairwisePrior(C2Function):
    """Smooth prior of neighbouring voxel pairs.

    .. math::

        R(x) = \\sum_{(j, k)} w_{jk}\\, \\psi(x_k, x_j),

    summed over all pairs of neighbouring voxels, **every unordered pair
    counted once** (the same value as STIR's
    :math:`\\tfrac{1}{2} \\sum_j \\sum_{k \\in N_j}` with symmetric weights),
    with a pair potential :math:`\\psi`:

    - :class:`QuadraticPotential`: :math:`\\tfrac12 (x_k - x_j)^2`,
    - :class:`LogCoshPotential`: :math:`\\delta \\log\\cosh((x_k - x_j)/\\delta)`,
    - :class:`RelativeDifferencePotential`: the relative difference prior,
      also available as :class:`RelativeDifferencePrior`,

    or any other :class:`PairPotential`.  Like every :class:`C2Function`, the
    value and all derivatives are scaled by the global weight :attr:`beta`.

    **Neighbours.**  The pairs come from a :class:`.NeighbourDifference`
    (``neighbourhood``): e.g. the nearest neighbours along the axes (default),
    or the full 3 x 3 x 3 neighbourhood with inverse-distance weights for
    (non-isotropic) voxels, ``NeighbourDifference(shape, "full",
    voxel_size=vs, distance_weighting="inverse")``.  A
    :class:`.FiniteForwardDifference` is accepted and replaced by the
    equivalent axis neighbourhood.

    **Weights.**  The weight of a pair is the product of

    - the distance weight of its offset (``neighbourhood.offset_weights``),
    - :math:`\\kappa_j \\kappa_k` for a voxel map :math:`\\kappa` (``kappa``,
      e.g. the spatially variant penalty strength of :footcite:t:`Tsai2020`,
      best computed from a smooth image),
    - optional per-pair ``weights`` (shape of :math:`Dx`, e.g. anatomical
      Bowsher-like weights).

    The weights are pair weights; they do not scale the differences, which
    would change the shape of non-quadratic potentials.

    **Curvatures.**  :meth:`hessian_diag` and :meth:`hessian_vec_prod` are
    exact; :meth:`separable_majorizer_curvature` is
    :math:`c_j = \\sum_k w_{jk}\\, c^*(x_k, x_j)` with the curvature
    :math:`c^*` of an isotropic quadratic majorizer of every pair term (Huber's
    curvature for potentials of differences, the tabulated optimal curvature
    for the RDP).  Unlike :math:`2\\,\\operatorname{diag}(\\nabla^2 R)`, it
    majorizes the prior for steps of any size; use it for MAP-EM and for
    preconditioners (:func:`diagonal_em_preconditioner`).

    **Memory.**  All methods loop over the neighbour offsets and accumulate
    into one image; the peak memory is a few images, independent of the size
    of the neighbourhood.

    Parameters
    ----------
    potential : PairPotential
        Pair potential :math:`\\psi`.
    in_shape : tuple[int, ...] or None, optional
        Image shape; builds the axis neighbourhood if ``neighbourhood`` is not
        given.
    neighbourhood : NeighbourDifference or FiniteForwardDifference, optional
        Neighbour pairs (unit scale).
    weights : Array or None, optional
        Per-pair weights with the shape of :math:`Dx` (default: all 1).
    kappa : Array or None, optional
        Voxel map :math:`\\kappa` for the pair weights :math:`\\kappa_j
        \\kappa_k` (default: all 1).
    beta : float, optional
        Global weight :math:`\\beta` (default 1).

    Examples
    --------
    >>> import numpy as np
    >>> from parallelproj.functions import PairwisePrior, LogCoshPotential
    >>> from parallelproj.operators import NeighbourDifference
    >>> D = NeighbourDifference((8, 8, 4), "full", voxel_size=(2., 2., 3.), distance_weighting="inverse")
    >>> prior = PairwisePrior(LogCoshPotential(delta=0.1), neighbourhood=D, beta=2.0)
    >>> x = np.random.rand(8, 8, 4).astype(np.float32)
    >>> g = prior.gradient(x)
    >>> c = prior.separable_majorizer_curvature(x)

    References
    ----------
    .. footbibliography::
    """

    def __init__(
        self,
        potential: PairPotential,
        in_shape: tuple[int, ...] | None = None,
        *,
        neighbourhood: LinearOperator | None = None,
        weights: Array | None = None,
        kappa: Array | None = None,
        beta: float = 1.0,
    ):
        from .operators import FiniteForwardDifference, NeighbourDifference

        if not isinstance(potential, PairPotential):
            raise TypeError("potential must be a PairPotential")
        if neighbourhood is None:
            if in_shape is None:
                raise ValueError("either in_shape or neighbourhood must be given")
            neighbourhood = NeighbourDifference(tuple(in_shape), "axis")
        elif in_shape is not None and tuple(in_shape) != tuple(neighbourhood.in_shape):
            raise ValueError("in_shape does not match neighbourhood.in_shape")
        if isinstance(neighbourhood, FiniteForwardDifference):
            if neighbourhood.scale != 1.0:
                raise ValueError("the difference operator must have scale 1")
            neighbourhood = NeighbourDifference(tuple(neighbourhood.in_shape), "axis")
        if not isinstance(neighbourhood, NeighbourDifference):
            raise TypeError("neighbourhood must be a NeighbourDifference (or FiniteForwardDifference)")
        if neighbourhood.scale != 1.0:
            raise ValueError("the difference operator must have scale 1")

        self._potential = potential
        self._D = neighbourhood
        self._pairs = neighbourhood.pair_slices()
        self._weights = None
        self._kappa = None
        self._cache: dict = {}
        self.weights = weights
        self.kappa = kappa
        super().__init__(beta)

    # ------------------------------------------------------------ properties
    @property
    def potential(self) -> PairPotential:
        """Pair potential :math:`\\psi`."""
        return self._potential

    @property
    def neighbourhood(self):
        """Neighbour pairs (:class:`.NeighbourDifference`)."""
        return self._D

    @property
    def in_shape(self) -> tuple[int, ...]:
        """Image shape."""
        return self._D.in_shape

    @property
    def weights(self) -> Array | None:
        """Per-pair weights (shape of :math:`Dx`, ``None``: all 1)."""
        return self._weights

    @weights.setter
    def weights(self, value: Array | None) -> None:
        if value is not None and tuple(value.shape) != tuple(self._D.out_shape):
            raise ValueError(f"weights must have shape {self._D.out_shape}")
        self._weights = value
        self._cache = {}

    @property
    def kappa(self) -> Array | None:
        """Voxel map :math:`\\kappa` of the pair weights :math:`\\kappa_j \\kappa_k` (``None``: all 1)."""
        return self._kappa

    @kappa.setter
    def kappa(self, value: Array | None) -> None:
        if value is not None and tuple(value.shape) != tuple(self._D.in_shape):
            raise ValueError(f"kappa must have shape {self._D.in_shape}")
        self._kappa = value
        self._cache = {}

    def kappa_weights(self, kappa: Array) -> Array:
        """Per-pair weights :math:`\\kappa_j \\kappa_k` as an array with the shape of :math:`Dx`.

        Equivalent to setting :attr:`kappa`, which needs less memory (one
        image instead of one per offset).
        """
        xp = get_namespace(kappa)
        w = xp.zeros(self._D.out_shape, dtype=kappa.dtype, device=getattr(kappa, "device", None))
        for k, (ce, nb) in enumerate(self._pairs):
            w[(k,) + ce] = kappa[ce] * kappa[nb]
        return w

    # --------------------------------------------------------------- helpers
    def _consts(self, x: Array):
        """weights and kappa on the namespace / device / dtype of x (cached)"""
        xp = get_namespace(x)
        dev = getattr(x, "device", None)
        key = (xp.__name__, str(dev), str(x.dtype))
        if key not in self._cache:
            w = None if self._weights is None else xp.asarray(self._weights, dtype=x.dtype, device=dev)
            kap = None if self._kappa is None else xp.asarray(self._kappa, dtype=x.dtype, device=dev)
            self._cache[key] = (w, kap)
        return self._cache[key]

    def _offsets(self, x: Array):
        """yield (center slices, neighbour slices, pair weight) for every offset"""
        w_arr, kap = self._consts(x)
        for k, ((ce, nb), wk) in enumerate(zip(self._pairs, self._D.offset_weights)):
            w = wk
            if kap is not None:
                w = w * (kap[ce] * kap[nb])
            if w_arr is not None:
                w = w * w_arr[(k,) + ce]
            yield ce, nb, w

    # ------------------------------------------------------------- interface
    def _call(self, x: Array) -> float:
        xp = get_namespace(x)
        return sum(_sum_float64(w * self._potential.value(xp, x[nb], x[ce])) for ce, nb, w in self._offsets(x))

    def _gradient(self, x: Array) -> Array:
        xp = get_namespace(x)
        g = xp.zeros_like(x)
        for ce, nb, w in self._offsets(x):
            fa, fb = self._potential.derivatives(xp, x[nb], x[ce])
            g[nb] += w * fa
            g[ce] += w * fb
        return g

    def _call_and_gradient(self, x: Array) -> tuple[float, Array]:
        xp = get_namespace(x)
        g = xp.zeros_like(x)
        val = 0.0
        for ce, nb, w in self._offsets(x):
            f, fa, fb = self._potential.value_and_derivatives(xp, x[nb], x[ce])
            val += _sum_float64(w * f)
            g[nb] += w * fa
            g[ce] += w * fb
        return val, g

    def _hessian_vec_prod(self, x: Array, v: Array) -> Array:
        xp = get_namespace(x)
        h = xp.zeros_like(x)
        for ce, nb, w in self._offsets(x):
            faa, fab, fbb = self._potential.second_derivatives(xp, x[nb], x[ce])
            va, vb = v[nb], v[ce]
            h[nb] += w * (faa * va + fab * vb)
            h[ce] += w * (fab * va + fbb * vb)
        return h

    def _hessian_diag(self, x: Array) -> Array:
        xp = get_namespace(x)
        d = xp.zeros_like(x)
        for ce, nb, w in self._offsets(x):
            faa, _, fbb = self._potential.second_derivatives(xp, x[nb], x[ce])
            d[nb] += w * faa
            d[ce] += w * fbb
        return d

    def _separable_majorizer_curvature(self, x: Array) -> Array:
        xp = get_namespace(x)
        c = xp.zeros_like(x)
        for ce, nb, w in self._offsets(x):
            wc = w * self._potential.majorizer_curvature(xp, x[nb], x[ce])
            c[nb] += wc
            c[ce] += wc
        return c

    def pair_majorizer_curvature(self, x: Array) -> Array:
        """Majorizer curvature :math:`c^*` of every pair term (unweighted, unscaled), shape of :math:`Dx`.

        A diagnostic; it needs one image per offset.
        """
        xp = get_namespace(x)
        out = xp.zeros(self._D.out_shape, dtype=x.dtype, device=getattr(x, "device", None))
        for k, (ce, nb) in enumerate(self._pairs):
            out[(k,) + ce] = self._potential.majorizer_curvature(xp, x[nb], x[ce])
        return out


class RelativeDifferencePrior(PairwisePrior):
    """Relative difference prior (RDP) with a separable quadratic majorizer.

    .. math::

        R(x) = \\sum_{(j, k)} w_{jk}\\,
        \\frac{(x_j - x_k)^2}{x_j + x_k + \\gamma\\, |x_j - x_k| + \\varepsilon},
        \\qquad x \\geq 0,

    a :class:`PairwisePrior` with the :class:`RelativeDifferencePotential`
    :footcite:p:`Nuyts2002`: every unordered pair of neighbours counted once
    (as in STIR), :math:`\\gamma \\geq 0` controls the edge preservation
    (larger: more edge preserving), :math:`\\varepsilon > 0` keeps the prior
    twice differentiable where both voxels are 0.  Neighbourhoods, distance
    weights, :math:`\\kappa` weights and per-pair weights as in
    :class:`PairwisePrior`.

    **Domain.**  The prior is only defined for **non-negative images**
    :math:`x \\geq 0`.  For negative values the denominator can vanish or
    become negative (values, gradients and curvatures are then meaningless);
    use it with algorithms that keep :math:`x \\geq 0` (EM-type updates,
    projected gradient steps).  It has no closed-form proximal operator.

    **Curvatures.**  :meth:`separable_majorizer_curvature` uses the optimal
    curvature of the isotropic quadratic majorizer of every pair term,

    .. math::

        c^*_{jk} = \\frac{H(r, t; \\gamma)}{x_j + x_k + \\varepsilon},
        \\qquad r = \\frac{\\min(x_j, x_k)}{\\max(x_j, x_k)},
        \\qquad t = \\frac{\\varepsilon}{x_j + x_k},

    with :math:`H` (between :math:`8/9` and :math:`4` for :math:`\\gamma = 2`,
    independent of :math:`\\varepsilon`) tabulated once per :math:`\\gamma`
    (see :class:`RelativeDifferencePotential`).  Unlike
    :math:`2\\,\\operatorname{diag}(\\nabla^2 R)`, which vanishes for a voxel
    next to a much colder neighbour, this is a majorizer everywhere, see
    :ref:`sphx_glr_auto_examples_03_algorithms_03_run_majorizer_curvature.py`.

    Parameters
    ----------
    in_shape : tuple[int, ...] or None
        Image shape (axis neighbours if ``diff_op`` is not given).
    eps : float
        :math:`\\varepsilon > 0`, in units of the image.  A small fraction
        (e.g. :math:`10^{-3}`) of a typical (background) activity.
    gamma : float, optional
        Edge-preservation parameter :math:`\\gamma \\geq 0` (default 2).
    weights : Array or None, optional
        Per-pair weights with the shape of :math:`Dx` (default: all 1).
    beta : float, optional
        Global weight :math:`\\beta` (default 1).
    diff_op : NeighbourDifference or FiniteForwardDifference, optional
        Neighbour pairs, e.g. ``NeighbourDifference(shape, "full",
        voxel_size=vs, distance_weighting="inverse")``.
    lut_nodes : int, optional
        Nodes per axis of the table of :math:`H` (default 33).
    kappa : Array or None, optional
        Voxel map :math:`\\kappa` for the pair weights :math:`\\kappa_j \\kappa_k`.

    Examples
    --------
    >>> import numpy as np
    >>> from parallelproj.functions import RelativeDifferencePrior
    >>> rdp = RelativeDifferencePrior((4, 5), gamma=2.0, eps=1e-3, beta=0.5)  # doctest: +SKIP
    >>> x = np.random.rand(4, 5)                                               # doctest: +SKIP
    >>> rdp(x), rdp.gradient(x).shape                                          # doctest: +SKIP
    >>> c = rdp.separable_majorizer_curvature(x)                               # doctest: +SKIP

    References
    ----------
    .. footbibliography::
    """

    def __init__(
        self,
        in_shape: tuple[int, ...] | None = None,
        *,
        eps: float,
        gamma: float = 2.0,
        weights: Array | None = None,
        beta: float = 1.0,
        diff_op: LinearOperator | None = None,
        lut_nodes: int = 33,
        kappa: Array | None = None,
    ):
        super().__init__(
            RelativeDifferencePotential(gamma, eps, lut_nodes),
            in_shape,
            neighbourhood=diff_op,
            weights=weights,
            kappa=kappa,
            beta=beta,
        )

    @property
    def gamma(self) -> float:
        """Edge-preservation parameter :math:`\\gamma`."""
        return self._potential.gamma

    @property
    def eps(self) -> float:
        """Smoothing parameter :math:`\\varepsilon`."""
        return self._potential.eps

    @property
    def lut_margin(self) -> float:
        """Relative safety margin included in the table of :math:`H`."""
        return self._potential.lut_margin

    @property
    def diff_op(self):
        """Neighbour pairs (alias of :attr:`neighbourhood`)."""
        return self._D


class SumC1Function(C1Function):
    """Sum of an arbitrary number of :class:`C1Function` objects.

    Represents

    .. math::

        h(x) = \\sum_{k} f_k(x)

    where each :math:`f_k` may itself carry its own :math:`\\beta_k`.
    The gradients add accordingly:

    .. math::

        \\nabla h(x) = \\sum_{k} \\nabla f_k(x).

    Instances are most conveniently created via the ``+`` operator on any
    two :class:`C1Function` objects, but can also be constructed directly
    to sum more than two terms at once.

    .. note::

        This class inherits a ``beta`` attribute (default ``1.0``) that acts
        as an **outer** scale factor applied on top of the individual
        ``beta_k`` of each component.  Setting ``h.beta = c`` evaluates the
        sum as :math:`c \\sum_k \\beta_k f_k(x)`.  In most cases you should
        leave ``h.beta = 1.0`` and control scaling through the components.

    Parameters
    ----------
    functions : Sequence[C1Function]
        The functions :math:`f_k` to sum.  Must contain at least one element;
        an empty sequence raises a ``ValueError``.
    """

    def __init__(self, functions: Sequence[C1Function]):
        super().__init__()
        self._functions = tuple(functions)
        if len(self._functions) < 1:
            raise ValueError(
                f"{type(self).__name__} requires at least one function, "
                "got an empty sequence."
            )

    def _call(self, x: Array) -> float:
        return sum(f(x) for f in self._functions)

    def _gradient(self, x: Array) -> Array:
        result = self._functions[0].gradient(x)
        for f in self._functions[1:]:
            result = result + f.gradient(x)
        return result

    def _call_and_gradient(self, x: Array) -> tuple[float, Array]:
        val, grad = self._functions[0].call_and_gradient(x)
        for f in self._functions[1:]:
            v, g = f.call_and_gradient(x)
            val += v
            grad = grad + g
        return val, grad


class SumC2Function(C2Function, SumC1Function):
    """Sum of an arbitrary number of :class:`C2Function` objects.

    Extends :class:`SumC1Function` with second-order information.  The
    Hessian-vector product and the Hessian diagonal are the sums of those of
    the terms:

    .. math::

        H_h(x)\\, v = \\sum_{k} H_{f_k}(x)\\, v, \\qquad
        \\operatorname{diag}\\!\\left(H_h(x)\\right)
        = \\sum_{k} \\operatorname{diag}\\!\\left(H_{f_k}(x)\\right).

    Parameters
    ----------
    functions : Sequence[C2Function]
        The functions :math:`f_k` to sum.  Must contain at least one element.
    """

    def __init__(self, functions: Sequence[C2Function]):
        self._functions: Sequence[C2Function]
        super().__init__(functions)

    def _hessian_vec_prod(self, x: Array, v: Array) -> Array:
        result = self._functions[0].hessian_vec_prod(x, v)
        for f in self._functions[1:]:
            result = result + f.hessian_vec_prod(x, v)
        return result

    @property
    def is_separable(self) -> bool:
        """``True`` if all terms are separable."""
        return all(getattr(f, "is_separable", False) for f in self._functions)

    def _hessian_diag(self, x: Array) -> Array:
        result = self._functions[0].hessian_diag(x)
        for f in self._functions[1:]:
            result = result + f.hessian_diag(x)
        return result

    def _separable_majorizer_curvature(self, x: Array) -> Array:
        result = self._functions[0].separable_majorizer_curvature(x)
        for f in self._functions[1:]:
            result = result + f.separable_majorizer_curvature(x)
        return result


class NegPoissonLogLListmode(C2Function):
    """Negative Poisson log-likelihood for listmode (event-by-event) data.

    Implements the listmode equivalent of :class:`NegPoissonLogL` with an
    affine forward model :math:`\\bar{y}_e = (A_{\\text{LM}}\\, x)_e + s_e`.
    The function value is

    .. math::

        f(x) = \\langle \\text{sens},\\, x \\rangle + c_{\\text{sino}}
                - N_{\\text{ev}}
                - \\sum_{e=1}^{N_{\\text{ev}}} \\log\\bigl((A_{\\text{LM}}\\,x)_e + s_e\\bigr)

    where

    - :math:`\\text{sens} = A_{\\text{full}}^T \\mathbf{1}` is the sensitivity
      image (backprojection of all-ones from the full sinogram),
    - :math:`c_{\\text{sino}} = \\sum_i s_i^{\\text{sino}}` is the scalar sum
      of the contamination over all sinogram bins, and
    - the sum runs over all :math:`N_{\\text{ev}}` detected events.

    This is mathematically equivalent to the sinogram :class:`NegPoissonLogL`
    because :math:`\\sum_e \\log \\bar{y}_{j_e} = \\sum_i y_i \\log \\bar{y}_i`
    (each event from bin :math:`i` contributes :math:`\\log \\bar{y}_i` and
    there are :math:`y_i` such events).

    **Relation to the deviance form of** :class:`NegPoissonLogL`.  With the
    constant :math:`-N_{\\text{ev}}`, the value equals the sinogram deviance
    :math:`\\sum_i \\bar{y}_i - y_i - y_i \\log(\\bar{y}_i / y_i)` minus the
    constant :math:`\\sum_i y_i \\log y_i`.  That constant is :math:`0`
    when no sinogram bin contains more than one event (the usual case for
    TOF listmode data); otherwise it cannot be computed from the event list
    alone.  All sums are accumulated in float64 (where the backend
    supports it), so that the value is usable for convergence monitoring
    also for 10^8 - 10^9 events in float32.  *Changed in 3.0:* earlier
    versions did not subtract :math:`N_{\\text{ev}}` and summed in the input
    precision.

    The gradient with respect to the image :math:`x` is

    .. math::

        \\nabla_x f(x) = \\text{sens}
            - A_{\\text{LM}}^T \\!\\left(\\frac{1}{A_{\\text{LM}}\\,x + s_{\\text{LM}}}\\right)

    and the Hessian-vector product and the Hessian diagonal are

    .. math::

        H_f(x)\\, v
            = A_{\\text{LM}}^T \\!\\left(
                \\frac{A_{\\text{LM}}\\, v}{(A_{\\text{LM}}\\,x + s_{\\text{LM}})^2}
              \\right), \\qquad
        \\operatorname{diag}(H_f(x))
            = |A_{\\text{LM}}|^{2\\,T} \\!\\left(
                \\frac{1}{(A_{\\text{LM}}\\,x + s_{\\text{LM}})^2}
              \\right),

    where :math:`|A|^2` is the element-wise squared operator
    (:meth:`.LinearOperator.abs_sq_adjoint`, not available for the listmode
    projectors).

    .. note::

        Unlike :class:`NegPoissonLogL`, the forward model
        :math:`A_{\\text{LM}}` is built into this class rather than being
        supplied externally.  Wrapping it with :class:`C2AffineObjective`
        would double-compose the forward model and is therefore not supported.

    .. note::

        No analogue of the ``safe`` handling of :class:`NegPoissonLogL` is
        needed here: bins with :math:`y_i = 0` cannot appear in the event
        list, so the indeterminate :math:`0 \\cdot \\log 0` / :math:`0/0`
        cases are excluded by construction.  The only remaining failure mode
        is a *detected* event with zero predicted counts
        (:math:`\\bar{y}_e = 0`, equivalent to :math:`y_i > 0`,
        :math:`\\bar{y}_i = 0` in sinogram space), which is a genuine model
        violation.  With the default ``eps = 0``, every call to
        :meth:`__call__`, :meth:`gradient`, or
        :meth:`hessian_vec_prod` therefore requires that all per-event
        predicted counts :math:`(A_{\\text{LM}}\\,x)_e + s_e` are **strictly
        positive** -- guaranteed by a strictly positive
        ``contamination_list``, which is the normal situation in practice.
        A :exc:`ValueError` is raised otherwise.

    **Optional epsilon smoothing** (``eps > 0``).  When a strictly positive
    per-event contamination cannot be guaranteed (e.g. no contamination and
    a truncated / mismatched forward model), setting ``eps > 0`` evaluates
    the smoothed objective

    .. math::

        f_\\varepsilon(x) = \\langle \\text{sens},\\, x \\rangle
            + c_{\\text{sino}} - N_{\\text{ev}}
            - \\sum_e \\log\\bigl(\\bar{y}_e + \\varepsilon\\bigr),

    which in sinogram space equals :math:`\\sum_i \\bar{y}_i - y_i - y_i
    \\log(\\bar{y}_i + \\varepsilon)` -- the epsilon shift applied to the
    *expectation only*.  This is finite for all :math:`\\bar{y}_e \\geq 0`
    and self-consistent (value, gradient, and Hessian derive from one
    convex function).

    .. note::

        The *shifted Poisson* surrogate of :class:`NegPoissonLogL` (epsilon
        added to the data **and** the expectation) cannot be implemented in
        listmode: its data-shift term :math:`\\varepsilon \\sum_i
        \\log(\\bar{y}_i + \\varepsilon)` sums over **all** sinogram bins
        and would require a full sinogram forward/backprojection per
        evaluation, defeating the purpose of listmode processing.  As a
        consequence, the expectation-only shift used here has its per-bin
        minimiser at :math:`\\bar{y}_i = y_i - \\varepsilon` (a bias of
        :math:`-\\varepsilon`, negligible for small :math:`\\varepsilon`
        since event bins have :math:`y_i \\geq 1`), and the listmode and
        sinogram objectives differ at :math:`O(\\varepsilon)` when both use
        their epsilon modes.

    A good choice is ``eps = 1e-6 * n_events / num_data_bins`` (i.e.
    :math:`10^{-6}` times the mean emission sinogram value), with
    ``n_events = contamination_list.shape[0]`` and ``num_data_bins`` taken
    from the projector / LOR descriptor of the full forward model used to
    compute the sensitivity image (e.g. ``math.prod(proj.out_shape)``).

    Parameters
    ----------
    lm_op : LinearOperator
        Listmode forward projector :math:`A_{\\text{LM}}` mapping an image
        (shape: ``n_voxels``) to per-event predicted counts
        (shape: ``n_events``).
    sensitivity_image : Array
        Sensitivity image :math:`A_{\\text{full}}^T \\mathbf{1}` (same shape
        as the image :math:`x`).
    contamination_list : Array
        Per-event additive contamination :math:`s_{\\text{LM}}` (same shape
        as the listmode output, i.e. ``n_events``).
    contamination_sinogram_sum : float
        Scalar sum of the contamination over all sinogram bins,
        :math:`c_{\\text{sino}} = \\sum_i s_i^{\\text{sino}}`.
    eps : float, optional
        Epsilon added to the per-event predicted counts in all log /
        division terms (see above).  Defaults to ``0.0`` (exact
        log-likelihood), assuming a strictly positive contamination for
        every event.
    """

    def __init__(
        self,
        lm_op: LinearOperator,
        sensitivity_image: Array,
        contamination_list: Array,
        contamination_sinogram_sum: float,
        eps: float = 0.0,
    ):
        super().__init__()
        if eps < 0:
            raise ValueError("eps must be >= 0")
        self._lm_op = lm_op
        self._sensitivity_image = sensitivity_image
        self._contamination_sinogram_sum = contamination_sinogram_sum
        self._contamination_list = contamination_list
        self._eps = float(eps)

    @property
    def eps(self) -> float:
        """Epsilon added to the per-event predicted counts (``0.0`` = exact mode)."""
        return self._eps

    def _pred(self, x: Array) -> Array:
        """Per-event predicted counts :math:`A_{\\text{LM}} x + s_{\\text{LM}}`
        (plus :math:`\\varepsilon` when ``eps > 0``)."""
        pred = self._lm_op(x) + self._contamination_list
        xp = get_namespace(pred)
        if pred.shape[0] == 0:
            # no events (e.g. an empty subset): nothing to check
            return pred + self._eps
        if self._eps == 0.0:
            if float(xp.min(pred)) <= 0:
                raise ValueError(
                    "Per-event predicted counts must be strictly positive. "
                    "Ensure a strictly positive contamination_list, or set "
                    "eps > 0."
                )
            return pred
        if float(xp.min(pred)) < 0:
            raise ValueError("Per-event predicted counts must be non-negative.")
        return pred + self._eps

    def _value(self, x: Array, pred: Array) -> float:
        """Function value for the per-event predicted counts ``pred``."""
        xp = get_namespace(pred)
        # sensitivity term + contamination - N_ev: the expected number of
        # counts minus the number of events (~0 near the fit), then minus the
        # sum of the per-event log predictions; all sums in float64
        norm = (
            _sum_float64(self._sensitivity_image * x)
            + self._contamination_sinogram_sum
            - pred.shape[0]
        )
        return norm - _sum_float64(xp.log(pred))

    def _call(self, x: Array) -> float:
        return self._value(x, self._pred(x))

    def _gradient(self, x: Array) -> Array:
        return self._sensitivity_image - self._lm_op.adjoint(1.0 / self._pred(x))

    def _call_and_gradient(self, x: Array) -> tuple[float, Array]:
        pred = self._pred(x)
        value = self._value(x, pred)
        grad = self._sensitivity_image - self._lm_op.adjoint(1.0 / pred)
        return value, grad

    def _hessian_vec_prod(self, x: Array, v: Array) -> Array:
        pred = self._pred(x)
        return self._lm_op.adjoint(self._lm_op(v) / pred**2)

    def _hessian_diag(self, x: Array) -> Array:
        pred = self._pred(x)
        return self._lm_op.abs_sq_adjoint(1.0 / pred**2)


class C1AffineObjective(C1Function):
    """Composes a prediction-space :class:`C1Function` with an affine forward model.

    Turns :math:`g(\\bar{y})` into :math:`f(x) = g(A x + s)` using the
    chain rule:

    .. math::

        \\nabla_x f(x) = A^H \\nabla_{\\bar{y}} g(A x + s).

    Any scaling is carried exclusively by the ``beta`` attribute of ``loss``.
    When :math:`s` is ``None`` the pure linear model :math:`\\bar{y} = A x`
    is used, avoiding the addition entirely.

    Parameters
    ----------
    loss : C1Function
        A :class:`C1Function` operating on the prediction space.
    op : LinearOperator
        The linear part of the forward model :math:`A`.
    s : Array or None, optional
        Additive contamination term :math:`s` (e.g. scatter/randoms).
        ``None`` (default) selects the pure linear model :math:`\\bar{y} = A x`.
    """

    def __init__(self, loss: C1Function, op: LinearOperator, s: Array | None = None):
        super().__init__()
        self._loss, self._op, self._s = loss, op, s

    def _call(self, x: Array) -> float:
        pred = self._op(x)
        if self._s is not None:
            pred = pred + self._s
        return self._loss(pred)

    def _gradient(self, x: Array) -> Array:
        pred = self._op(x)
        if self._s is not None:
            pred = pred + self._s
        return self._op.adjoint(self._loss.gradient(pred))

    def _call_and_gradient(self, x: Array) -> tuple[float, Array]:
        pred = self._op(x)
        if self._s is not None:
            pred = pred + self._s
        value, grad_pred = self._loss.call_and_gradient(pred)
        return value, self._op.adjoint(grad_pred)


class C2AffineObjective(C2Function, C1AffineObjective):
    """Composes a prediction-space :class:`C2Function` with an affine forward model.

    Extends :class:`C1AffineObjective` with second-order information. For
    :math:`f(x) = g(A x + s)` with a separable :math:`g` the Hessian-vector
    product and the Hessian diagonal are:

    .. math::

        H_f(x)\\, v = A^H \\bigl(\\operatorname{diag}(H_g(\\bar{y})) \\odot (A v)\\bigr),
        \\qquad
        \\operatorname{diag}(H_f(x)) = |A|^{2\\,T} \\operatorname{diag}(H_g(\\bar{y})),

    where :math:`|A|^{2\\,T}` applies the transpose of the element-wise squared
    absolute values of :math:`A` (:meth:`.LinearOperator.abs_sq_adjoint`).
    The diagonal is therefore only available for operators that implement it
    (e.g. :class:`.MatrixOperator`, :class:`.FiniteForwardDifference`) and
    for a separable :math:`g` (:attr:`C2Function.is_separable`, e.g.
    :class:`NegPoissonLogL`, :class:`HalfSquaredL2Deviation`,
    :class:`LogCosh`); otherwise :meth:`hessian_diag` raises
    ``NotImplementedError``.  The Hessian-vector product
    :math:`H_f(x)\\, v = A^H H_g(\\bar{y})\\, (A v)` and
    :meth:`separable_majorizer_curvature` are available for every :math:`g`
    and operator.

    where :math:`\\bar{y} = A x + s` (or :math:`\\bar{y} = A x` when
    :math:`s` is ``None``) and :math:`\\odot` denotes elementwise
    multiplication.  Any scaling is carried exclusively by the ``beta``
    attribute of ``loss``.

    Parameters
    ----------
    loss : C2Function
        A :class:`C2Function` operating on the prediction space.
    op : LinearOperator
        The linear part of the forward model :math:`A`.
    s : Array or None, optional
        Additive contamination term :math:`s` (e.g. scatter/randoms).
        ``None`` (default) selects the pure linear model :math:`\\bar{y} = A x`.

    Examples
    --------
    >>> import numpy as np
    >>> from parallelproj.operators import MatrixOperator
    >>> from parallelproj.functions import NegPoissonLogL, C2AffineObjective
    >>> # 4-element image space, 6-element sinogram space
    >>> A = np.random.rand(6, 4)
    >>> op = MatrixOperator(A)
    >>> s = 0.1 * np.ones(6)          # scatter/randoms contamination
    >>> data = np.ones(6)             # measured counts
    >>> x = np.ones(4)                # image estimate
    >>> v = np.ones(4)                # direction vector
    >>>
    >>> loss = NegPoissonLogL(data)
    >>> loss.beta = 0.5
    >>> aff_obj = C2AffineObjective(loss, op, s)
    >>>
    >>> fx = aff_obj(x)                           # scalar value, scaled by beta=0.5
    >>> grad = aff_obj.gradient(x)                          # shape (4,), scaled by beta=0.5
    >>> hv   = aff_obj.hessian_vec_prod(x, v)               # shape (4,), scaled by beta=0.5
    >>> hd   = aff_obj.hessian_diag(x)                      # shape (4,), scaled by beta=0.5

    Pure linear forward model with virtual bins (zero rows in :math:`A`),
    handled by :class:`NegPoissonLogL` -- the default ("safe epsilon") mode
    is finite everywhere; ``exact=True`` would also work here since the
    virtual bins measure 0:

    >>> A2 = np.zeros((6, 4))
    >>> A2[:4, :] = np.random.rand(4, 4)   # last 2 rows are virtual (all zero)
    >>> op2   = MatrixOperator(A2)
    >>> data2 = np.array([2., 1., 3., 0., 0., 0.])  # virtual bins measure 0
    >>>
    >>> loss2 = NegPoissonLogL(data2)
    >>> aff_obj2 = C2AffineObjective(loss2, op2)            # no contamination s
    >>>
    >>> fx2   = aff_obj2(x)                                 # scalar function value, no nan
    >>> grad2 = aff_obj2.gradient(x)                        # shape (4,), no nan
    >>> hv2   = aff_obj2.hessian_vec_prod(x, v)             # shape (4,), no nan

    A regularised objective combining a data fidelity term and a roughness
    penalty via :class:`SumC2Function`:

    .. math::

        h(x) = \\underbrace{f_{\\text{PL}}(Ax + s)}_{\\text{data fidelity}}
               + \\underbrace{\\beta_{\\text{reg}} \\cdot
               \\tfrac{1}{2}\\|Dx\\|_2^2}_{\\text{roughness penalty}}

    where :math:`D` is a finite forward difference operator.

    >>> from parallelproj.operators import FiniteForwardDifference
    >>> from parallelproj.functions import HalfSquaredL2Deviation
    >>> beta_reg = 0.1
    >>> D   = FiniteForwardDifference(x.shape)            # finite differences in image space
    >>> reg = C2AffineObjective(HalfSquaredL2Deviation(beta=beta_reg), D)
    >>> data_fidelity = C2AffineObjective(NegPoissonLogL(data), op, s)
    >>>
    >>> obj_fun = data_fidelity + reg                     # SumC2Function
    >>> obj_val = obj_fun(x)                              # scalar function value
    >>> grad = obj_fun.gradient(x)                        # shape (4,)
    >>> hv   = obj_fun.hessian_vec_prod(x, v)             # shape (4,)
    >>> hd   = obj_fun.hessian_diag(x)                    # shape (4,), >= 0
    """

    def __init__(self, loss: C2Function, op: LinearOperator, s: Array | None = None):
        self._loss: C2Function
        super().__init__(loss, op, s)

    def _pred(self, x: Array) -> Array:
        pred = self._op(x)
        return pred if self._s is None else pred + self._s

    def _hessian_vec_prod(self, x: Array, v: Array) -> Array:
        return self._op.adjoint(
            self._loss.hessian_vec_prod(self._pred(x), self._op(v))
        )

    def _hessian_diag(self, x: Array) -> Array:
        if not self._loss.is_separable:
            raise NotImplementedError(
                f"hessian_diag of a C2AffineObjective needs a separable loss; "
                f"{type(self._loss).__name__} is not separable (its Hessian is not "
                "diagonal).  Use hessian_vec_prod or separable_majorizer_curvature."
            )
        return self._op.abs_sq_adjoint(self._loss.hessian_diag(self._pred(x)))

    def _separable_majorizer_curvature(self, x: Array) -> Array:
        # De Pierro: (a_i^T dz)^2 <= (sum_k |a_ik|) sum_j |a_ij| dz_j^2, so the
        # separable curvature is |A|^T (c_g(Ax + s) * |A| 1)
        xp = get_namespace(x)
        # |A| 1 without the operator scale, cached per namespace / device /
        # dtype of x
        cache = self.__dict__.setdefault("_abs_row_sums", {})
        key = (xp.__name__, str(getattr(x, "device", None)), str(x.dtype))
        if key not in cache:
            cache[key] = self._op._abs_apply(xp.ones_like(x))
        c_g = self._loss.separable_majorizer_curvature(self._pred(x))
        return self._op.abs_adjoint(c_g * (abs(self._op.scale) * cache[key]))


class NonNegativeIndicator(FunctionWithProx):
    """Indicator function of the non-negative orthant.

    .. math::

        f(x) = \\begin{cases} 0 & x \\geq 0 \\\\ +\\infty & \\text{otherwise} \\end{cases}

    The proximal operator is the projection onto the non-negative orthant:

    .. math::

        \\text{prox}_{\\sigma f}(x) = \\max(x, 0)

    independent of :math:`\\sigma` and :math:`\\beta`.

    The dual prox (via Moreau's identity) is the projection onto the
    non-positive orthant:

    .. math::

        \\text{prox}_{\\sigma f^*}(y) = \\min(y, 0)

    Parameters
    ----------
    beta : float, optional
        Multiplicative scale factor :math:`\\beta`.  Defaults to ``1.0``.
        For an indicator function the value is 0 or :math:`+\\infty`
        regardless of :math:`\\beta > 0`.  The :meth:`prox` output is also
        unaffected by :math:`\\beta`, because the projection onto the
        non-negative orthant (:math:`\\max(x, 0)`) is independent of the
        step size.
    """

    def _call(self, x: Array) -> float:
        xp = get_namespace(x)
        return 0.0 if bool(xp.all(x >= 0)) else float("inf")

    def _prox(self, x: Array, sigma: float | Array) -> Array:
        xp = get_namespace(x)
        return xp.where(x < 0, xp.zeros_like(x), x)


class MixedL21Norm(FunctionWithConjProx):
    """Mixed L2-L1 norm (isotropic TV semi-norm on a gradient field).

    For an array :math:`g` whose **first axis** enumerates the gradient
    directions (as produced by :class:`~parallelproj.operators.FiniteForwardDifference`),
    the norm is

    .. math::

        f(g) = \\sum_{\\mathbf{i}} \\|g_{:, \\mathbf{i}}\\|_2

    where the sum runs over all spatial multi-indices :math:`\\mathbf{i}` and
    the L2 norm is taken along axis 0.

    The convex conjugate is the indicator of the mixed :math:`L_{\\infty,2}`
    unit ball:

    .. math::

        f^*(p) = \\begin{cases}
            0 & \\|p_{:, \\mathbf{i}}\\|_2 \\leq 1 \\; \\forall \\mathbf{i} \\\\
            +\\infty & \\text{otherwise}
        \\end{cases}

    so its proximal operator is a pointwise projection onto the L2 unit ball
    along axis 0 (independent of :math:`\\sigma`):

    .. math::

        \\left(\\text{prox}_{\\sigma f^*}(y)\\right)_{:, \\mathbf{i}}
        = \\frac{y_{:, \\mathbf{i}}}{\\max\\!\\left(\\|y_{:, \\mathbf{i}}\\|_2,\\, 1\\right)}

    The direct :meth:`prox` (block soft-thresholding) is available via
    Moreau's identity.

    Parameters
    ----------
    beta : float, optional
        Multiplicative scale factor :math:`\\beta` (regularization weight).
        Defaults to ``1.0``.
    """

    def _call(self, x: Array) -> float:
        xp = get_namespace(x)
        return _sum_float64(xp.linalg.vector_norm(x, axis=0))

    def _prox_convex_conj(self, y: Array, sigma: float | Array) -> Array:
        xp = get_namespace(y)
        norm = xp.linalg.vector_norm(y, axis=0)  # shape: spatial_shape
        denom = xp.where(norm < 1, xp.ones_like(norm), norm)
        return y / xp.expand_dims(denom, axis=0)


def diagonal_em_preconditioner(
    x: Array,
    adjoint_ones: Array,
    curvature=None,
    *,
    rel_floor: float = 1e-3,
    mask: Array | None = None,
) -> Array:
    """Diagonal "EM" preconditioner for emission reconstruction with a prior.

    .. math::

        D = \\frac{\\tilde x}{A^T 1 + c(\\tilde x)\\, \\tilde x},
        \\qquad \\tilde x = \\max(x, \\delta\\, \\bar x),

    where :math:`A^T 1` is the sensitivity image, :math:`c` the curvature of
    the (scaled) prior, :math:`\\bar x` the mean of :math:`x` over the voxels
    with data, and :math:`\\delta` = ``rel_floor``.  Without a prior
    (``curvature=None``) this is the EM preconditioner
    :math:`\\tilde x / A^T 1`.

    **Floor.**  Without the floor, :math:`D_j \\propto x_j`: a voxel that a
    projected gradient step :math:`x \\leftarrow [x - D \\nabla \\Phi]_+` sets
    to 0 can never leave 0 again, even if the solution there is positive.
    This happens for overshooting steps, e.g. in low-sensitivity regions
    (axial ends of the scanner) at low counts.  The floor (default
    :math:`10^{-3}` of the mean) keeps every voxel movable; it is in the
    spirit of EM-type algorithms with positive contamination, whose iterates
    stay positive.  ``rel_floor=0`` disables it.

    **Curvature.**  For a stable step size of 1, :math:`c` should majorize
    the prior: :meth:`.C2Function.separable_majorizer_curvature` (e.g. of
    :class:`RelativeDifferencePrior` or a :class:`C2AffineObjective` of
    :class:`LogCosh`).  :math:`2\\,\\operatorname{diag}(H)` is not a majorizer
    and can be orders of magnitude too small at edges, see
    :ref:`sphx_glr_auto_examples_03_algorithms_03_run_majorizer_curvature.py`.

    Parameters
    ----------
    x : Array
        Current (non-negative) image.
    adjoint_ones : Array
        Sensitivity image :math:`A^T 1`.
    curvature : C2Function, callable or None, optional
        Prior: a :class:`C2Function` (its
        :meth:`~C2Function.separable_majorizer_curvature` is used) or a
        callable returning the curvature for an image (e.g.
        ``lambda x: 2 * prior.hessian_diag(x)``).  ``None``: no prior.
    rel_floor : float, optional
        :math:`\\delta \\geq 0` (default :math:`10^{-3}`).
    mask : Array or None, optional
        Boolean mask of the voxels to update (e.g. the field of view).
        Default: voxels with :math:`A^T 1 > 0`.  :math:`D` is 0 outside.

    Returns
    -------
    Array
        :math:`D`, same shape as ``x``.
    """
    xp = get_namespace(x)
    if rel_floor < 0:
        raise ValueError("rel_floor must be >= 0")
    if mask is None:
        mask = adjoint_ones > 0
    zero = xp.zeros_like(x)
    if rel_floor > 0:
        num = xp.sum(xp.where(mask, xp.ones_like(x), zero))
        mean = xp.sum(xp.where(mask, x, zero)) / xp.maximum(num, xp.ones_like(num))
        xf = xp.maximum(x, rel_floor * mean)
    else:
        xf = x
    if curvature is None:
        denom = adjoint_ones
    else:
        if isinstance(curvature, C2Function):
            c_fun = curvature.separable_majorizer_curvature
        elif isinstance(curvature, C1Function):
            raise TypeError(
                "curvature must be a C2Function (its separable_majorizer_curvature "
                f"is used) or a callable x -> c(x), got {type(curvature).__name__}"
            )
        else:
            c_fun = curvature
        denom = adjoint_ones + c_fun(xf) * xf
    ok = mask & (denom > 0)
    return xp.where(ok, xf / xp.where(ok, denom, xp.ones_like(denom)), zero)
