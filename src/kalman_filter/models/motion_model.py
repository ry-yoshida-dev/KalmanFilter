"""Abstract motion (process) model."""

from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array

from .numerical_differentiator import NumericalDifferentiator
from .state_layout import StateLayout


class MotionModel(ABC):
    """
    Discrete-time motion model ``x_k = f(x_{k-1}, dt, u) + w``, ``w ~ N(0, Q)``.

    Every method that takes ``states`` accepts either a single state with
    shape ``(n,)`` or a batch with shape ``(k, n)`` and returns an array with
    the same leading shape. Filters rely on this to evaluate sigma points and
    finite differences in one vectorized call.
    """

    @property
    @abstractmethod
    def layout(self) -> StateLayout:
        """Names of the state variables."""

    @property
    def dimension(self) -> int:
        """Number of state variables ``n``."""
        return self.layout.dimension

    @abstractmethod
    def transition(
        self, states: Float64Array, dt: float, control: Float64Array | None = None
    ) -> Float64Array:
        """
        Propagate states through ``f`` without noise.

        Parameters
        ----------
        states : Float64Array
            States with shape ``(n,)`` or ``(k, n)``.
        dt : float
            Time step.
        control : Float64Array | None
            Control input ``u``, or ``None`` when there is none.

        Returns
        -------
        Float64Array
            Propagated states with the same shape as ``states``.
        """

    def jacobian(
        self, mean: Float64Array, dt: float, control: Float64Array | None = None
    ) -> Float64Array:
        """
        Jacobian ``df/dx`` at ``mean`` with shape ``(n, n)``.

        The default uses central finite differences; override it when an
        analytic Jacobian is available.
        """
        return NumericalDifferentiator.central_difference(
            function=lambda points: self.transition(points, dt, control),
            point=mean,
            add=self.add,
            difference=self.residual,
        )

    @abstractmethod
    def process_noise(self, mean: Float64Array, dt: float) -> Float64Array:
        """
        Process noise covariance ``Q`` for a step of length ``dt``.

        Parameters
        ----------
        mean : Float64Array
            Current state mean with shape ``(n,)``, for state-dependent noise.
        dt : float
            Time step.

        Returns
        -------
        Float64Array
            Covariance with shape ``(n, n)``.
        """

    def residual(self, states: Float64Array, reference: Float64Array) -> Float64Array:
        """
        Difference ``states - reference`` in state space.

        Override it, together with :meth:`add`, to wrap angular components.
        """
        return states - reference

    def add(self, states: Float64Array, increments: Float64Array) -> Float64Array:
        """
        Apply increments to states; the inverse of :meth:`residual`.

        Filters place sigma points and apply corrections with it, so
        ``residual(add(x, d), x) == d`` must hold. Override it to wrap angular components
        back into their range.
        """
        return states + increments

    def mean(self, states: Float64Array, weights: Float64Array) -> Float64Array:
        """
        Weighted mean of states with shape ``(k, n)``.

        Override it to average angular components on the circle.
        """
        result: Float64Array = weights @ states
        return result
