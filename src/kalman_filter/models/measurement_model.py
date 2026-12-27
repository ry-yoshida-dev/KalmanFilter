"""Abstract measurement (observation) model."""

from __future__ import annotations

import operator
from abc import ABC, abstractmethod
from collections.abc import Callable

from array_type import Float64Array

from .numerical_differentiator import NumericalDifferentiator

type StateAddition = Callable[[Float64Array, Float64Array], Float64Array]


class MeasurementModel(ABC):
    """
    Measurement model ``z = h(x) + v``, ``v ~ N(0, R)``.

    ``measure`` accepts a single state ``(n,)`` or a batch ``(k, n)`` and
    returns ``(m,)`` or ``(k, m)``.
    """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Number of measurement components ``m``."""

    @abstractmethod
    def measure(self, states: Float64Array) -> Float64Array:
        """
        Map states to expected measurements without noise.

        Parameters
        ----------
        states : Float64Array
            States with shape ``(n,)`` or ``(k, n)``.

        Returns
        -------
        Float64Array
            Expected measurements with shape ``(m,)`` or ``(k, m)``.
        """

    def jacobian(self, mean: Float64Array, add: StateAddition = operator.add) -> Float64Array:
        """
        Jacobian ``dh/dx`` at ``mean`` with shape ``(m, n)``.

        The derivative is taken with respect to the increment ``d`` in
        ``add(mean, d)``; filters pass :meth:`MotionModel.add`, so the Jacobian
        matches the error state the covariance describes (e.g. a rotation
        increment rather than a change of rotation-vector coordinates). The
        default uses central finite differences; override it when an analytic
        Jacobian is available.

        Parameters
        ----------
        mean : Float64Array
            Linearization point with shape ``(n,)``.
        add : StateAddition
            State addition ``(states, increments) -> states``; plain addition by default.
        """
        return NumericalDifferentiator.central_difference(
            function=self.measure, point=mean, add=add, difference=self.residual
        )

    @abstractmethod
    def noise_covariance(self, mean: Float64Array) -> Float64Array:
        """
        Measurement noise covariance ``R`` with shape ``(m, m)``.

        Parameters
        ----------
        mean : Float64Array
            Current state mean, for state-dependent noise.
        """

    def residual(self, measurements: Float64Array, reference: Float64Array) -> Float64Array:
        """
        Difference ``measurements - reference`` in measurement space.

        Override it to wrap angular components.
        """
        return measurements - reference

    def mean(self, measurements: Float64Array, weights: Float64Array) -> Float64Array:
        """
        Weighted mean of measurements with shape ``(k, m)``.

        Override it to average angular components on the circle.
        """
        result: Float64Array = weights @ measurements
        return result
