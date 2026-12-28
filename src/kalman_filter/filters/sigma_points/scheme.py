"""Abstract sigma point selection scheme."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from array_type import Float64Array

from ...covariance_operations import CovarianceOperations
from .method import SigmaPointMethod
from .points import SigmaPoints


class SigmaPointScheme(ABC):
    """
    Rule for placing and weighting sigma points around a Gaussian.

    A scheme defines its points for the standard normal distribution; they are
    mapped to any covariance ``P`` with a square root ``L L^T = P``.

    Each concrete subclass names its method in the class statement, such as
    ``class CubatureSigmaPointScheme(SigmaPointScheme, method=SigmaPointMethod.CUBATURE)``,
    which registers it so that the scheme type of a method can be looked up.

    Attributes
    ----------
    method : SigmaPointMethod
        The method the scheme implements.
    """

    method: ClassVar[SigmaPointMethod]
    _types: ClassVar[dict[SigmaPointMethod, type[SigmaPointScheme]]] = {}

    def __init_subclass__(cls, *, method: SigmaPointMethod) -> None:
        """Register the subclass under its method."""
        super().__init_subclass__()
        if method in SigmaPointScheme._types:
            raise TypeError(f"{method.value} already has a sigma point scheme")
        cls.method = method
        SigmaPointScheme._types[method] = cls

    @staticmethod
    def type_of(method: SigmaPointMethod) -> type[SigmaPointScheme]:
        """
        Get the scheme type of a method.

        Parameters
        ----------
        method : SigmaPointMethod
            The method.

        Returns
        -------
        type[SigmaPointScheme]
            The registered scheme type.
        """
        return SigmaPointScheme._types[method]

    def generate(self, covariance: Float64Array) -> SigmaPoints:
        """
        Sigma points for a Gaussian with ``covariance``, as offsets from its mean.

        Parameters
        ----------
        covariance : Float64Array
            Covariance with shape ``(n, n)``.

        Raises
        ------
        numpy.linalg.LinAlgError
            If the covariance is not positive semi-definite.
        ValueError
            If the scheme is not defined for the dimension of ``covariance``.
        """
        square_root = CovarianceOperations.square_root(covariance)
        standard = self.standard_points(covariance.shape[0])
        return SigmaPoints(
            offsets=standard.offsets @ square_root.T,
            mean_weights=standard.mean_weights,
            covariance_weights=standard.covariance_weights,
        )

    @abstractmethod
    def standard_points(self, dimension: int) -> SigmaPoints:
        """
        Sigma points of the ``dimension``-variate standard normal distribution.

        Raises
        ------
        ValueError
            If the scheme is not defined for ``dimension``.
        """
