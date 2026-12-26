"""Settings of a Kalman filter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from parameter_validator import ParameterValidator

from .method import KalmanFilterMethod


@dataclass(frozen=True)
class KalmanFilterSettings:
    """
    Settings that drive a Kalman filter, shared by every method; abstract.

    Each concrete subclass names its method in the class statement, such as
    ``method=KalmanFilterMethod.EXTENDED`` after its bases, which registers it
    so that the settings type of a method can be looked up.

    Attributes
    ----------
    fading_memory_factor : float
        ``alpha >= 1``; the covariance is multiplied by ``alpha^2`` before each
        prediction so old measurements are forgotten faster. ``1`` gives the
        standard filter.
    method : KalmanFilterMethod
        The method these settings configure.

    Raises
    ------
    TypeError
        If the class is instantiated itself, or ``fading_memory_factor`` is not a real number.
    ValueError
        If ``fading_memory_factor`` is not finite or smaller than 1.
    """

    method: ClassVar[KalmanFilterMethod]
    _types: ClassVar[dict[KalmanFilterMethod, type[KalmanFilterSettings]]] = {}

    fading_memory_factor: float = 1.0

    def __init_subclass__(cls, *, method: KalmanFilterMethod) -> None:
        """Register the subclass under its method."""
        super().__init_subclass__()
        if method in KalmanFilterSettings._types:
            raise TypeError(f"{method.value} already has settings")
        cls.method = method
        KalmanFilterSettings._types[method] = cls

    def __post_init__(self) -> None:
        """Validate the fields."""
        if type(self) is KalmanFilterSettings:
            raise TypeError("KalmanFilterSettings is abstract; use the settings of a method")
        ParameterValidator.require_finite_numbers(fading_memory_factor=self.fading_memory_factor)
        if self.fading_memory_factor < 1.0:
            raise ValueError(f"fading_memory_factor must be >= 1, got {self.fading_memory_factor}")

    @staticmethod
    def type_of(method: KalmanFilterMethod) -> type[KalmanFilterSettings]:
        """
        Get the settings type of a method.

        Parameters
        ----------
        method : KalmanFilterMethod
            The method.

        Returns
        -------
        type[KalmanFilterSettings]
            The registered settings type.
        """
        return KalmanFilterSettings._types[method]
