"""Kalman filter method as written in a config section."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ..models import MeasurementModel, MotionModel
from .kalman_filter import KalmanFilter
from .method import KalmanFilterMethod
from .methods import (
    ExtendedKalmanFilter,
    ExtendedKalmanFilterSettings,
    IteratedExtendedKalmanFilter,
    IteratedExtendedKalmanFilterSettings,
    IteratedUnscentedKalmanFilter,
    IteratedUnscentedKalmanFilterSettings,
    LinearKalmanFilter,
    LinearKalmanFilterSettings,
    UnscentedKalmanFilter,
    UnscentedKalmanFilterSettings,
)
from .settings import KalmanFilterSettings


@dataclass(frozen=True, eq=False)
class KalmanFilterMethodConfig:
    """
    A Kalman filter method and its settings, as written in a config section.

    Builds from a section such as ``{method: unscented, parameters: {fading_memory_factor: 1.02}}``
    through DataclassInitializer or DictConfigHandler. The settings are validated on
    construction, and two configs are equal when they build equal settings.

    Attributes
    ----------
    method : KalmanFilterMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's settings; missing fields take their defaults.

    Raises
    ------
    TypeError
        If ``method`` is not a ``KalmanFilterMethod`` or a parameter has the wrong type.
    ValueError
        If ``parameters`` names an unknown field or holds an invalid value.
    """

    method: KalmanFilterMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_instances(KalmanFilterMethod, method=self.method)
        _ = self.build_settings()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KalmanFilterMethodConfig):
            return NotImplemented
        return self.build_settings() == other.build_settings()

    def build_settings(self) -> KalmanFilterSettings:
        """
        Build the settings of the method.

        Returns
        -------
        KalmanFilterSettings
            The settings.
        """
        return DataclassInitializer.build(
            KalmanFilterSettings.type_of(self.method), self.parameters
        )

    def build_filter(
        self,
        motion_model: MotionModel,
        measurement_model: MeasurementModel,
        x: ArrayLike,
        P: ArrayLike,
    ) -> KalmanFilter:
        """
        Build a filter of the method.

        Parameters
        ----------
        motion_model : MotionModel
            Process model.
        measurement_model : MeasurementModel
            Default sensor model.
        x : ArrayLike
            Initial state with shape ``(n,)``.
        P : ArrayLike
            Initial covariance with shape ``(n, n)``, or its diagonal.

        Returns
        -------
        KalmanFilter
            The filter.

        Raises
        ------
        TypeError
            If the method is linear and a model is not.
        """
        settings = self.build_settings()
        match settings:
            case LinearKalmanFilterSettings():
                return LinearKalmanFilter(motion_model, measurement_model, x, P, settings)
            case IteratedExtendedKalmanFilterSettings():
                return IteratedExtendedKalmanFilter(motion_model, measurement_model, x, P, settings)
            case ExtendedKalmanFilterSettings():
                return ExtendedKalmanFilter(motion_model, measurement_model, x, P, settings)
            case IteratedUnscentedKalmanFilterSettings():
                return IteratedUnscentedKalmanFilter(
                    motion_model, measurement_model, x, P, settings
                )
            case UnscentedKalmanFilterSettings():
                return UnscentedKalmanFilter(motion_model, measurement_model, x, P, settings)
            case _:
                raise TypeError(f"no filter is registered for {type(settings).__name__}")
