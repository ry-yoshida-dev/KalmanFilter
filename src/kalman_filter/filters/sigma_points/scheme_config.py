"""Sigma point scheme as written in a config section."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from typing import override

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator

from .method import SigmaPointMethod
from .scheme import SigmaPointScheme


@dataclass(frozen=True, eq=False)
class SigmaPointSchemeConfig:
    """
    A sigma point method and its parameters, as written in a config section.

    Builds from a section such as ``{method: gauss_hermite, parameters: {order: 5}}``
    through DataclassInitializer or DictConfigHandler. The scheme is validated on
    construction, and two configs are equal when they build equal schemes.

    Attributes
    ----------
    method : SigmaPointMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's scheme; missing fields take their defaults.

    Raises
    ------
    TypeError
        If ``method`` is not a ``SigmaPointMethod`` or a parameter has the wrong type.
    ValueError
        If ``parameters`` names an unknown field or holds an invalid value.
    """

    method: SigmaPointMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_instances(SigmaPointMethod, method=self.method)
        _ = self.build_scheme()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SigmaPointSchemeConfig):
            return NotImplemented
        return self.build_scheme() == other.build_scheme()

    @classmethod
    def from_scheme(cls, scheme: SigmaPointScheme) -> SigmaPointSchemeConfig:
        """
        Config that builds a scheme equal to ``scheme``.

        Parameters
        ----------
        scheme : SigmaPointScheme
            A registered scheme.

        Returns
        -------
        SigmaPointSchemeConfig
            The config.
        """
        parameters: dict[str, object | None] = (
            {item.name: getattr(scheme, item.name) for item in fields(scheme)}
            if is_dataclass(scheme)
            else {}
        )
        return cls(scheme.method, parameters)

    def build_scheme(self) -> SigmaPointScheme:
        """
        Build the scheme of the method.

        Returns
        -------
        SigmaPointScheme
            The scheme.
        """
        return DataclassInitializer.build(SigmaPointScheme.type_of(self.method), self.parameters)
