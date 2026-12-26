"""Sigma point schemes that can be selected by name."""

from __future__ import annotations

from enum import Enum


class SigmaPointMethod(Enum):
    """
    Sigma point scheme, written by value in a config section.

    Attributes
    ----------
    MERWE_SCALED
        Scaled unscented transform with ``2n + 1`` points.
    CUBATURE
        Third-degree spherical-radial cubature with ``2n`` points.
    FIFTH_DEGREE_CUBATURE
        Fifth-degree spherical-radial cubature with ``2n^2 + 1`` points.
    GAUSS_HERMITE
        Tensor-product Gauss-Hermite quadrature with ``order^n`` points.
    """

    MERWE_SCALED = "merwe_scaled"
    CUBATURE = "cubature"
    FIFTH_DEGREE_CUBATURE = "fifth_degree_cubature"
    GAUSS_HERMITE = "gauss_hermite"
