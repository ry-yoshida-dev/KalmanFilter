"""Arithmetic of angles in radians."""

from __future__ import annotations

import numpy as np
from array_type import Float64Array


class AngleOperations:
    """Wrapping and averaging of angles in radians for models with angular components."""

    @staticmethod
    def wrap(angle: Float64Array) -> Float64Array:
        """
        Wrap angles into ``[-pi, pi)``.

        Parameters
        ----------
        angle : Float64Array
            Angles in radians.

        Returns
        -------
        Float64Array
            The wrapped angles.
        """
        return np.mod(angle + np.pi, 2.0 * np.pi) - np.pi

    @staticmethod
    def circular_mean(angles: Float64Array, weights: Float64Array) -> Float64Array:
        """
        Weighted circular mean of angles along the first axis.

        Parameters
        ----------
        angles : Float64Array
            Angles in radians with shape ``(k, ...)``.
        weights : Float64Array
            Weights with shape ``(k,)``.

        Returns
        -------
        Float64Array
            The mean direction in ``[-pi, pi]``.
        """
        sine: Float64Array = weights @ np.sin(angles)
        cosine: Float64Array = weights @ np.cos(angles)
        return np.arctan2(sine, cosine)
