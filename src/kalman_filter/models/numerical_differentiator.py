"""Finite-difference Jacobian of batch-capable functions."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from array_type import Float64Array

# Balances truncation (O(h^2)) and rounding (O(eps / h)) error of central differences.
_FINITE_DIFFERENCE_STEP: float = float(np.cbrt(np.finfo(np.float64).eps))


class NumericalDifferentiator:
    """Central-difference Jacobians, the default linearization of models without an analytic one."""

    @staticmethod
    def central_difference(
        function: Callable[[Float64Array], Float64Array],
        point: Float64Array,
        add: Callable[[Float64Array, Float64Array], Float64Array],
        difference: Callable[[Float64Array, Float64Array], Float64Array],
    ) -> Float64Array:
        """
        Central-difference Jacobian of a batch-capable function.

        ``function`` must map ``(k, n)`` inputs to ``(k, m)`` outputs, so all
        ``2n`` perturbed points are evaluated in a single call. Inputs are perturbed
        with ``add`` and outputs compared with ``difference``, so the Jacobian is
        taken with respect to the state arithmetic of the model (wrapped angles,
        rotations) rather than plain vector arithmetic.

        Parameters
        ----------
        function : Callable[[Float64Array], Float64Array]
            The function to differentiate.
        point : Float64Array
            Linearization point with shape ``(n,)``.
        add : Callable[[Float64Array, Float64Array], Float64Array]
            Applies increments to inputs.
        difference : Callable[[Float64Array, Float64Array], Float64Array]
            Difference of outputs.

        Returns
        -------
        Float64Array
            The ``(m, n)`` Jacobian.
        """
        dimension = point.shape[0]
        steps = _FINITE_DIFFERENCE_STEP * np.maximum(1.0, np.abs(point))
        offsets = np.diag(steps)
        increments = np.concatenate([offsets, -offsets], axis=0)
        perturbed = add(np.tile(point, (2 * dimension, 1)), increments)
        values = function(perturbed)
        forward = values[:dimension]
        backward = values[dimension:]
        jacobian: Float64Array = (difference(forward, backward) / (2.0 * steps[:, None])).T
        return jacobian
