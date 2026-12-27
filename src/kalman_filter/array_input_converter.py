"""Conversion of user input into validated float arrays."""

from __future__ import annotations

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike


class ArrayInputConverter:
    """Conversion of user input and of user function results into validated float64 arrays."""

    @staticmethod
    def vector(value: ArrayLike, name: str, dimension: int | None = None) -> Float64Array:
        """
        Convert ``value`` into a 1-D float64 copy and check its length.

        Scalars, 1-D arrays, and row or column vectors are accepted.

        Parameters
        ----------
        value : ArrayLike
            The input.
        name : str
            Name of the input in error messages.
        dimension : int | None
            Required length, or ``None`` for any length.

        Returns
        -------
        Float64Array
            The vector.

        Raises
        ------
        ValueError
            If ``value`` is a matrix with more than one row and column, or has the wrong length.
        """
        array = np.array(value, dtype=np.float64)
        if sum(1 for size in array.shape if size != 1) > 1:
            raise ValueError(f"{name} must be a vector, got shape {array.shape}")
        vector = array.reshape(-1)
        if dimension is not None and vector.shape[0] != dimension:
            raise ValueError(f"{name} must have length {dimension}, got {vector.shape[0]}")
        return vector

    @staticmethod
    def matrix(value: ArrayLike, name: str, shape: tuple[int, int] | None = None) -> Float64Array:
        """
        Convert ``value`` into a 2-D float64 copy and check its shape.

        Parameters
        ----------
        value : ArrayLike
            The input.
        name : str
            Name of the input in error messages.
        shape : tuple[int, int] | None
            Required shape, or ``None`` for any 2-D shape.

        Returns
        -------
        Float64Array
            The matrix.

        Raises
        ------
        ValueError
            If ``value`` is not 2-D or has another shape.
        """
        matrix = np.array(value, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError(f"{name} must be 2-D, got {matrix.ndim}-D")
        if shape is not None and matrix.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {matrix.shape}")
        return matrix

    @staticmethod
    def returned(
        value: ArrayLike, name: str, shape: tuple[int, ...], is_batch: bool = False
    ) -> Float64Array:
        """
        Convert the return value of a user-supplied function into a float array of ``shape``.

        Parameters
        ----------
        value : ArrayLike
            The returned value.
        name : str
            Name of the function in error messages.
        shape : tuple[int, ...]
            Required shape.
        is_batch : bool
            Whether the function was given a batch of rows, so the error message
            suggests ``is_vectorized=False``, the usual cause.

        Returns
        -------
        Float64Array
            The array.

        Raises
        ------
        ValueError
            If the value has another shape.
        """
        array = np.asarray(value, dtype=np.float64)
        if array.shape != shape:
            hint = (
                "; if it does not accept a batch of rows, pass is_vectorized=False"
                if is_batch
                else ""
            )
            raise ValueError(f"{name} returned shape {array.shape}, expected {shape}{hint}")
        return array

    @staticmethod
    def read_only(array: Float64Array) -> Float64Array:
        """
        Mark ``array`` as read-only.

        Parameters
        ----------
        array : Float64Array
            The array.

        Returns
        -------
        Float64Array
            The same array.
        """
        array.flags.writeable = False
        return array
