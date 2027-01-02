"""Tests for reading, checking, and factoring covariances."""

from __future__ import annotations

import numpy as np
import pytest

from kalman_filter.covariance_operations import CovarianceOperations


def test_scalar_and_variances_become_diagonal_matrices() -> None:
    assert np.array_equal(CovarianceOperations.parse(2.0, "R"), [[2.0]])
    assert np.array_equal(CovarianceOperations.parse([1.0, 2.0], "R"), [[1.0, 0.0], [0.0, 2.0]])


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (np.ones((2, 3)), "square"),
        (np.ones((2, 2, 2)), "square"),
        (np.eye(3), "dimension 2, got 3"),
        ([1.0, np.nan], "finite"),
        ([1.0, np.inf], "finite"),
        ([[1.0, 0.5], [0.4, 1.0]], "symmetric"),
        ([1.0, -1e-12], "non-negative"),
        ([[1.0, 2.0], [2.0, 1.0]], "semi-definite, got eigenvalue -1"),
    ],
)
def test_invalid_covariances_are_rejected(value: list[float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CovarianceOperations.parse(value, "R", 2)


def test_rounding_errors_are_tolerated() -> None:
    covariance = np.array([[1.0, 1.0 + 1e-15], [1.0, 1.0]])
    assert np.array_equal(CovarianceOperations.parse(covariance, "R"), covariance)


@pytest.mark.parametrize(
    "covariance",
    [
        np.array([[4.0, 2.0], [2.0, 3.0]]),
        np.array([[1.0, 1.0], [1.0, 1.0]]),
        np.diag([2.0, 0.0, 3.0]),
        np.zeros((2, 2)),
    ],
    ids=["definite", "rank one", "known component", "zero"],
)
def test_square_root_gives_the_covariance_back(covariance: np.ndarray) -> None:
    root = CovarianceOperations.square_root(covariance)
    assert np.allclose(root @ root.T, covariance, atol=1e-12)


def test_indefinite_matrix_has_no_square_root() -> None:
    with pytest.raises(np.linalg.LinAlgError, match="semi-definite"):
        CovarianceOperations.square_root(np.array([[1.0, 2.0], [2.0, 1.0]]))
