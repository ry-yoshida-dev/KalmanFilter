"""Tests for the batched linear Kalman filter."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from kalman_filter import (
    BatchEstimate,
    BatchLinearKalmanFilter,
    BatchProjection,
    CovarianceUpdate,
    Float64Array,
    LinearKalmanFilter,
    LinearKalmanFilterSettings,
    LinearMeasurementModel,
    LinearMotionModel,
)

_ROWS = 5
_DIMENSION = 4
_MEASUREMENT_DIMENSION = 2


def _random_covariances(rng: np.random.Generator, rows: int, dimension: int) -> Float64Array:
    factors = rng.normal(size=(rows, dimension, dimension))
    covariances: Float64Array = factors @ np.swapaxes(factors, -1, -2) + np.eye(dimension)
    return covariances


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.mark.parametrize("covariance_update", list(CovarianceUpdate))
def test_matches_linear_filter_row_by_row(
    rng: np.random.Generator, covariance_update: CovarianceUpdate
) -> None:
    x = rng.normal(size=(_ROWS, _DIMENSION))
    P = _random_covariances(rng, _ROWS, _DIMENSION)
    F = np.eye(_DIMENSION) + np.diag(np.ones(_DIMENSION - 2), 2)
    Q = _random_covariances(rng, _ROWS, _DIMENSION) * 0.1
    H = np.eye(_MEASUREMENT_DIMENSION, _DIMENSION)
    R = _random_covariances(rng, _ROWS, _MEASUREMENT_DIMENSION)
    z = rng.normal(size=(_ROWS, _MEASUREMENT_DIMENSION))
    z[1, 0] = np.nan
    z[2, :] = np.nan

    batch = BatchLinearKalmanFilter(covariance_update=covariance_update)
    prior = batch.predict(x, P, F, Q)
    posterior = batch.update(prior.x, prior.P, z, H, R)

    for row in range(_ROWS):
        kf = LinearKalmanFilter(
            LinearMotionModel(F, Q[row]),
            LinearMeasurementModel(H, R[row]),
            x=x[row],
            P=P[row],
            settings=LinearKalmanFilterSettings(covariance_update=covariance_update),
        )
        kf.predict()
        np.testing.assert_allclose(prior.x[row], kf.x.value)
        np.testing.assert_allclose(prior.P[row], kf.P.value)
        kf.update(z[row])
        np.testing.assert_allclose(posterior.x[row], kf.x.value, atol=1e-10)
        np.testing.assert_allclose(posterior.P[row], kf.P.value, atol=1e-10)


def test_row_without_measurement_keeps_prior(rng: np.random.Generator) -> None:
    x = rng.normal(size=(2, _DIMENSION))
    P = _random_covariances(rng, 2, _DIMENSION)
    z = np.array([[np.nan, np.nan], [0.5, 0.5]])
    posterior = BatchLinearKalmanFilter().update(
        x, P, z, np.eye(_MEASUREMENT_DIMENSION, _DIMENSION), np.eye(_MEASUREMENT_DIMENSION)
    )
    np.testing.assert_allclose(posterior.x[0], x[0])
    np.testing.assert_allclose(posterior.P[0], P[0])


def test_fading_memory_inflates_covariance(rng: np.random.Generator) -> None:
    x = rng.normal(size=(_ROWS, _DIMENSION))
    P = _random_covariances(rng, _ROWS, _DIMENSION)
    identity = np.eye(_DIMENSION)
    zero = np.zeros((_DIMENSION, _DIMENSION))
    prior = BatchLinearKalmanFilter(fading_memory_factor=2.0).predict(x, P, identity, zero)
    np.testing.assert_allclose(prior.P, 4.0 * P)


def test_squared_mahalanobis_matches_direct_formula(rng: np.random.Generator) -> None:
    x = rng.normal(size=(_ROWS, _DIMENSION))
    P = _random_covariances(rng, _ROWS, _DIMENSION)
    H = np.eye(_MEASUREMENT_DIMENSION, _DIMENSION)
    R = np.eye(_MEASUREMENT_DIMENSION)
    candidates = rng.normal(size=(3, _MEASUREMENT_DIMENSION))
    projection = BatchLinearKalmanFilter().project(x, P, H, R)
    distances = projection.squared_mahalanobis(candidates)
    assert distances.shape == (_ROWS, 3)
    for row in range(_ROWS):
        S = H @ P[row] @ H.T + R
        for column in range(3):
            difference = candidates[column] - H @ x[row]
            expected = float(difference @ np.linalg.inv(S) @ difference)
            assert distances[row, column] == pytest.approx(expected)


def test_rejects_mismatched_shapes(rng: np.random.Generator) -> None:
    x = rng.normal(size=(_ROWS, _DIMENSION))
    P = _random_covariances(rng, _ROWS, _DIMENSION)
    batch = BatchLinearKalmanFilter()
    with pytest.raises(ValueError, match="F must have shape"):
        batch.predict(x, P, np.eye(3), np.eye(_DIMENSION))
    with pytest.raises(ValueError, match="z must have shape"):
        batch.update(x, P, np.zeros((_ROWS, 3)), np.eye(2, _DIMENSION), np.eye(2))
    with pytest.raises(ValueError, match="infinite"):
        batch.update(x, P, np.full((_ROWS, 2), np.inf), np.eye(2, _DIMENSION), np.eye(2))
    with pytest.raises(ValueError, match="P must have shape"):
        BatchEstimate(x=x, P=P[:2])
    with pytest.raises(ValueError, match="S must have shape"):
        BatchProjection(z=np.zeros((2, 2)), S=np.zeros((3, 2, 2)))
    with pytest.raises(ValueError, match="fading_memory_factor"):
        BatchLinearKalmanFilter(fading_memory_factor=0.5)
    with pytest.raises(ValueError, match="fading_memory_factor"):
        BatchLinearKalmanFilter(fading_memory_factor=float("nan"))
    with pytest.raises(TypeError, match="covariance_update"):
        BatchLinearKalmanFilter(covariance_update=cast(CovarianceUpdate, cast(object, "joseph")))


def test_matrices_may_differ_per_row() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(_ROWS, _DIMENSION))
    covariances = _random_covariances(rng, _ROWS, _DIMENSION)
    F = rng.normal(size=(_ROWS, _DIMENSION, _DIMENSION))
    Q = _random_covariances(rng, _ROWS, _DIMENSION)
    H = rng.normal(size=(_ROWS, _MEASUREMENT_DIMENSION, _DIMENSION))
    R = _random_covariances(rng, _ROWS, _MEASUREMENT_DIMENSION)
    z = rng.normal(size=(_ROWS, _MEASUREMENT_DIMENSION))
    z[1, 0] = np.nan
    batch_filter = BatchLinearKalmanFilter()
    prior = batch_filter.predict(x, covariances, F, Q)
    posterior = batch_filter.update(prior.x, prior.P, z, H, R)
    for row in range(_ROWS):
        single = LinearKalmanFilter(
            LinearMotionModel(F[row], Q[row]),
            LinearMeasurementModel(H[row], R[row]),
            x[row],
            covariances[row],
        )
        single.predict()
        np.testing.assert_allclose(prior.x[row], single.x.value)
        np.testing.assert_allclose(prior.P[row], single.P.value)
        single.update(z[row])
        np.testing.assert_allclose(posterior.x[row], single.x.value)
        np.testing.assert_allclose(posterior.P[row], single.P.value, atol=1e-12)


def test_complete_measurements_give_the_same_posterior_in_both_forms() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(_ROWS, _DIMENSION))
    covariances = _random_covariances(rng, _ROWS, _DIMENSION)
    H = rng.normal(size=(_MEASUREMENT_DIMENSION, _DIMENSION))
    R = _random_covariances(rng, 1, _MEASUREMENT_DIMENSION)[0]
    z = rng.normal(size=(_ROWS, _MEASUREMENT_DIMENSION))
    joseph, standard = (
        BatchLinearKalmanFilter(covariance_update=form).update(x, covariances, z, H, R)
        for form in (CovarianceUpdate.JOSEPH, CovarianceUpdate.STANDARD)
    )
    np.testing.assert_allclose(joseph.x, standard.x)
    np.testing.assert_allclose(joseph.P, standard.P, atol=1e-12)


def test_rejects_arrays_of_other_ranks() -> None:
    batch_filter = BatchLinearKalmanFilter()
    F = np.eye(2)
    with pytest.raises(ValueError, match="x must have shape"):
        batch_filter.predict(np.zeros(2), np.eye(2), F, F)
    with pytest.raises(ValueError, match="P must have shape"):
        batch_filter.predict(np.zeros((1, 2)), np.eye(2), F, F)
    with pytest.raises(ValueError, match="H must have shape"):
        batch_filter.project(np.zeros((1, 2)), np.eye(2)[None], np.ones(2), np.eye(1))
    with pytest.raises(ValueError, match="x must have shape"):
        BatchEstimate(x=np.zeros(2), P=np.eye(2)[None])
    with pytest.raises(ValueError, match="z must have shape"):
        BatchProjection(z=np.zeros(2), S=np.eye(2)[None])
    projection = BatchProjection(z=np.zeros((1, 2)), S=np.eye(2)[None])
    with pytest.raises(ValueError, match="candidates must have shape"):
        projection.squared_mahalanobis(np.zeros((1, 3)))
