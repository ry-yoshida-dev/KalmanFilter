# methods

## Overview

Implementations of `KalmanFilter`, one folder per method holding the filter and the settings dataclass that drives it. Each settings class registers under a `KalmanFilterMethod`. The iterated variants keep the prediction of their base filter and relinearize the measurement update around the posterior, which pays off for precise, strongly nonlinear sensors.

## Components

| Component | Description |
| --------- | ----------- |
| [`linear/`](./linear/README.md) | Standard Kalman filter; accepts only linear models (`LinearKalmanFilter`) |
| [`extended/`](./extended/README.md) | Jacobian linearization (`ExtendedKalmanFilter`) |
| [`iterated_extended/`](./iterated_extended/README.md) | Gauss-Newton update that relinearizes at the posterior (IEKF) (`IteratedExtendedKalmanFilter`) |
| [`unscented/`](./unscented/README.md) | Sigma point propagation; the cubature or Gauss-Hermite Kalman filter with the matching sigma point scheme (`UnscentedKalmanFilter`) |
| [`iterated_unscented/`](./iterated_unscented/README.md) | Iterated posterior linearization by statistical linear regression (IPLF) (`IteratedUnscentedKalmanFilter`) |
