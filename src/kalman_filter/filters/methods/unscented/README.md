# unscented

## Overview

Unscented (sigma point) Kalman filter; the cubature or Gauss-Hermite Kalman filter with the matching sigma point scheme, and the settings that drive it.

## Components

| Component | Description |
| --------- | ----------- |
| [`kalman_filter.py`](./kalman_filter.py) | The filter (`UnscentedKalmanFilter`) |
| [`settings.py`](./settings.py) | Its settings (`UnscentedKalmanFilterSettings`) |
| [`moments.py`](./moments.py) | Output moments of the unscented transform (`TransformedMoments`) |
