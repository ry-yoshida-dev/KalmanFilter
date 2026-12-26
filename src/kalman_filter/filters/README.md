# filters

## Overview

Kalman-type filters. Each filter holds its estimate `x`, `P` and the matrices of its latest step (`F`, `Q`, `H`, `R`, `y`, `S`, `K`) as attributes. `KalmanFilter` is abstract and implements the shared update and missing-data handling; its implementations define how the estimate is propagated through the models. Each implementation is driven by a frozen settings dataclass registered under a `KalmanFilterMethod`, so a config section of a method and its settings builds any of them.

## Components

| Component | Description |
| --------- | ----------- |
| [`kalman_filter.py`](./kalman_filter.py) | Abstract filter (`KalmanFilter`) |
| [`settings.py`](./settings.py) | Abstract settings shared by every method (`KalmanFilterSettings`) |
| [`method.py`](./method.py) | Filter selected by name (`KalmanFilterMethod`) |
| [`method_config.py`](./method_config.py) | Method and settings as written in a config section, building the filter (`KalmanFilterMethodConfig`) |
| [`methods/`](./methods/README.md) | Linear, extended, unscented, and the iterated variants, each with its settings |
| [`propagation.py`](./propagation.py) | Prior produced by one prediction (`Propagation`), passed from subclasses to `KalmanFilter` |
| [`projection.py`](./projection.py) | Predicted measurement as an affine model of the state (`Projection`), passed from subclasses to `KalmanFilter` |
| [`covariance_update.py`](./covariance_update.py) | Joseph or standard covariance update (`CovarianceUpdate`) |
| [`sigma_points/`](./sigma_points/README.md) | Sigma point schemes of the unscented filters |
| [`batch/`](./batch/README.md) | Linear Kalman filter steps vectorized over many independent estimates |

## Examples

```python
settings = UnscentedKalmanFilterSettings(fading_memory_factor=1.02)
kf = UnscentedKalmanFilter(motion, sensor, x=[0.0, 0.0], P=[1.0, 1.0], settings=settings)
kf.predict(dt=0.1)
kf.update([0.2])
kf.x, kf.P, kf.F, kf.Q, kf.H, kf.R, kf.y, kf.S, kf.K
kf.x["x"] = 0.5  # element writes change the estimate
kf.P *= 2.0  # x and P can be replaced at any time
```
