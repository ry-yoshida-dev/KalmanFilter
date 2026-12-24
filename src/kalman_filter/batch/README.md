# batch

## Overview

Linear Kalman filter steps applied to many independent estimates in one vectorized call, for workloads such as multi-object tracking where every object has its own filter. `BatchLinearKalmanFilter` holds no estimate: the caller keeps the states `(N, n)` and covariances `(N, n, n)` and passes any subset of rows to each step. Matrices are shared by all rows or given one per row, and NaN measurement components are treated as unobserved per row.

## Components

| Component | Description |
| --------- | ----------- |
| [`linear_kalman_filter.py`](./linear_kalman_filter.py) | Vectorized predict, project, and update (`BatchLinearKalmanFilter`) |
| [`estimate.py`](./estimate.py) | States and covariances returned by a step (`BatchEstimate`) |
| [`projection.py`](./projection.py) | Predicted measurements, innovation covariances, and Mahalanobis gating distances (`BatchProjection`) |

## Examples

```python
kf = BatchLinearKalmanFilter()
prior = kf.predict(x, P, F, Q)  # F, Q: (n, n) or (N, n, n)
gating = kf.project(prior.x, prior.P, H, R).squared_mahalanobis(candidates)  # (N, M)
posterior = kf.update(prior.x[rows], prior.P[rows], z, H, R)
```
