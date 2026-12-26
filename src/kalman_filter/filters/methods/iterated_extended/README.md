# iterated_extended

## Overview

Iterated extended Kalman filter (IEKF): a Gauss-Newton update that relinearizes at the posterior, and the settings that drive it.

## Components

| Component | Description |
| --------- | ----------- |
| [`kalman_filter.py`](./kalman_filter.py) | The filter (`IteratedExtendedKalmanFilter`) |
| [`settings.py`](./settings.py) | Its settings (`IteratedExtendedKalmanFilterSettings`) |
