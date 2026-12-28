# kalman_filter

## Overview

Package root. Models describe the system, and filters hold the estimate and every matrix of their latest step as attributes. Everything public is re-exported from [`__init__.py`](./__init__.py).

## Components

| Component | Description |
| --------- | ----------- |
| [`array_input_converter.py`](./array_input_converter.py) | Conversion of user input and user function results into validated arrays (`ArrayInputConverter`) |
| [`covariance_operations.py`](./covariance_operations.py) | Covariance parsing, validation, symmetrization, and square roots (`CovarianceOperations`) |
| [`models/`](./models/README.md) | Motion and measurement models |
| [`parameters/`](./parameters/README.md) | One container per filter parameter (`StateVector`, `ErrorCovarianceMatrix`, `KalmanGain`, ...) |
| [`config/`](./config/README.md) | YAML presets of every filter method, sigma point scheme, and the batched filter |
| [`filters/`](./filters/README.md) | Kalman, extended, unscented, and iterated filters, and the batched linear filter |
