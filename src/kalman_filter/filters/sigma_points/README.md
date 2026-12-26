# sigma_points

## Overview

Sigma point placement for the unscented filters. A scheme defines weighted points for the standard normal distribution and maps them to any covariance. Each scheme registers under a `SigmaPointMethod`, so a config section of a method and its parameters builds it.

## Components

| Component | Description |
| --------- | ----------- |
| [`scheme.py`](./scheme.py) | Abstract sigma point placement (`SigmaPointScheme`) |
| [`schemes/`](./schemes/README.md) | Merwe-scaled, cubature (third and fifth degree), and Gauss-Hermite sigma points |
| [`method.py`](./method.py) | Scheme selected by name (`SigmaPointMethod`) |
| [`scheme_config.py`](./scheme_config.py) | Method and parameters of a scheme as written in a config section (`SigmaPointSchemeConfig`) |
| [`points.py`](./points.py) | Weighted sigma point set (`SigmaPoints`) |
