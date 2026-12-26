# sigma_points

## Overview

Sigma point placement for the unscented filters. A scheme defines weighted points for the standard normal distribution and maps them to any covariance.

## Components

| Component | Description |
| --------- | ----------- |
| [`scheme.py`](./scheme.py) | Abstract sigma point placement (`SigmaPointScheme`) |
| [`schemes/`](./schemes/README.md) | Merwe-scaled, cubature (third and fifth degree), and Gauss-Hermite sigma points |
| [`points.py`](./points.py) | Weighted sigma point set (`SigmaPoints`) |
