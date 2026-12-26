# config

## Overview

YAML presets holding every setting at its default, laid out like [filters/](../filters/README.md). Presets of `filters/methods/` name a `KalmanFilterMethod` and its settings and are built by `KalmanFilterMethodConfig`; presets of `filters/sigma_points/schemes/` name a `SigmaPointMethod` and its parameters and are built by `SigmaPointSchemeConfig`, or pasted into the `sigma_point_scheme` of an unscented preset; the `filters/batch/` preset holds the fields of `BatchLinearKalmanFilter`. Copy a preset into an application config to change it.

## Components

| Component | Presets |
| --------- | ------- |
| [filters/methods/](./filters/methods) | `linear`, `extended`, `iterated_extended`, `unscented`, `iterated_unscented` |
| [filters/sigma_points/schemes/](./filters/sigma_points/schemes) | `merwe_scaled`, `cubature`, `fifth_degree_cubature`, `gauss_hermite` |
| [filters/batch/](./filters/batch) | `linear` |

## Examples

```yaml
tracking_filter:
  method: unscented
  parameters:
    fading_memory_factor: 1.02
    sigma_point_scheme:
      method: cubature
```

```python
config = DictConfigHandler(cfg).build_dataclass(KalmanFilterMethodConfig, "tracking_filter")
kf = config.build_filter(motion, sensor, x, P)
```
