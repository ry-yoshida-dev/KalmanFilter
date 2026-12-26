"""Tests for the YAML presets and the method configs that build them."""

from __future__ import annotations

from importlib.resources import files
from importlib.resources.abc import Traversable

import numpy as np
import pytest
from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from kalman_filter import (
    BatchLinearKalmanFilter,
    CubatureSigmaPointScheme,
    ExtendedKalmanFilterSettings,
    FifthDegreeCubatureSigmaPointScheme,
    GaussHermiteSigmaPointScheme,
    IteratedExtendedKalmanFilterSettings,
    IteratedUnscentedKalmanFilterSettings,
    KalmanFilterMethod,
    KalmanFilterMethodConfig,
    KalmanFilterSettings,
    KinematicMotionModel,
    LinearKalmanFilterSettings,
    LinearMeasurementModel,
    MerweScaledSigmaPointScheme,
    SigmaPointMethod,
    SigmaPointScheme,
    SigmaPointSchemeConfig,
    UnscentedKalmanFilterSettings,
)

_CONFIG: Traversable = files("kalman_filter") / "config" / "filters"

_METHOD_DEFAULTS: dict[str, KalmanFilterSettings] = {
    "linear": LinearKalmanFilterSettings(),
    "extended": ExtendedKalmanFilterSettings(),
    "iterated_extended": IteratedExtendedKalmanFilterSettings(),
    "unscented": UnscentedKalmanFilterSettings(),
    "iterated_unscented": IteratedUnscentedKalmanFilterSettings(),
}

_SCHEME_DEFAULTS: dict[str, SigmaPointScheme] = {
    "merwe_scaled": MerweScaledSigmaPointScheme(),
    "cubature": CubatureSigmaPointScheme(),
    "fifth_degree_cubature": FifthDegreeCubatureSigmaPointScheme(),
    "gauss_hermite": GaussHermiteSigmaPointScheme(),
}


def _handler(preset: Traversable) -> DictConfigHandler:
    cfg = OmegaConf.create({"section": OmegaConf.create(preset.read_text())})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg)


def _preset_names(folder: Traversable) -> list[str]:
    return sorted(
        entry.name.removesuffix(".yaml")
        for entry in folder.iterdir()
        if entry.name.endswith(".yaml")
    )


def test_every_method_has_one_preset() -> None:
    assert _preset_names(_CONFIG / "methods") == sorted(_METHOD_DEFAULTS)
    assert sorted(_METHOD_DEFAULTS) == sorted(method.value for method in KalmanFilterMethod)


@pytest.mark.parametrize("name", sorted(_METHOD_DEFAULTS))
def test_method_presets_hold_the_defaults(name: str) -> None:
    config = _handler(_CONFIG / "methods" / f"{name}.yaml").build_dataclass(
        KalmanFilterMethodConfig, "section"
    )
    assert config.method is KalmanFilterMethod(name)
    assert config.build_settings() == _METHOD_DEFAULTS[name]
    assert config == KalmanFilterMethodConfig(KalmanFilterMethod(name))


@pytest.mark.parametrize("name", sorted(_METHOD_DEFAULTS))
def test_method_presets_build_working_filters(name: str) -> None:
    motion = KinematicMotionModel.constant_velocity(["x"], noise_intensity=0.5)
    sensor = LinearMeasurementModel.from_observed_states(motion.layout, ["x"], [0.25])
    config = _handler(_CONFIG / "methods" / f"{name}.yaml").build_dataclass(
        KalmanFilterMethodConfig, "section"
    )
    kf = config.build_filter(motion, sensor, [0.0, 1.0], [1.0, 1.0])
    assert kf.settings == _METHOD_DEFAULTS[name]
    kf.predict(0.1)
    kf.update([0.2])
    assert np.all(np.isfinite(kf.x.value))


def test_every_sigma_point_method_has_one_preset() -> None:
    assert _preset_names(_CONFIG / "sigma_points" / "schemes") == sorted(_SCHEME_DEFAULTS)
    assert sorted(_SCHEME_DEFAULTS) == sorted(method.value for method in SigmaPointMethod)


@pytest.mark.parametrize("name", sorted(_SCHEME_DEFAULTS))
def test_sigma_point_presets_hold_the_defaults(name: str) -> None:
    config = _handler(_CONFIG / "sigma_points" / "schemes" / f"{name}.yaml").build_dataclass(
        SigmaPointSchemeConfig, "section"
    )
    assert config.build_scheme() == _SCHEME_DEFAULTS[name]
    assert config == SigmaPointSchemeConfig.from_scheme(_SCHEME_DEFAULTS[name])


def test_batch_preset_holds_the_defaults() -> None:
    batch = _handler(_CONFIG / "batch" / "linear.yaml").build_dataclass(
        BatchLinearKalmanFilter, "section"
    )
    assert batch == BatchLinearKalmanFilter()


def test_section_selects_another_sigma_point_scheme() -> None:
    config = DataclassInitializer.build(
        KalmanFilterMethodConfig,
        {
            "method": "unscented",
            "parameters": {
                "sigma_point_scheme": {"method": "gauss_hermite", "parameters": {"order": 5}}
            },
        },
    )
    settings = config.build_settings()
    assert isinstance(settings, UnscentedKalmanFilterSettings)
    assert settings.sigma_point_scheme.build_scheme() == GaussHermiteSigmaPointScheme(order=5)


def test_missing_parameters_take_the_defaults() -> None:
    config = DataclassInitializer.build(KalmanFilterMethodConfig, {"method": "iterated_extended"})
    assert config.build_settings() == IteratedExtendedKalmanFilterSettings()


def test_invalid_sections_are_rejected() -> None:
    with pytest.raises(ValueError, match="kalman"):
        DataclassInitializer.build(KalmanFilterMethodConfig, {"method": "kalman"})
    with pytest.raises(ValueError, match="sigma_point_scheme"):
        KalmanFilterMethodConfig(KalmanFilterMethod.EXTENDED, {"sigma_point_scheme": None})
    with pytest.raises(ValueError, match="max_iterations"):
        KalmanFilterMethodConfig(KalmanFilterMethod.ITERATED_UNSCENTED, {"max_iterations": 0})
    with pytest.raises(ValueError, match="order"):
        SigmaPointSchemeConfig(SigmaPointMethod.GAUSS_HERMITE, {"order": 0})


def test_abstract_settings_cannot_be_built() -> None:
    with pytest.raises(TypeError, match="abstract"):
        KalmanFilterSettings()
