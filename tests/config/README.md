# config

## Overview

Tests for the YAML presets in `kalman_filter/config`.

## Components

| Component | Description |
| --------- | ----------- |
| [`test_presets.py`](./test_presets.py) | Every preset builds through DictConfigHandler, equals the defaults, and runs a filter; method configs reject unknown methods and fields |
