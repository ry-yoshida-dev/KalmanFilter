"""Tests for the names of the state variables and their derivative levels."""

from __future__ import annotations

import pytest

from kalman_filter import StateLayout, StateRole


def test_layout_behaves_like_the_sequence_of_its_names() -> None:
    layout = StateLayout(["x", "y"])
    assert len(layout) == layout.dimension == 2
    assert list(layout) == ["x", "y"]
    assert "x" in layout
    assert "z" not in layout
    assert "'x', 'y'" in repr(layout)


def test_layouts_are_equal_by_names_in_order() -> None:
    assert StateLayout(["x", "y"]) == StateLayout(("x", "y"))
    assert hash(StateLayout(["x", "y"])) == hash(StateLayout(("x", "y")))
    assert StateLayout(["x", "y"]) != StateLayout(["y", "x"])
    assert StateLayout(["x"]) != ("x",)


def test_anonymous_layout_numbers_its_variables() -> None:
    assert StateLayout.anonymous(2).names == ("x0", "x1")
    with pytest.raises(ValueError, match="positive"):
        StateLayout.anonymous(0)


def test_layout_rejects_missing_and_repeated_names() -> None:
    with pytest.raises(ValueError, match="empty"):
        StateLayout([])
    with pytest.raises(ValueError, match="unique"):
        StateLayout(["x", "y", "x"])


@pytest.mark.parametrize(
    ("role", "level", "suffix"),
    [
        (StateRole.STATIC, 0, ""),
        (StateRole.DYNAMIC, 1, "_velocity"),
        (StateRole.ACCELERATION, 2, "_acceleration"),
        (StateRole.JERK, 3, "_jerk"),
    ],
)
def test_roles_are_derivative_levels(role: StateRole, level: int, suffix: str) -> None:
    assert role.level == level
    assert role.suffix == suffix
    assert StateRole.from_level(level) is role


@pytest.mark.parametrize("level", [-1, 4])
def test_other_derivative_levels_are_rejected(level: int) -> None:
    with pytest.raises(ValueError, match=r"0\.\.3"):
        StateRole.from_level(level)
