from collections.abc import Iterable

import pytest
import torch

from rubik.engine.action import (
    FACE_ROTATIONS,
    POS_ROTATIONS,
    POS_SHIFTS,
    build_move_from_expr,
    build_moves_from_expr,
    build_permutation_from_coordinate,
    build_permutation_table,
    sample_moves,
)


def test_position_rotation_shape():
    """
    Test that POS_ROTATIONS has expected shape.
    """
    expected = (3, 4, 4)
    observed = POS_ROTATIONS.shape
    assert expected == observed, f"Error: expected shape '{expected}', got '{observed}'"


@pytest.mark.parametrize(
    "axis, input, expected",
    [
        (0, (1, 1, 0, 0), (1, 1, 0, 0)),  # X -> X
        (0, (1, 0, 1, 0), (1, 0, 0, -1)),  # Y -> -Z
        (0, (1, 0, 0, 1), (1, 0, 1, 0)),  # Z -> Y
        (1, (1, 1, 0, 0), (1, 0, 0, 1)),  # X -> Z
        (1, (1, 0, 1, 0), (1, 0, 1, 0)),  # Y -> Y
        (1, (1, 0, 0, 1), (1, -1, 0, 0)),  # Z -> -X
        (2, (1, 1, 0, 0), (1, 0, -1, 0)),  # X -> -Y
        (2, (1, 0, 1, 0), (1, 1, 0, 0)),  # Y -> X
        (2, (1, 0, 0, 1), (1, 0, 0, 1)),  # Z -> Z
    ],
)
def test_position_rotation(axis: int, input: Iterable[int], expected: Iterable[int]):
    """
    Test that POS_ROTATIONS behaves as expected.
    """
    out = POS_ROTATIONS[axis] @ torch.tensor(input, dtype=POS_ROTATIONS.dtype)
    exp = torch.tensor(expected, dtype=POS_ROTATIONS.dtype)
    assert torch.equal(out, exp), f"Position rotation tensor is incorrect along axis {axis}: {out} != {exp}"


@pytest.mark.parametrize(
    "axis, size, input, expected",
    [
        (0, 3, (1, 1, 1, 1), (1, 1, 1, 0)),
        (1, 3, (1, 1, 1, 1), (1, 0, 1, 1)),
        (2, 3, (1, 1, 1, 1), (1, 1, 0, 1)),
    ],
)
def test_position_shift(axis: int, size: int, input: Iterable[int], expected: Iterable[int]):
    """
    Test that POS_SHIFTS behaves as expected.
    """
    rot = POS_ROTATIONS[axis] @ (torch.tensor(input, dtype=POS_ROTATIONS.dtype) * (size - 1))
    out = rot + (POS_SHIFTS[axis] * (size - 1))
    exp = torch.tensor(expected, dtype=POS_ROTATIONS.dtype) * (size - 1)
    assert torch.equal(out, exp), f"Position shift tensor is incorrect along axis {axis}: {out} != {exp}"


def test_face_rotation_shape():
    """
    Test that FACE_ROTATIONS has expected shape.
    """
    expected = (3, 6, 6)
    observed = FACE_ROTATIONS.shape
    assert expected == observed, f"Face rotation tensor expected shape '{expected}', got '{observed}'"


@pytest.mark.parametrize(
    "axis, input, expected",
    [
        (0, (1, 0, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0)),  # rotation about X axis: 0 (Up) -> 2 (Front)
        (1, (1, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0)),  # rotation about Y axis: 0 (Up) -> 1 (Left)
        (2, (0, 1, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0)),  # rotation about Z axis: 1 (Left) -> 2 (Front)
    ],
)
def test_face_rotation(axis: int, input: Iterable[int], expected: Iterable[int]):
    """
    Test that POS_ROTATIONS behaves as expected.
    """
    out = torch.tensor(input, dtype=FACE_ROTATIONS.dtype) @ FACE_ROTATIONS[axis]
    exp = torch.tensor(expected, dtype=FACE_ROTATIONS.dtype)
    assert torch.equal(out, exp), f"Face rotation tensor is incorrect along axis {axis}: {out} != {exp}"


@pytest.mark.parametrize("cube_size", [2, 3, 5, 20])
def test_build_permutation_table_shape(cube_size: int):
    """
    Test that "build_permutation_table" output has expected shape.
    """
    expected = (3 * cube_size * 2, 6 * (cube_size**2))
    observed = build_permutation_table(cube_size).shape
    assert expected == observed, f"Error: expected shape '{expected}', got '{observed}'"


@pytest.mark.parametrize(
    "cube_size, axis, slice, orient",
    [
        (2, 2, 1, 0),
        (3, 0, 1, 1),
        (5, 1, 4, 0),
    ],
)
def test_build_permutation_from_coordinate(cube_size: int, axis: int, slice: int, orient: int):
    """
    Test that "build_actions_tensor" output has expected shape.
    """
    expected = 6 * (cube_size**2)
    observed = len(build_permutation_from_coordinate(cube_size=cube_size, axis=axis, slice=slice, orient=orient))
    assert expected == observed, f"Error: expected length '{expected}', got '{observed}'"


@pytest.mark.parametrize(
    "expr, expected",
    [
        ["X1", (0, 1, 0)],
        ["X25i", (0, 25, 1)],
        ["Y0", (1, 0, 0)],
        ["Y5i", (1, 5, 1)],
        ["Z30", (2, 30, 0)],
        ["Z512ijk", (2, 512, 1)],
    ],
)
def test_build_move_from_expr(expr: str, expected: tuple[int, int, int]):
    """
    Test that "build_move_from_expr" behaves as expected.
    """
    expected = torch.tensor(expected)
    observed = build_move_from_expr(expr)
    assert torch.equal(expected, observed), f"Error: expected '{expected}', got '{observed}'"


@pytest.mark.parametrize(
    "expr, expected",
    [
        [
            "  X1 Y0 X25i Z512ijk Z30 Y5i ",
            [(0, 1, 0), (1, 0, 0), (0, 25, 1), (2, 512, 1), (2, 30, 0), (1, 5, 1)],
        ],
    ],
)
def test_build_moves_from_expr(expr: str, expected: list[tuple[int, int, int]]):
    """
    Test that "build_moves_from_expr" behaves as expected.
    """
    expected = torch.tensor(expected)
    observed = build_moves_from_expr(expr)
    assert torch.equal(expected, observed), f"Error: expected '{expected}', got '{observed}'"


@pytest.mark.parametrize(
    "num_moves, cube_size, batch_size, seed",
    [
        [1, 3, 1, 0],
        [1, 20, 2, 42],
        [256, 5, 12, 21],
    ],
)
def test_sample_moves(num_moves: int, cube_size: int, batch_size: int, seed: int):
    """
    Test that "sample_moves" is deterministic.
    """
    moves_1 = sample_moves(num_moves=num_moves, cube_size=cube_size, batch_size=batch_size, seed=seed)
    moves_2 = sample_moves(num_moves=num_moves, cube_size=cube_size, batch_size=batch_size, seed=seed)
    assert torch.equal(moves_1, moves_2), f"'sample_moves' is non-deterministic: {moves_1} != {moves_2}"
