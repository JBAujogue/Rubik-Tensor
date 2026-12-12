import pytest
import torch

from rubik.engine.state import build_cube_tensor, build_permutation_matrix


@pytest.mark.parametrize("cube_size, batch_size", [(2, 1), (3, 2), (5, 10), (20, 1)])
def test_build_cube_tensor(cube_size: int, batch_size: int):
    """
    Test that build_cube_tensor behaves as expected.
    """
    tensor = build_cube_tensor(cube_size=cube_size, batch_size=batch_size)[0]
    facets = tensor.to(dtype=torch.int8) != 0
    x_sums = facets.sum(dim=(0, 2, 3)).tolist()
    y_sums = facets.sum(dim=(0, 1, 3)).tolist()
    z_sums = facets.sum(dim=(0, 1, 2)).tolist()
    expected = (
        [(cube_size**2) + (4 * cube_size)] + [4 * cube_size] * (cube_size - 2) + [(cube_size**2) + (4 * cube_size)]
    )
    assert x_sums == expected, f"Error in sum along X axis: expected '{expected}', got '{x_sums}'"
    assert y_sums == expected, f"Error in sum along Y axis: expected '{expected}', got '{y_sums}'"
    assert z_sums == expected, f"Error in sum along Z axis: expected '{expected}', got '{z_sums}'"


@pytest.mark.parametrize("cube_size, perm", [[2, "01"], [3, "210"], [6, "2345"]])
def test_build_permutation_matrix(cube_size: int, perm: str):
    """
    Test that build_permutation_matrix behaves as expected.
    """
    matrix = build_permutation_matrix(cube_size=cube_size, perm=perm)
    mapping = dict(matrix.indices().transpose(0, 1).tolist())
    for i, j in zip(perm, perm[1:] + perm[0], strict=False):
        assert mapping[int(i)] == int(j), f"Outputs have wrong behavior: {perm}, {mapping}"
