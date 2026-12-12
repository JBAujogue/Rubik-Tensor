import pytest
from tests.unit.helpers import solved_grids

from rubik.learning.sft.data import TASK_PREFIX, masked_grids_to_text


@pytest.mark.parametrize("cube_size", [2, 3])
def test_masked_grids_to_text(tiny_tokenizer, cube_size):
    grids = solved_grids(cube_size)
    n = 6 * cube_size**2
    masked = {0, n // 2, n - 1}
    text = masked_grids_to_text(grids, masked)
    assert text.startswith(TASK_PREFIX)
    body = text[len(TASK_PREFIX) :]
    assert body.count("[MASK]") == len(masked)
    # every face header present, in the grids_to_text format
    for color, ax, v in grids:
        assert f"Face {color} (slice {ax}={v}):\n" in text
    # unmasked stickers keep their letter
    assert f" {next(iter(grids))[0]} " in text


def test_masked_grids_to_text_no_mask(tiny_tokenizer):
    grids = solved_grids(3)
    text = masked_grids_to_text(grids, set())
    assert text[len(TASK_PREFIX) :].count("[MASK]") == 0
