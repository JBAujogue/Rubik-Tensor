import pytest
from tests.unit.helpers import solved_grids

from rubik.engine import FACE_LABELS
from rubik.learning.sft.data import TASK_PREFIX, masked_grids_to_text


@pytest.mark.parametrize("cube_size", [2, 3])
def test_masked_grids_to_text(tiny_tokenizer, cube_size):
    grids = solved_grids(cube_size)
    n = 6 * cube_size**2
    masked = {0, n // 2, n - 1}
    text = masked_grids_to_text(grids, masked)
    assert text.startswith(TASK_PREFIX)
    assert text.count("[MASK]") == len(masked)
    # every face header present
    for face in FACE_LABELS:
        assert f"{face}:\n" in text
    # unmasked stickers keep their letter
    assert f" {FACE_LABELS[0]} " in text


def test_masked_grids_to_text_no_mask(tiny_tokenizer):
    grids = solved_grids(3)
    text = masked_grids_to_text(grids, set())
    assert "[MASK]" not in text
