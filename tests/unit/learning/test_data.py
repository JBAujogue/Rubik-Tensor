import pytest
from tests.unit.helpers import solved_grids

from rubik.learning.sft.data import generate_dataset, make_example


@pytest.mark.parametrize("cube_size", [2, 3, 4])
def test_make_example_span_count(tiny_tokenizer, cube_size):
    ex = make_example(tiny_tokenizer, solved_grids(cube_size))
    assert len(ex["sticker_spans"]) == 6 * cube_size**2
    assert len(ex["face_groups"]) == 6
    for group in ex["face_groups"]:
        assert len(group) == cube_size**2


@pytest.mark.parametrize("cube_size", [2, 3, 4])
def test_make_example_spans_decode_to_sticker(tiny_tokenizer, cube_size):
    grids = solved_grids(cube_size)
    ex = make_example(tiny_tokenizer, grids)
    labels = [key[0] for key in grids for _ in range(cube_size**2)]
    for (s, e), label in zip(ex["sticker_spans"], labels, strict=True):
        assert e - s == 1, "each sticker must be exactly one token"
        assert tiny_tokenizer.decode(ex["input_ids"][s:e]) == label


@pytest.mark.parametrize("cube_size", [2, 3])
def test_make_example_length_field(tiny_tokenizer, cube_size):
    ex = make_example(tiny_tokenizer, solved_grids(cube_size))
    assert ex["length"] == len(ex["input_ids"])
    assert ex["input_ids"][-1] == tiny_tokenizer.eos_token_id


def test_generate_dataset_size_and_columns(tiny_tokenizer):
    ds = generate_dataset(tiny_tokenizer, cube_size=3, max_depth=5, n_examples=7, outer_only=False, seed=0)
    assert len(ds) == 7
    assert {"input_ids", "length", "sticker_spans", "face_groups"} <= set(ds.column_names)


def test_generate_dataset_deterministic(tiny_tokenizer):
    a = generate_dataset(tiny_tokenizer, cube_size=3, max_depth=5, n_examples=4, outer_only=False, seed=42)
    b = generate_dataset(tiny_tokenizer, cube_size=3, max_depth=5, n_examples=4, outer_only=False, seed=42)
    assert a["input_ids"] == b["input_ids"]
