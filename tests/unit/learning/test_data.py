import pytest

from rubik.learning.sft.data import generate_dataset, make_example


def make_triple(cube_size=3):
    from rubik.engine import Cube
    from rubik.engine.action import sample_moves

    cube = Cube(cube_size=cube_size, batch_size=1)
    cube.scramble(num_moves=4, seed=0)
    src = cube.to_grids()[0]
    moves = sample_moves(num_moves=3, cube_size=cube_size, batch_size=1, seed=1)
    cube.apply_moves(moves, history="update")
    return src, moves[0].tolist(), cube.to_grids()[0]


@pytest.mark.parametrize("cube_size", [2, 3])
def test_make_example_sections(tiny_tokenizer, cube_size):
    src, moves, tgt = make_triple(cube_size)
    ex = make_example(tiny_tokenizer, src, moves, tgt)
    assert len(ex["src_spans"]) == 6 * cube_size**2
    assert len(ex["tgt_spans"]) == 6 * cube_size**2
    assert len(ex["move_spans"]) == len(moves)
    assert len(ex["src_groups"]) == 6 and len(ex["tgt_groups"]) == 6
    assert ex["length"] == len(ex["input_ids"])
    assert ex["input_ids"][-1] == tiny_tokenizer.eos_token_id
    assert all(e > s for s, e in ex["src_spans"] + ex["move_spans"] + ex["tgt_spans"])


@pytest.mark.parametrize("cube_size", [2, 3])
def test_move_spans_match_text_lines(cube_size):
    import torch

    from rubik.engine.action import move_to_text
    from rubik.learning.sft.data import sections_to_text

    src, moves, tgt = make_triple(cube_size)
    text, char = sections_to_text(src, moves, tgt)
    for (cs, ce), m in zip(char["move_spans"], moves, strict=True):
        assert text[cs:ce] == move_to_text(torch.tensor(m))


def test_generate_dataset_columns_and_perm(tiny_tokenizer):
    ds = generate_dataset(
        tiny_tokenizer, cube_size=3, max_depth=4, move_len_range=[2, 4], n_examples=5, outer_only=False, seed=0
    )
    assert len(ds) == 5
    for col in ["input_ids", "length", "src_spans", "move_spans", "tgt_spans", "perm"]:
        assert col in ds.column_names
    assert all(len(p) == 54 for p in ds["perm"])
    assert all(sorted(p) == list(range(54)) for p in ds["perm"])


def test_generate_dataset_deterministic(tiny_tokenizer):
    a = generate_dataset(tiny_tokenizer, 3, 4, [2, 4], 4, False, seed=42)
    b = generate_dataset(tiny_tokenizer, 3, 4, [2, 4], 4, False, seed=42)
    assert a["input_ids"] == b["input_ids"] and a["perm"] == b["perm"]
