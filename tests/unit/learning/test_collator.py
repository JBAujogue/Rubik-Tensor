import pytest
import torch
from tests.unit.helpers import solved_grids

from rubik.learning.sft.collator import CubeMaskingCollator
from rubik.learning.sft.data import make_example


def collate_one(tiny_tokenizer, mask_token_id, cube_size=3, **kwargs):
    ex = make_example(tiny_tokenizer, solved_grids(cube_size))
    collator = CubeMaskingCollator(mask_token_id=mask_token_id, pad_token_id=0, **kwargs)
    return collator([ex]), ex


def test_all_stickers_masked_when_cell_mask_prob_1(tiny_tokenizer, mask_token_id):
    batch, ex = collate_one(tiny_tokenizer, mask_token_id, cell_mask_prob=1.0, face_mask_prob=0.0, seed=0)
    labels = batch["labels"][0]
    ids = batch["input_ids"][0]
    for s, _ in ex["sticker_spans"]:
        assert labels[s] == ex["input_ids"][s]
        assert ids[s] == mask_token_id
    non_sticker = [i for i in range(len(labels)) if all(not (s <= i < e) for s, e in ex["sticker_spans"])]
    assert all(labels[i] == -100 for i in non_sticker)


def test_nothing_masked_when_probs_0(tiny_tokenizer, mask_token_id):
    batch, ex = collate_one(tiny_tokenizer, mask_token_id, cell_mask_prob=0.0, face_mask_prob=0.0, seed=0)
    assert (batch["labels"] == -100).all()
    assert batch["input_ids"][0].tolist()[: len(ex["input_ids"])] == ex["input_ids"]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_whole_face_masked_when_face_prob_1(tiny_tokenizer, mask_token_id, seed):
    batch, ex = collate_one(tiny_tokenizer, mask_token_id, cell_mask_prob=0.0, face_mask_prob=1.0, seed=seed)
    labels = batch["labels"][0]
    masked = {i for i in range(labels.shape[0]) if labels[i] != -100}
    expected = {i for group in ex["face_groups"] for s, e in group for i in range(s, e)}
    assert masked == expected


@pytest.mark.parametrize("seed", [0, 7, 13])
def test_deterministic_per_seed(tiny_tokenizer, mask_token_id, seed):
    a, _ = collate_one(tiny_tokenizer, mask_token_id, cell_mask_prob=0.3, face_mask_prob=0.2, seed=seed)
    b, _ = collate_one(tiny_tokenizer, mask_token_id, cell_mask_prob=0.3, face_mask_prob=0.2, seed=seed)
    assert torch.equal(a["input_ids"], b["input_ids"])
    assert torch.equal(a["labels"], b["labels"])


def test_padding_and_attention_mask(tiny_tokenizer, mask_token_id):
    ex_short = make_example(tiny_tokenizer, solved_grids(2))
    ex_long = make_example(tiny_tokenizer, solved_grids(4))
    collator = CubeMaskingCollator(
        mask_token_id=mask_token_id, pad_token_id=0, cell_mask_prob=0.0, face_mask_prob=0.0, seed=0
    )
    batch = collator([ex_short, ex_long])
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape[0] == 2
    assert batch["input_ids"].shape[1] == len(ex_long["input_ids"])
    assert batch["attention_mask"][0].sum().item() == len(ex_short["input_ids"])
    assert batch["attention_mask"][1].sum().item() == len(ex_long["input_ids"])
    assert (batch["input_ids"][0, len(ex_short["input_ids"]) :] == 0).all()
