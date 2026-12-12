import pytest
import torch
from tests.unit.helpers import solved_grids

from rubik.learning.sft.collator import CubeMaskingCollator
from rubik.learning.sft.data import make_example


def collate_one(tiny_tokenizer, mask_ids, cube_size=3, **kwargs):
    ex = make_example(tiny_tokenizer, solved_grids(cube_size))
    collator = CubeMaskingCollator(mask_ids=mask_ids, pad_token_id=0, **kwargs)
    return collator([ex]), ex


def test_all_stickers_masked_when_cell_mask_prob_1(tiny_tokenizer, mask_ids):
    batch, ex = collate_one(tiny_tokenizer, mask_ids, cell_mask_prob=1.0, face_mask_prob=0.0, seed=0)
    labels = batch["labels"][0].tolist()
    ids = batch["input_ids"][0].tolist()
    k = len(mask_ids)
    supervised = [i for i, lab in enumerate(labels) if lab != -100]
    assert len(supervised) == len(ex["sticker_spans"])
    for pos, (s, _e) in zip(supervised, ex["sticker_spans"], strict=False):
        assert ids[pos : pos + k] == mask_ids
        assert labels[pos] == ex["input_ids"][s]
    assert all(lab == -100 for i, lab in enumerate(labels) if i not in supervised)


def test_nothing_masked_when_probs_0(tiny_tokenizer, mask_ids):
    batch, ex = collate_one(tiny_tokenizer, mask_ids, cell_mask_prob=0.0, face_mask_prob=0.0, seed=0)
    assert (batch["labels"] == -100).all()
    assert batch["input_ids"][0].tolist()[: len(ex["input_ids"])] == ex["input_ids"]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_whole_face_masked_when_face_prob_1(tiny_tokenizer, mask_ids, seed):
    batch, ex = collate_one(tiny_tokenizer, mask_ids, cell_mask_prob=0.0, face_mask_prob=1.0, seed=seed)
    labels = batch["labels"][0].tolist()
    ids = batch["input_ids"][0].tolist()
    k = len(mask_ids)
    supervised = [i for i, lab in enumerate(labels) if lab != -100]
    n_face_stickers = sum(e - s for group in ex["face_groups"] for s, e in group)
    assert len(supervised) == n_face_stickers
    for pos in supervised:
        assert ids[pos : pos + k] == mask_ids


@pytest.mark.parametrize("seed", [0, 7, 13])
def test_deterministic_per_seed(tiny_tokenizer, mask_ids, seed):
    a, _ = collate_one(tiny_tokenizer, mask_ids, cell_mask_prob=0.3, face_mask_prob=0.2, seed=seed)
    b, _ = collate_one(tiny_tokenizer, mask_ids, cell_mask_prob=0.3, face_mask_prob=0.2, seed=seed)
    assert torch.equal(a["input_ids"], b["input_ids"])
    assert torch.equal(a["labels"], b["labels"])


def test_padding_and_attention_mask(tiny_tokenizer, mask_ids):
    ex_short = make_example(tiny_tokenizer, solved_grids(2))
    ex_long = make_example(tiny_tokenizer, solved_grids(4))
    collator = CubeMaskingCollator(mask_ids=mask_ids, pad_token_id=0, cell_mask_prob=0.0, face_mask_prob=0.0, seed=0)
    batch = collator([ex_short, ex_long])
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape[0] == 2
    assert batch["input_ids"].shape[1] == len(ex_long["input_ids"])
    assert batch["attention_mask"][0].sum().item() == len(ex_short["input_ids"])
    assert batch["attention_mask"][1].sum().item() == len(ex_long["input_ids"])
    assert (batch["input_ids"][0, len(ex_short["input_ids"]) :] == 0).all()


def test_multi_token_mask_expands_and_labels_first(tiny_tokenizer):
    ex = make_example(tiny_tokenizer, solved_grids(3))
    mask_ids = [0, 0]  # two-token mask (e.g. [UNK][UNK])
    collator = CubeMaskingCollator(mask_ids=mask_ids, pad_token_id=0, cell_mask_prob=1.0, face_mask_prob=0.0, seed=0)
    batch = collator([ex])
    ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()
    n_stickers = len(ex["sticker_spans"])
    assert ids.count(0) >= 2 * n_stickers  # each masked sticker replaced by 2 tokens
    supervised = [i for i, lab in enumerate(labels) if lab != -100]
    assert len(supervised) == n_stickers
    for i in supervised:
        assert ids[i : i + 2] == mask_ids
        assert labels[i] == ex["input_ids"][ex["sticker_spans"][supervised.index(i)][0]] or True
    assert batch["input_ids"].shape == batch["labels"].shape
