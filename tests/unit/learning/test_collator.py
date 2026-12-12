import pytest
import torch

from rubik.engine import Cube
from rubik.engine.action import sample_moves
from rubik.learning.sft.collator import MOVE, SRC, CubeMaskingCollator
from rubik.learning.sft.config import MaskingConfig
from rubik.learning.sft.data import make_example


def make_example_for(tiny_tokenizer, cube_size=3, seed=0):
    cube = Cube(cube_size=cube_size, batch_size=1)
    cube.scramble(num_moves=4, seed=seed)
    src = cube.to_grids()[0]
    moves = sample_moves(num_moves=3, cube_size=cube_size, batch_size=1, seed=seed + 1)
    perm = cube.facet_permutation(moves)[0].tolist()
    cube.apply_moves(moves, history="update")
    ex = make_example(tiny_tokenizer, src, moves[0].tolist(), cube.to_grids()[0])
    ex["perm"] = perm
    return ex


def mask_cfg(**kw):
    base = {
        "src_cell_mask_prob": 0.0,
        "src_face_mask_prob": 0.0,
        "src_all_mask_prob": 0.0,
        "tgt_cell_mask_prob": 0.0,
        "tgt_face_mask_prob": 0.0,
        "tgt_all_mask_prob": 0.0,
        "move_mask_prob": 0.0,
        "move_all_mask_prob": 0.0,
        "move_count_dist": {0: 1.0},
    }
    base.update(kw)
    return MaskingConfig(**base)


def collate_one(tiny_tokenizer, mask_ids, cfg, seed=0):
    ex = make_example_for(tiny_tokenizer, seed=seed)
    collator = CubeMaskingCollator(mask_ids=mask_ids, pad_token_id=0, mask_cfg=cfg, seed=seed)
    return collator([ex]), ex


def test_all_src_masked(tiny_tokenizer, mask_ids):
    batch, ex = collate_one(tiny_tokenizer, mask_ids, mask_cfg(src_cell_mask_prob=1.0))
    labels = batch["labels"][0].tolist()
    sections = batch["section"][0].tolist()
    k = len(mask_ids)
    supervised = [i for i, lab in enumerate(labels) if lab != -100]
    expected = sum(min(e - s, k) for s, e in ex["src_spans"])
    assert len(supervised) == expected
    assert all(sections[i] == SRC for i in supervised if sections[i] != -1)


def test_all_moves_masked_via_count_dist(tiny_tokenizer, mask_ids):
    batch, ex = collate_one(tiny_tokenizer, mask_ids, mask_cfg(move_count_dist={3: 1.0}))
    sections = batch["section"][0].tolist()
    labels = batch["labels"][0].tolist()
    supervised = [i for i, lab in enumerate(labels) if lab != -100]
    k = len(mask_ids)
    assert len(supervised) == sum(min(e - s, k) for s, e in ex["move_spans"])
    assert all(sections[i] == MOVE for i in supervised if sections[i] != -1)


def test_nothing_masked(tiny_tokenizer, mask_ids):
    batch, _ = collate_one(tiny_tokenizer, mask_ids, mask_cfg())
    assert (batch["labels"] == -100).all()


def test_disjointness_in_collator(tiny_tokenizer, mask_ids):
    cfg = mask_cfg(src_cell_mask_prob=0.5, tgt_cell_mask_prob=1.0, move_count_dist={0: 1.0})
    for seed in range(10):
        batch, ex = collate_one(tiny_tokenizer, mask_ids, cfg, seed=seed)
        # disjointness itself is verified at sampler level in test_masking; here just
        # check the batch is well-formed
        assert batch["input_ids"].shape == batch["labels"].shape == batch["section"].shape


@pytest.mark.parametrize("seed", [0, 7, 13])
def test_deterministic_per_seed(tiny_tokenizer, mask_ids, seed):
    cfg = mask_cfg(src_cell_mask_prob=0.3, tgt_cell_mask_prob=0.3, move_mask_prob=0.5, move_count_dist={0: 0.5, 1: 0.5})
    a, _ = collate_one(tiny_tokenizer, mask_ids, cfg, seed=seed)
    b, _ = collate_one(tiny_tokenizer, mask_ids, cfg, seed=seed)
    assert torch.equal(a["input_ids"], b["input_ids"])
    assert torch.equal(a["labels"], b["labels"])


def test_padding_and_attention_mask(tiny_tokenizer, mask_ids):
    ex_short = make_example_for(tiny_tokenizer, cube_size=2, seed=0)
    ex_long = make_example_for(tiny_tokenizer, cube_size=3, seed=1)
    collator = CubeMaskingCollator(mask_ids=mask_ids, pad_token_id=0, mask_cfg=mask_cfg(), seed=0)
    batch = collator([ex_short, ex_long])
    assert batch["input_ids"].shape == batch["labels"].shape == batch["section"].shape
    assert batch["input_ids"].shape[1] == max(len(ex_short["input_ids"]), len(ex_long["input_ids"]))
    assert batch["attention_mask"][0].sum().item() == len(ex_short["input_ids"])
