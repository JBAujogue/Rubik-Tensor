import random

import pytest

from rubik.learning.sft.config import MaskingConfig
from rubik.learning.sft.masking import sample_mask_plan


def cfg(**kw):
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


def test_disjointness_with_perm():
    rng = random.Random(0)
    perm = list(range(54))[::-1]  # target j came from source 53-j
    c = cfg(src_cell_mask_prob=1.0, tgt_cell_mask_prob=1.0)
    for _ in range(20):
        plan = sample_mask_plan(rng, c, 54, 5, perm)
        assert plan is not None
        forbidden = {j for j in range(54) if perm[j] in plan.masked_src}
        assert plan.masked_tgt.isdisjoint(forbidden)


def test_all_mask_flags():
    rng = random.Random(1)
    c = cfg(src_all_mask_prob=1.0, move_all_mask_prob=1.0)
    plan = sample_mask_plan(rng, c, 54, 4, list(range(54)))
    assert plan.masked_src == set(range(54))
    assert plan.masked_moves == {0, 1, 2, 3}


def test_move_count_dist_respected():
    rng = random.Random(2)
    c = cfg(move_count_dist={2: 1.0})
    plan = sample_mask_plan(rng, c, 54, 5, list(range(54)))
    assert len(plan.masked_moves) == 2


def test_no_mask_returns_none():
    rng = random.Random(3)
    plan = sample_mask_plan(rng, cfg(), 54, 5, list(range(54)))
    assert plan is None


def test_config_validation():
    with pytest.raises(ValueError):
        MaskingConfig(src_cell_mask_prob=1.5)
    with pytest.raises(ValueError):
        MaskingConfig(move_count_dist={0: 0.5})


def test_target_sampling_uses_only_allowed_facets():
    rng = random.Random(7)
    perm = list(range(54))[::-1]
    c = cfg(src_cell_mask_prob=0.5, tgt_cell_mask_prob=1.0)
    for _ in range(20):
        plan = sample_mask_plan(rng, c, 54, 3, perm)
        allowed = {j for j in range(54) if perm[j] not in plan.masked_src}
        assert plan.masked_tgt <= allowed
        # with tgt_cell_mask_prob=1.0 every allowed facet is masked (quantity preserved)
        assert plan.masked_tgt == allowed
