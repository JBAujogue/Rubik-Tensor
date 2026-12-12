import random
from dataclasses import dataclass


@dataclass
class MaskPlan:
    masked_src: set[int]
    masked_tgt: set[int]
    masked_moves: set[int]


def _sample_count(rng: random.Random, dist: dict[int, float]) -> int:
    keys = list(dist.keys())
    weights = [dist[k] for k in keys]
    return rng.choices(keys, weights=weights, k=1)[0]


def sample_mask_plan(
    rng: random.Random,
    cfg,
    n_facets: int,
    n_moves: int,
    perm: list[int],
) -> MaskPlan | None:
    """
    Sample which facets/moves are masked for one example.

    cfg carries the 9 masking params (src/tgt cell-face-all probs, move prob,
    move-all prob, move_count_dist). perm[j] = source facet index of target facet j;
    masked target facets are made disjoint from perm[masked source facets] so every
    masked target facet has a visible preimage. Returns None if nothing is masked
    (no supervised signal) so the caller can resample.
    """
    s2 = n_facets // 6  # facets per face, faces are consecutive blocks

    def sample_state(side: str, allowed: set[int] | None = None) -> set[int]:
        cell_p = getattr(cfg, f"{side}_cell_mask_prob")
        face_p = getattr(cfg, f"{side}_face_mask_prob")
        all_p = getattr(cfg, f"{side}_all_mask_prob")
        universe = set(range(n_facets)) if allowed is None else allowed
        if rng.random() < all_p:
            return set(universe)
        masked = set()
        for f in range(6):
            if rng.random() < face_p:
                masked.update(set(range(f * s2, (f + 1) * s2)) & universe)
        for i in universe - masked:
            if rng.random() < cell_p:
                masked.add(i)
        return masked

    masked_src = sample_state("src")
    # disjointness by construction: only target facets whose source preimage is
    # visible are eligible for masking (apply the permutation to the hidden source facets)
    allowed_tgt = {j for j in range(n_facets) if perm[j] not in masked_src}
    masked_tgt = sample_state("tgt", allowed=allowed_tgt)

    if rng.random() < cfg.move_all_mask_prob:
        masked_moves = set(range(n_moves))
    else:
        masked_moves = {m for m in range(n_moves) if rng.random() < cfg.move_mask_prob}
        k = _sample_count(rng, cfg.move_count_dist)
        if k > 0:
            masked_moves.update(rng.sample(range(n_moves), min(k, n_moves)))

    if not (masked_src or masked_tgt or masked_moves):
        return None
    return MaskPlan(masked_src=masked_src, masked_tgt=masked_tgt, masked_moves=masked_moves)
