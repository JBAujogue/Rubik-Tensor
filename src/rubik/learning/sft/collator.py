import random
from collections.abc import Sequence
from typing import Any

import torch

from rubik.learning.sft.masking import MaskPlan, sample_mask_plan

SRC, MOVE, TGT = 0, 1, 2


class CubeMaskingCollator:
    def __init__(
        self,
        mask_ids: list[int],
        pad_token_id: int,
        mask_cfg,
        seed: int = 0,
    ):
        self.mask_ids = list(mask_ids)
        self.pad_id = pad_token_id
        self.mask_cfg = mask_cfg
        self.rng = random.Random(seed)

    def _plan(self, f: dict) -> MaskPlan:
        n_facets = len(f["src_spans"])
        n_moves = len(f["move_spans"])
        plan = sample_mask_plan(self.rng, self.mask_cfg, n_facets, n_moves, f["perm"])
        return plan if plan is not None else MaskPlan(set(), set(), set())

    def __call__(self, features: Sequence[dict]) -> dict[str, Any]:
        batch_ids, batch_labels, batch_section = [], [], []
        for f in features:
            ids = list(f["input_ids"])
            plan = self._plan(f)
            # masked span start -> (span end, section); one mask block replaces the whole span
            masked_at: dict[int, tuple[int, int]] = {}
            for i in plan.masked_src:
                s, e = f["src_spans"][i]
                masked_at[s] = (e, SRC)
            for m in plan.masked_moves:
                s, e = f["move_spans"][m]
                masked_at[s] = (e, MOVE)
            for j in plan.masked_tgt:
                s, e = f["tgt_spans"][j]
                masked_at[s] = (e, TGT)

            # replace each masked span by the (possibly multi-token) mask; the label
            # sits on the first mask token so the model predicts the span's first
            # original token from the prefix before the mask
            new_ids, new_labels, new_section = [], [], []
            pos = 0
            while pos < len(ids):
                if pos in masked_at:
                    end, sec = masked_at[pos]
                    k = len(self.mask_ids)
                    new_ids.extend(self.mask_ids)
                    # supervise the span's original tokens on the mask block (truncated/padded)
                    span_labels = ids[pos:end][:k] + [-100] * max(0, k - (end - pos))
                    new_labels.extend(span_labels)
                    new_section.append(sec)
                    new_section.extend([-1] * (k - 1))
                    pos = end
                else:
                    new_ids.append(ids[pos])
                    new_labels.append(-100)
                    new_section.append(-1)
                    pos += 1

            batch_ids.append(new_ids)
            batch_labels.append(new_labels)
            batch_section.append(new_section)

        L = max(len(x) for x in batch_ids)
        input_ids = torch.full((len(batch_ids), L), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch_ids), L), -100, dtype=torch.long)
        sections = torch.full((len(batch_ids), L), -1, dtype=torch.long)
        attn = torch.zeros((len(batch_ids), L), dtype=torch.long)

        for b, (ids_b, labs_b, secs_b) in enumerate(zip(batch_ids, batch_labels, batch_section, strict=False)):
            input_ids[b, : len(ids_b)] = torch.tensor(ids_b)
            labels[b, : len(labs_b)] = torch.tensor(labs_b)
            sections[b, : len(secs_b)] = torch.tensor(secs_b)
            attn[b, : len(ids_b)] = 1

        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels, "section": sections}
