import random
from collections.abc import Sequence
from typing import Any

import torch


class CubeMaskingCollator:
    def __init__(
        self,
        mask_token_id: int,
        pad_token_id: int,
        cell_mask_prob: float,
        face_mask_prob: float,
        seed: int = 0,
    ):
        self.mask_id = mask_token_id
        self.pad_id = pad_token_id
        self.cell_mask_prob = cell_mask_prob
        self.face_mask_prob = face_mask_prob
        self.rng = random.Random(seed)

    def __call__(self, features: Sequence[dict]) -> dict[str, Any]:
        batch_ids, batch_labels = [], []
        for f in features:
            ids = list(f["input_ids"])
            labels = [-100] * len(ids)
            masked = set()

            for group in f["face_groups"]:
                if self.rng.random() < self.face_mask_prob:
                    for s, e in group:
                        for i in range(s, e):
                            labels[i] = ids[i]
                            ids[i] = self.mask_id
                            masked.add(i)

            for s, e in f["sticker_spans"]:
                for i in range(s, e):
                    if i not in masked and self.rng.random() < self.cell_mask_prob:
                        labels[i] = ids[i]
                        ids[i] = self.mask_id

            batch_ids.append(ids)
            batch_labels.append(labels)

        L = max(len(x) for x in batch_ids)
        input_ids = torch.full((len(batch_ids), L), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch_ids), L), -100, dtype=torch.long)
        attn = torch.zeros((len(batch_ids), L), dtype=torch.long)

        for i, (x, y) in enumerate(zip(batch_ids, batch_labels, strict=False)):
            input_ids[i, : len(x)] = torch.tensor(x)
            labels[i, : len(y)] = torch.tensor(y)
            attn[i, : len(x)] = 1

        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}
