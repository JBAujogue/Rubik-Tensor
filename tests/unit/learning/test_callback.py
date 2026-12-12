from types import SimpleNamespace

import pytest
import torch
from tests.unit.helpers import make_sft_example

from rubik.learning.sft.callback import MaskedEvalCallback
from rubik.learning.sft.collator import MOVE, SRC, TGT, CubeMaskingCollator
from rubik.learning.sft.config import MaskingConfig


class ConstantPredictModel(torch.nn.Module):
    """Dummy causal LM that predicts the same token `constant` at every position."""

    def __init__(self, vocab: int, constant: int, hidden: int = 4):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, hidden)
        with torch.no_grad():
            self.emb.weight.fill_(1.0)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[constant].fill_(1.0)

    @property
    def device(self):
        return torch.device("cpu")

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.lm_head(self.emb(input_ids)))


class FakeTrainer:
    def __init__(self):
        self.logs = []

    def log(self, metrics):
        self.logs.append(metrics)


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


@pytest.mark.parametrize(
    "cfg",
    [
        mask_cfg(src_cell_mask_prob=1.0),
        mask_cfg(tgt_cell_mask_prob=1.0),
        mask_cfg(move_count_dist={2: 1.0}),
    ],
    ids=["src", "tgt", "move"],
)
def test_eval_metrics_per_section(tiny_tokenizer, mask_ids, cfg):
    ex = make_sft_example(tiny_tokenizer)
    collator = CubeMaskingCollator(mask_ids=mask_ids, pad_token_id=0, mask_cfg=cfg, seed=0)
    vocab = tiny_tokenizer.vocab_size
    constant = vocab // 2
    model = ConstantPredictModel(vocab=vocab, constant=constant)
    cb = MaskedEvalCallback(dataset=[ex], collator=collator, batch_size=1)
    trainer = FakeTrainer()
    cb.trainer = trainer
    cb._run_eval(model)

    # expected metrics, computed independently from a fresh collation
    batch = collator([ex])
    labels = batch["labels"][0]
    section = batch["section"][0]
    mask = labels != -100
    pred = torch.full_like(labels, constant)
    total = mask.sum().item()
    correct = (pred[mask] == labels[mask]).sum().item()

    (metrics,) = trainer.logs
    assert metrics["eval/masked_token_acc"] == pytest.approx(correct / max(total, 1))
    for name, code in (("src", SRC), ("move", MOVE), ("tgt", TGT)):
        sel = mask & (section == code)
        expected = (pred[sel] == labels[sel]).sum().item() / max(sel.sum().item(), 1)
        assert metrics[f"eval/{name}_acc"] == pytest.approx(expected)
