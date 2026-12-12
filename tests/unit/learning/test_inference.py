from types import SimpleNamespace

import pytest
import torch

from rubik.learning.sft.inference import lm_head_bypass, project_logits


class DummyModel(torch.nn.Module):
    def __init__(self, vocab: int = 13, hidden: int = 8):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, hidden)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.lm_head(self.emb(input_ids)))


def test_bypass_returns_hidden_states_and_restores_forward():
    model = DummyModel()
    ids = torch.randint(0, 13, (2, 5))
    with lm_head_bypass(model) as lm_head:
        assert lm_head is model.lm_head
        out = model(input_ids=ids).logits
        assert torch.equal(out, model.emb(ids))
    assert model(input_ids=ids).logits.shape == (2, 5, 13)


def test_bypass_restores_forward_on_error():
    model = DummyModel()
    with pytest.raises(RuntimeError, match="boom"):
        with lm_head_bypass(model):
            raise RuntimeError("boom")
    ids = torch.randint(0, 13, (1, 3))
    assert model(input_ids=ids).logits.shape == (1, 3, 13)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_project_logits_matches_full_forward(dtype):
    model = DummyModel().to(dtype)
    ids = torch.randint(0, 13, (2, 5))
    hidden = model.emb(ids)
    logits = project_logits(hidden, model.lm_head.weight)
    assert logits.dtype == dtype
    assert torch.allclose(logits, model(input_ids=ids).logits)
