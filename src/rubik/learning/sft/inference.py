from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol

import torch


class _HasLmHead(Protocol):
    def get_output_embeddings(self) -> torch.nn.Module: ...


@contextmanager
def lm_head_bypass(model: _HasLmHead) -> Iterator[torch.nn.Module]:
    """Temporarily make ``model(...)`` return hidden states instead of logits.

    Materializing the full (batch x seq x vocab) logits tensor dominates the
    memory cost of evaluation on a large-vocab model; bypassing the lm_head
    avoids it. Yields the lm_head module so callers can project selected
    hidden states with :func:`project_logits`. The original forward is always
    restored, even on error.
    """
    lm_head = model.get_output_embeddings()
    orig_forward = lm_head.forward
    lm_head.forward = lambda hidden, *args, **kwargs: hidden
    try:
        yield lm_head
    finally:
        lm_head.forward = orig_forward


def project_logits(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project hidden states to vocabulary logits in the lm_head weight dtype."""
    return hidden.to(weight.dtype) @ weight.T
