import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import TrainerCallback

from rubik.learning.sft.collator import CubeMaskingCollator


class MaskedEvalCallback(TrainerCallback):
    def __init__(
        self,
        dataset: Dataset,
        mask_token_id: int,
        pad_token_id: int,
        mlm_prob: float,
        face_mask_prob: float = 0.0,
        batch_size: int = 32,
        eval_steps: int = 200,
        eval_at_step_zero: bool = False,
    ):
        self.dataset = dataset
        self.collator = CubeMaskingCollator(
            mask_token_id=mask_token_id,
            pad_token_id=pad_token_id,
            mlm_prob=mlm_prob,
            face_mask_prob=face_mask_prob,
            seed=123456,
        )
        self.batch_size = batch_size
        self.eval_steps = eval_steps
        self.eval_at_step_zero = eval_at_step_zero
        self.trainer = None

    def on_step_end(self, args, state, control, model=None, **kwargs) -> None:
        if state.global_step % self.eval_steps == 0 and (state.global_step > 0 or self.eval_at_step_zero):
            self._run_eval(model)
        return

    def on_epoch_end(self, args, state, control, model=None, **kwargs) -> None:
        self._run_eval(model)
        return

    def _run_eval(self, model) -> None:
        model.eval()
        correct = 0
        total = 0
        captured = {}

        def hook(module, inputs, output):
            captured["hidden"] = inputs[0]

        handle = model.get_output_embeddings().register_forward_hook(hook)
        try:
            with torch.inference_mode():
                dataloader = DataLoader(
                    dataset=self.dataset,
                    batch_size=self.batch_size,
                    collate_fn=self.collator,
                )
                for batch in dataloader:
                    input_ids = batch["input_ids"].to(model.device)
                    attention_mask = batch["attention_mask"].to(model.device)
                    labels = batch["labels"].to(model.device)
                    captured.clear()
                    model(input_ids=input_ids, attention_mask=attention_mask)
                    hidden = captured["hidden"]
                    mask = labels != -100
                    logits = hidden[mask] @ model.get_output_embeddings().weight.T
                    pred = logits.argmax(-1)
                    correct += (pred == labels[mask]).sum().item()
                    total += mask.sum().item()
        finally:
            handle.remove()

        model.train()
        acc = correct / max(total, 1)
        if self.trainer is not None:
            self.trainer.log({"eval/masked_token_acc": acc})
        return
