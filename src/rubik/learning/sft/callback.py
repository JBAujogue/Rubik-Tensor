import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import TrainerCallback

from rubik.learning.sft.collator import MOVE, SRC, TGT, CubeMaskingCollator
from rubik.learning.sft.inference import lm_head_bypass, project_logits


class MaskedEvalCallback(TrainerCallback):
    def __init__(
        self,
        dataset: Dataset,
        collator: CubeMaskingCollator,
        batch_size: int = 8,
        eval_steps: int = 200,
        eval_at_step_zero: bool = False,
    ):
        self.dataset = dataset
        self.collator = collator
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
        sec_correct = {"src": 0, "move": 0, "tgt": 0}
        sec_total = {"src": 0, "move": 0, "tgt": 0}
        # bypass the lm_head so the forward pass returns hidden states instead of
        # materializing the full (batch x seq x vocab) logits tensor
        with torch.inference_mode(), lm_head_bypass(model) as lm_head:
            dataloader = DataLoader(
                dataset=self.dataset,
                batch_size=self.batch_size,
                collate_fn=self.collator,
            )
            for batch in dataloader:
                input_ids = batch["input_ids"].to(model.device)
                attention_mask = batch["attention_mask"].to(model.device)
                labels = batch["labels"].to(model.device)
                section = batch["section"].to(model.device)
                hidden = model(input_ids=input_ids, attention_mask=attention_mask).logits
                mask = labels != -100
                pred = project_logits(hidden[mask], lm_head.weight).argmax(-1)
                correct += (pred == labels[mask]).sum().item()
                total += mask.sum().item()
                sec_of_masked = section[mask]
                for name, code in (("src", SRC), ("move", MOVE), ("tgt", TGT)):
                    sel = sec_of_masked == code
                    sec_correct[name] += (pred[sel] == labels[mask][sel]).sum().item()
                    sec_total[name] += sel.sum().item()

        model.train()
        metrics = {"eval/masked_token_acc": correct / max(total, 1)}
        for name in ("src", "move", "tgt"):
            metrics[f"eval/{name}_acc"] = sec_correct[name] / max(sec_total[name], 1)
        if self.trainer is not None:
            self.trainer.log(metrics)
        return


class MaskCurriculumCallback(TrainerCallback):
    """Swap the collator's mask_cfg at epoch boundaries according to mask_cfg.curriculum."""

    def __init__(self, collator: CubeMaskingCollator, base_mask_cfg):
        self.collator = collator
        self.base_mask_cfg = base_mask_cfg

    def on_epoch_end(self, args, state, control, **kwargs) -> None:
        if self.base_mask_cfg.curriculum:
            self.collator.mask_cfg = self.base_mask_cfg.phase_at(state.epoch)
        return
