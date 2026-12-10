import os
import subprocess
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainerCallback
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

from rubik.learning.sft.collator import CubeMaskingCollator
from rubik.learning.sft.config import TrainConfig
from rubik.learning.sft.data import generate_dataset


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


def run_sft(config_path: str) -> None:
    # load configs
    cfg = TrainConfig.from_path(config_path)
    data_cfg = cfg.data
    mask_cfg = cfg.masking
    lora_cfg = cfg.lora
    track_cfg = cfg.tracking
    seed = cfg.seed
    # TODO: assert that cfg.out is non-existent or an empty folder

    # set run name and tracking
    os.environ.setdefault("TRACKIO_PROJECT", track_cfg.project)
    os.environ.setdefault("TRACKIO_ROOT", str(Path(track_cfg.root).resolve()))
    run_name = (
        f"mask-state"
        f"-{cfg.model.pretrained_model_name_or_path.split('/')[-1]}"
        f"-n{data_cfg.train_size}"
        f"-d{data_cfg.max_depth}"
        f"-p{mask_cfg.mlm_prob}"
        f"-{git_hash()}"
    )
    # load tokenizer
    # TODO: add the mask token only if not present in tokenizer vocab
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.pretrained_model_name_or_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[MASK]"]})
    mask_id = tokenizer.convert_tokens_to_ids("[MASK]")

    # load model
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(**cfg.model.to_dict(), quantization_config=bnb)
    model.resize_token_embeddings(len(tokenizer))

    # generate train and eval datasets
    train_dataset = generate_dataset(
        tokenizer=tokenizer,
        cube_size=data_cfg.cube_size,
        max_depth=data_cfg.max_depth,
        n_examples=data_cfg.train_size,
        outer_only=data_cfg.outer_only,
        seed=seed,
    )
    eval_dataset = generate_dataset(
        tokenizer=tokenizer,
        cube_size=data_cfg.cube_size,
        max_depth=data_cfg.max_depth,
        n_examples=data_cfg.eval_size,
        outer_only=data_cfg.outer_only,
        seed=seed + 10**6,
    )
    # prepare trainer
    lora_config = LoraConfig(**lora_cfg.to_dict(), task_type="CAUSAL_LM")
    sft_config = SFTConfig(**cfg.sft_kwargs(run_name))
    collator = CubeMaskingCollator(
        mask_token_id=mask_id,
        pad_token_id=tokenizer.pad_token_id,
        seed=seed,
        **mask_cfg.to_dict(),
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        data_collator=collator,
        peft_config=lora_config,
        processing_class=tokenizer,
    )
    callback = MaskedEvalCallback(
        eval_dataset,
        mask_token_id=mask_id,
        pad_token_id=tokenizer.pad_token_id or 0,
        mlm_prob=mask_cfg.mlm_prob,
        face_mask_prob=mask_cfg.face_mask_prob,
        eval_steps=cfg.eval.eval_steps,
        eval_at_step_zero=cfg.eval.eval_at_step_zero,
    )
    callback.trainer = trainer
    trainer.add_callback(callback)

    # train and save tokenizer and model
    trainer.train()
    trainer.save_model(cfg.out)
    tokenizer.save_pretrained(cfg.out)
    return


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"
