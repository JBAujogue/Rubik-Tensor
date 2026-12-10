import inspect
import os
import subprocess
from pathlib import Path
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainerCallback
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

from rubik.train.sft.collator import CubeMaskingCollator

from rubik.train.sft.config import TrainConfig
from rubik.train.sft.data import generate_dataset


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


class MaskedEvalCallback(TrainerCallback):
    def __init__(
        self,
        eval_examples,
        mask_token_id,
        pad_token_id,
        mlm_prob,
        face_mask_prob=0.0,
        batch_size=32,
        eval_steps=200,
        eval_at_step_zero=False,
    ):
        self.eval_examples = eval_examples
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

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.eval_steps == 0 and (state.global_step > 0 or self.eval_at_step_zero):
            self._run_eval(model)

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        self._run_eval(model)

    def _run_eval(self, model):
        model.eval()
        correct = 0
        total = 0
        captured = {}

        def hook(module, inputs, output):
            captured["hidden"] = inputs[0]

        handle = model.get_output_embeddings().register_forward_hook(hook)
        try:
            with torch.inference_mode():
                for i in range(0, len(self.eval_examples), self.batch_size):
                    batch = self.collator(self.eval_examples[i : i + self.batch_size])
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


def run_sft(config):
    cfg = TrainConfig.from_path(config)

    data_cfg = cfg.data
    mask_cfg = cfg.masking
    lora_cfg = cfg.lora
    track_cfg = cfg.tracking
    seed = cfg.seed

    tok = AutoTokenizer.from_pretrained(cfg.model.name)
    tok.add_special_tokens({"additional_special_tokens": ["[MASK]"]})
    mask_id = tok.convert_tokens_to_ids("[MASK]")

    examples = generate_dataset(
        tok,
        data_cfg.examples,
        cube_size=data_cfg.cube_size,
        max_depth=data_cfg.max_depth,
        seed=seed,
        outer_only=not data_cfg.all_slices,
    )
    eval_examples = generate_dataset(
        tok,
        data_cfg.eval_examples,
        cube_size=data_cfg.cube_size,
        max_depth=data_cfg.max_depth,
        seed=seed + 10**6,
        outer_only=not data_cfg.all_slices,
    )
    ds = Dataset.from_list(examples)

    try:
        import flash_attn  # noqa: F401

        attn_impl = "flash_attention_2"
    except ImportError:
        attn_impl = "sdpa"

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        quantization_config=bnb,
        attn_implementation=attn_impl,
        **cfg.model.load_kwargs(),
    )
    model.resize_token_embeddings(len(tok))

    lora = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        target_modules=lora_cfg.target_modules,
        task_type="CAUSAL_LM",
    )

    os.environ.setdefault("TRACKIO_PROJECT", track_cfg.project)
    os.environ.setdefault("TRACKIO_ROOT", str(Path(track_cfg.root).resolve()))
    run_name = (
        f"mask-state-{cfg.model.name.split('/')[-1]}-n{data_cfg.examples}-d{data_cfg.max_depth}"
        f"-p{mask_cfg.mlm_prob}-{git_hash()}"
    )
    sft_kwargs = cfg.sft_kwargs(run_name)
    valid = set(inspect.signature(SFTConfig.__init__).parameters)
    unknown = sorted(set(sft_kwargs) - valid)
    if unknown:
        from importlib.metadata import version

        raise TypeError(
            f"SFTConfig got unknown kwargs (trl {version('trl')}, transformers {version('transformers')}): {unknown}"
        )
    sft_cfg = SFTConfig(**sft_kwargs)

    collator = CubeMaskingCollator(
        mask_token_id=mask_id,
        pad_token_id=tok.pad_token_id or 0,
        mlm_prob=mask_cfg.mlm_prob,
        face_mask_prob=mask_cfg.face_mask_prob,
        seed=seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds,
        data_collator=collator,
        peft_config=lora,
        processing_class=tok,
    )
    eval_cb = MaskedEvalCallback(
        eval_examples,
        mask_token_id=mask_id,
        pad_token_id=tok.pad_token_id or 0,
        mlm_prob=mask_cfg.mlm_prob,
        face_mask_prob=mask_cfg.face_mask_prob,
        eval_steps=cfg.eval.eval_steps,
        eval_at_step_zero=cfg.eval.eval_at_step_zero,
    )
    eval_cb.trainer = trainer
    trainer.add_callback(eval_cb)
    trainer.train()
    trainer.save_model(cfg.out)
    tok.save_pretrained(cfg.out)
