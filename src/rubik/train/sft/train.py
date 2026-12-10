import importlib.util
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
    def __init__(self, eval_examples, mask_token_id, pad_token_id, mlm_prob, face_mask_prob=0.0, batch_size=32):
        self.eval_examples = eval_examples
        self.collator = CubeMaskingCollator(
            mask_token_id=mask_token_id,
            pad_token_id=pad_token_id,
            mlm_prob=mlm_prob,
            face_mask_prob=face_mask_prob,
            seed=123456,
        )
        self.batch_size = batch_size
        self.trainer = None

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for i in range(0, len(self.eval_examples), self.batch_size):
                batch = self.collator(self.eval_examples[i : i + self.batch_size])
                logits = model(
                    input_ids=batch["input_ids"].to(model.device),
                    attention_mask=batch["attention_mask"].to(model.device),
                ).logits
                labels = batch["labels"].to(model.device)
                pred = logits.argmax(-1)
                mask = labels != -100
                correct += (pred[mask] == labels[mask]).sum().item()
                total += mask.sum().item()
        model.train()
        acc = correct / max(total, 1)
        if self.trainer is not None:
            self.trainer.log({"eval/masked_token_acc": acc})


def run_sft(config):
    cfg = TrainConfig.from_path(config)

    data_cfg = cfg.data
    mask_cfg = cfg.masking
    lora_cfg = cfg.lora
    train_cfg = cfg.training
    track_cfg = cfg.tracking
    seed = cfg.seed

    tok = AutoTokenizer.from_pretrained(cfg.model)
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
        cfg.model,
        quantization_config=bnb,
        device_map="auto",
        attn_implementation=attn_impl,
        use_kernels=train_cfg.use_kernels,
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
        f"mask-state-{cfg.model.split('/')[-1]}-n{data_cfg.examples}-d{data_cfg.max_depth}"
        f"-p{mask_cfg.mlm_prob}-{git_hash()}"
    )
    sft_kwargs = {
        "output_dir": cfg.out,
        "per_device_train_batch_size": train_cfg.batch_size,
        "gradient_accumulation_steps": train_cfg.grad_accum,
        "activation_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "learning_rate": train_cfg.learning_rate,
        "lr_scheduler_type": train_cfg.lr_scheduler,
        "warmup_steps": train_cfg.warmup_steps,
        "max_length": train_cfg.max_length,
        "packing": train_cfg.packing,
        "length_column_name": train_cfg.length_column_name,
        "bf16": train_cfg.bf16,
        "use_liger_kernel": importlib.util.find_spec("liger_kernel") is not None,
        "num_train_epochs": train_cfg.epochs,
        "logging_steps": train_cfg.logging_steps,
        "save_strategy": "epoch",
        "report_to": "trackio",
        "run_name": run_name,
        "seed": seed,
    }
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
    )
    eval_cb.trainer = trainer
    trainer.add_callback(eval_cb)
    trainer.train()
    trainer.save_model(cfg.out)
    tok.save_pretrained(cfg.out)
