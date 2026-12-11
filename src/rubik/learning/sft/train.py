import os
import subprocess
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from rubik.learning.sft.callback import MaskedEvalCallback
from rubik.learning.sft.collator import CubeMaskingCollator
from rubik.learning.sft.config import TrainConfig
from rubik.learning.sft.data import generate_dataset


def run_sft(config_path: str) -> None:
    # load configs
    cfg = TrainConfig.from_path(config_path)
    data_cfg = cfg.data
    mask_cfg = cfg.masking
    lora_cfg = cfg.lora
    track_cfg = cfg.tracking
    seed = cfg.seed
    out_path = Path(cfg.out)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(f"output directory '{cfg.out}' is not empty")

    # set run name and tracking
    run_name = generate_run_name(task="mask-state", config=cfg)
    os.environ.setdefault("TRACKIO_PROJECT", track_cfg.project)
    os.environ.setdefault("TRACKIO_ROOT", str(Path(track_cfg.root).resolve()))

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.pretrained_model_name_or_path)
    if "[MASK]" not in tokenizer.get_vocab():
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
    # TODO: eval events blow up the GPU ram
    callback = MaskedEvalCallback(
        eval_dataset,
        mask_token_id=mask_id,
        pad_token_id=tokenizer.pad_token_id or 0,
        mlm_prob=mask_cfg.mlm_prob,
        face_mask_prob=mask_cfg.face_mask_prob,
        eval_steps=cfg.eval.eval_steps,
        eval_at_step_zero=cfg.eval.eval_at_step_zero,
        batch_size=cfg.eval.batch_size,
    )
    callback.trainer = trainer
    trainer.add_callback(callback)

    # train and save tokenizer and model
    trainer.train()
    trainer.save_model(cfg.out)
    tokenizer.save_pretrained(cfg.out)
    return


def generate_run_name(task: str, config: TrainConfig) -> str:
    return (
        f"{task}"
        f"-{config.model.pretrained_model_name_or_path.split('/')[-1]}"
        f"-n{config.data.train_size}"
        f"-d{config.data.max_depth}"
        f"-p{config.masking.mlm_prob}"
        f"-{git_hash()}"
    )


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"
