import argparse
import subprocess

import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainerCallback
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

from rubik.train.sft.collator import CubeMaskingCollator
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

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        try:
            import mlflow

            run = mlflow.active_run()
            if run is not None:
                mlflow.set_tag("git_commit", git_hash())
        except Exception:
            pass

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--examples", type=int, default=50000)
    p.add_argument("--max-depth", type=int, default=20)
    p.add_argument("--size", type=int, default=3)
    p.add_argument("--all-slices", action="store_true")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--out", default="./cube-sft-out")
    p.add_argument("--mlm-prob", type=float, default=0.25)
    p.add_argument("--face-mask-prob", type=float, default=0.05)
    p.add_argument("--eval-examples", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.add_special_tokens({"additional_special_tokens": ["[MASK]", "<task:mask-state>"]})
    mask_id = tok.convert_tokens_to_ids("[MASK]")

    examples = generate_dataset(
        tok,
        args.examples,
        cube_size=args.size,
        max_depth=args.max_depth,
        seed=args.seed,
        outer_only=not args.all_slices,
    )
    eval_examples = generate_dataset(
        tok,
        args.eval_examples,
        cube_size=args.size,
        max_depth=args.max_depth,
        seed=args.seed + 10**6,
        outer_only=not args.all_slices,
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
        args.model,
        quantization_config=bnb,
        device_map="auto",
        attn_implementation=attn_impl,
    )
    model.resize_token_embeddings(len(tok))

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )

    run_name = (
        f"mask-state-{args.model.split('/')[-1]}-n{args.examples}-d{args.max_depth}-p{args.mlm_prob}-{git_hash()}"
    )
    cfg = SFTConfig(
        output_dir=args.out,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        activation_checkpointing=True,
        optim="paged_adamw_8bit",
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_length=512,
        packing=False,
        group_by_length=True,
        bf16=True,
        use_liger_kernel=True,
        num_train_epochs=args.epochs,
        logging_steps=20,
        save_strategy="epoch",
        report_to=["tensorboard", "mlflow"],
        run_name=run_name,
        seed=args.seed,
    )

    collator = CubeMaskingCollator(
        mask_token_id=mask_id,
        pad_token_id=tok.pad_token_id or 0,
        mlm_prob=args.mlm_prob,
        face_mask_prob=args.face_mask_prob,
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        data_collator=collator,
        peft_config=lora,
        processing_class=tok,
    )
    eval_cb = MaskedEvalCallback(
        eval_examples,
        mask_token_id=mask_id,
        pad_token_id=tok.pad_token_id or 0,
        mlm_prob=args.mlm_prob,
        face_mask_prob=args.face_mask_prob,
    )
    eval_cb.trainer = trainer
    trainer.add_callback(eval_cb)
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)


if __name__ == "__main__":
    main()
