import random

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from rubik.train.sft.data import make_example
from rubik.train.sft.config import TrainConfig
from rubik.train.sft.engine import scramble_batch
from rubik.train.sft.collator import CubeMaskingCollator


def run_eval(config):
    cfg = TrainConfig.from_path(config)
    ev = cfg.eval
    model_path = cfg.out
    base = cfg.model_name

    tok = AutoTokenizer.from_pretrained(model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="auto", use_kernels=cfg.model.use_kernels
    )
    model = PeftModel.from_pretrained(base_model, model_path)
    model.eval()

    rng = random.Random(ev.seed)
    correct = total = 0
    for _ in range(ev.n):
        cube = scramble_batch(cfg.data.cube_size, 1, rng.randint(1, ev.max_depth), seed=rng.randint(0, 10**9))
        ex = make_example(tok, cube.to_grids(0))
        collator = CubeMaskingCollator(
            mask_token_id=tok.convert_tokens_to_ids("[MASK]"),
            pad_token_id=tok.pad_token_id or 0,
            mlm_prob=ev.mlm_prob,
            face_mask_prob=0.0,
            seed=rng.randint(0, 10**9),
        )
        batch = collator([ex])
        with torch.no_grad():
            logits = model(
                input_ids=batch["input_ids"].to(model.device), attention_mask=batch["attention_mask"].to(model.device)
            ).logits
        labels = batch["labels"][0]
        pred = logits[0].argmax(-1)
        for i in range(len(labels)):
            if labels[i] != -100:
                total += 1
                correct += int(pred[i].item() == labels[i].item())
    print(f"masked-token accuracy: {correct}/{total} = {correct / max(total, 1):.3f}")
