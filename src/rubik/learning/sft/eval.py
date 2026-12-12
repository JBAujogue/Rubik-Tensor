import random

import torch
from loguru import logger
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from rubik.engine import Cube
from rubik.learning.sft.collator import CubeMaskingCollator
from rubik.learning.sft.config import TrainConfig
from rubik.learning.sft.data import make_example


def run_eval(config_path: str) -> None:
    cfg = TrainConfig.from_path(config_path)
    eval_config = cfg.eval
    model_path = cfg.out

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    base_model = AutoModelForCausalLM.from_pretrained(**cfg.model.to_dict())
    base_model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(base_model, model_path)
    model.eval()

    rng = random.Random(eval_config.seed)
    correct = total = 0
    for _ in range(eval_config.n):
        cube = Cube(cube_size=cfg.data.cube_size, batch_size=1)
        cube.scramble(
            num_moves=rng.randint(1, eval_config.max_depth),
            seed=rng.randint(0, 10**9),
            outer_only=cfg.data.outer_only,
        )
        collator = CubeMaskingCollator(
            mask_ids=tokenizer.encode(eval_config.mask_text, add_special_tokens=False),
            pad_token_id=tokenizer.pad_token_id or 0,
            cell_mask_prob=eval_config.cell_mask_prob,
            face_mask_prob=0.0,
            seed=rng.randint(0, 10**9),
        )
        batch = collator([make_example(tokenizer, cube.to_grids()[0])])

        with torch.no_grad():
            logits = model(
                input_ids=batch["input_ids"].to(model.device),
                attention_mask=batch["attention_mask"].to(model.device),
            ).logits

        labels = batch["labels"][0]
        pred = logits[0].argmax(-1)
        for i in range(len(labels)):
            if labels[i] != -100:
                total += 1
                correct += int(pred[i].item() == labels[i].item())
    logger.info(f"masked-token accuracy: {correct}/{total} = {correct / max(total, 1):.3f}")
    return
