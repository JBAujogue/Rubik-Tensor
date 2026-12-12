import random

import torch
from loguru import logger
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from rubik.engine import Cube
from rubik.engine.action import sample_moves
from rubik.learning.sft.collator import CubeMaskingCollator
from rubik.learning.sft.config import TrainConfig
from rubik.learning.sft.data import make_example
from rubik.learning.sft.inference import lm_head_bypass, project_logits


def run_eval(config_path: str) -> None:
    cfg = TrainConfig.from_path(config_path)
    eval_config = cfg.eval
    model_path = cfg.out

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    base_model = AutoModelForCausalLM.from_pretrained(**cfg.model.to_dict())
    model = PeftModel.from_pretrained(base_model, model_path)
    model.eval()

    rng = random.Random(eval_config.seed)
    correct = total = 0
    mask_ids = tokenizer.encode(cfg.masking.mask_text, add_special_tokens=False)
    for _ in range(eval_config.n):
        cube = Cube(cube_size=cfg.data.cube_size, batch_size=1)
        cube.scramble(
            num_moves=rng.randint(1, eval_config.max_depth),
            seed=rng.randint(0, 10**9),
            outer_only=cfg.data.outer_only,
        )
        src_grids = cube.to_grids()[0]
        moves = sample_moves(
            num_moves=rng.randint(*cfg.data.move_len_range),
            cube_size=cfg.data.cube_size,
            batch_size=1,
            seed=rng.randint(0, 10**9),
        )
        perm = cube.facet_permutation(moves)[0].tolist()
        cube.apply_moves(moves, history="update")
        ex = make_example(tokenizer, src_grids, moves[0].tolist(), cube.to_grids()[0])
        ex["perm"] = perm
        collator = CubeMaskingCollator(
            mask_ids=mask_ids,
            pad_token_id=tokenizer.pad_token_id or 0,
            mask_cfg=cfg.masking,
            seed=rng.randint(0, 10**9),
        )
        batch = collator([ex])

        labels = batch["labels"][0].to(model.device)
        mask = labels != -100
        with torch.inference_mode(), lm_head_bypass(model) as lm_head:
            hidden = model(
                input_ids=batch["input_ids"].to(model.device),
                attention_mask=batch["attention_mask"].to(model.device),
            ).logits
            pred = project_logits(hidden[0][mask], lm_head.weight).argmax(-1)
        total += mask.sum().item()
        correct += (pred == labels[mask]).sum().item()
    logger.info(f"masked-token accuracy: {correct}/{total} = {correct / max(total, 1):.3f}")
    return
