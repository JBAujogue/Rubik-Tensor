import argparse
import random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from rubik.train.sft.data import make_example
from rubik.train.sft.engine import scramble_batch
from rubik.train.sft.collator import CubeMaskingCollator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="./cube-sft-out")
    p.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--max-depth", type=int, default=20)
    p.add_argument("--size", type=int, default=3)
    p.add_argument("--mlm-prob", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, args.model)
    model.eval()

    rng = random.Random(args.seed)
    correct = total = 0
    for _ in range(args.n):
        cube = scramble_batch(args.size, 1, rng.randint(1, args.max_depth), seed=rng.randint(0, 10**9))
        ex = make_example(tok, cube.to_grids(0))
        collator = CubeMaskingCollator(
            mask_token_id=tok.convert_tokens_to_ids("[MASK]"),
            pad_token_id=tok.pad_token_id or 0,
            mlm_prob=args.mlm_prob,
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


if __name__ == "__main__":
    main()
