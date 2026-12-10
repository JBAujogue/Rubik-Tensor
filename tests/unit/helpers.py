from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import yaml

from rubik.engine import Cube
from rubik.learning.sft.data import FACE_LABELS

STICKER_CHARS = list("URFDLB")


def build_tiny_tokenizer() -> PreTrainedTokenizerFast:
    """In-memory whitespace tokenizer covering the cube-state alphabet (no download)."""
    vocab = {"[UNK]": 0, "[MASK]": 1, "[EOS]": 2}
    for ch in STICKER_CHARS + [":", "U:", "R:", "F:", "D:", "L:", "B:"]:
        vocab.setdefault(ch, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="[EOS]", unk_token="[UNK]")


def solved_grids(cube_size: int) -> list[list[list[str]]]:
    """Grids of a solved cube: face f filled with the f-th letter of FACE_LABELS."""
    return [[[FACE_LABELS[f]] * cube_size for _ in range(cube_size)] for f in range(6)]


def solved_cube(cube_size: int) -> Cube:
    return Cube(cube_size=cube_size, batch_size=1)


def example_config_dict() -> dict:
    """Minimal valid config dict mirroring conf/sft.yaml structure."""
    return {
        "out": "artifacts/checkpoints/test-out",
        "seed": 0,
        "data": {"train_size": 8, "eval_size": 4, "cube_size": 3, "max_depth": 5, "outer_only": False},
        "masking": {"mlm_prob": 0.25, "face_mask_prob": 0.05},
        "lora": {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
        "model": {"pretrained_model_name_or_path": "Qwen/Qwen3.5-4B", "use_kernels": False, "device_map": "cuda:0"},
        "training": {"per_device_train_batch_size": 4, "num_train_epochs": 1.0, "bf16": False},
        "tracking": {"project": "test", "root": "artifacts/trackio"},
        "eval": {"n": 4, "eval_steps": 2, "eval_at_step_zero": True, "max_depth": 5, "mlm_prob": 0.25, "seed": 1},
    }


def write_config(tmp_path, config_dict) -> Path:
    path = Path(tmp_path) / "conf.yaml"
    path.write_text(yaml.safe_dump(config_dict))
    return path
