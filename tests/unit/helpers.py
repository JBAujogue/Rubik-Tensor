from pathlib import Path

import yaml
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from rubik.engine import Cube

STICKER_CHARS = list("ULFRBD")


def build_tiny_tokenizer() -> PreTrainedTokenizerFast:
    """In-memory per-char tokenizer covering ASCII (no download); each sticker is its own token."""
    import string

    vocab = {"[UNK]": 0, "[EOS]": 1}
    for ch in string.printable:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"."), behavior="isolated")  # 1 char = 1 token
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="[EOS]", unk_token="[UNK]")


def solved_grids(cube_size: int) -> dict:
    """Grids of a solved cube, keyed like Cube.to_grids (color, axis, v)."""
    return Cube(cube_size=cube_size, batch_size=1).to_grids()[0]


def solved_cube(cube_size: int) -> Cube:
    return Cube(cube_size=cube_size, batch_size=1)


def make_sft_example(tokenizer, cube_size: int = 3, seed: int = 0) -> dict:
    """One (source, moves, target) example with its facet permutation, ready for the collator."""
    from rubik.engine.action import sample_moves
    from rubik.learning.sft.data import make_example

    cube = Cube(cube_size=cube_size, batch_size=1)
    cube.scramble(num_moves=4, seed=seed)
    src = cube.to_grids()[0]
    moves = sample_moves(num_moves=3, cube_size=cube_size, batch_size=1, seed=seed + 1)
    perm = cube.facet_permutation(moves)[0].tolist()
    cube.apply_moves(moves, history="update")
    ex = make_example(tokenizer, src, moves[0].tolist(), cube.to_grids()[0])
    ex["perm"] = perm
    return ex


def example_config_dict() -> dict:
    """Minimal valid config dict mirroring conf/sft.yaml structure."""
    return {
        "out": "artifacts/checkpoints/test-out",
        "seed": 0,
        "data": {
            "train_size": 8,
            "eval_size": 4,
            "cube_size": 3,
            "max_depth": 5,
            "move_len_range": [1, 4],
            "outer_only": False,
        },
        "masking": {
            "mask_text": "[MASK]",
            "src_cell_mask_prob": 0.15,
            "src_face_mask_prob": 0.05,
            "src_all_mask_prob": 0.0,
            "tgt_cell_mask_prob": 0.15,
            "tgt_face_mask_prob": 0.05,
            "tgt_all_mask_prob": 0.0,
            "move_mask_prob": 0.1,
            "move_all_mask_prob": 0.0,
            "move_count_dist": {0: 0.7, 1: 0.3},
        },
        "lora": {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
        "model": {"pretrained_model_name_or_path": "Qwen/Qwen3.5-4B", "use_kernels": False, "device_map": "cuda:0"},
        "training": {"per_device_train_batch_size": 4, "num_train_epochs": 1.0, "bf16": False},
        "tracking": {"project": "test", "root": "artifacts/trackio"},
        "eval": {"n": 4, "eval_steps": 2, "eval_at_step_zero": True, "max_depth": 5, "seed": 1},
    }


def write_config(tmp_path, config_dict) -> Path:
    path = Path(tmp_path) / "conf.yaml"
    path.write_text(yaml.safe_dump(config_dict))
    return path
