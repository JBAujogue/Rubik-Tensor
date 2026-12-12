from transformers import Qwen2Config, Qwen2ForCausalLM

from rubik.engine import Cube
from rubik.engine.action import sample_moves
from rubik.learning.sft.collator import MOVE, TGT
from rubik.learning.sft.data import make_example
from rubik.learning.sft.webui import predict_moves_text, predict_section, predict_target_cube


def tiny_model():
    cfg = Qwen2Config(
        vocab_size=1000,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=2048,
    )
    return Qwen2ForCausalLM(cfg).eval()


def make_ex(tok, cube_size=3):
    cube = Cube(cube_size=cube_size, batch_size=1)
    cube.scramble(num_moves=4, seed=0)
    src = cube.to_grids()[0]
    moves = sample_moves(num_moves=3, cube_size=cube_size, batch_size=1, seed=1)
    perm = cube.facet_permutation(moves)[0].tolist()
    cube.apply_moves(moves, history="update")
    ex = make_example(tok, src, moves[0].tolist(), cube.to_grids()[0])
    ex["perm"] = perm
    return ex, cube


def test_predict_section_target(tiny_tokenizer):
    model = tiny_model()
    mask_ids = tiny_tokenizer.encode("[MASK]", add_special_tokens=False)
    ex, _ = make_ex(tiny_tokenizer)
    positions, preds = predict_section(model, tiny_tokenizer, ex, mask_ids, TGT)
    assert len(positions) == len(preds) == 6 * 3**2  # one supervised token per target facet


def test_predict_section_moves(tiny_tokenizer):
    model = tiny_model()
    mask_ids = tiny_tokenizer.encode("[MASK]", add_special_tokens=False)
    ex, _ = make_ex(tiny_tokenizer)
    positions, preds = predict_section(model, tiny_tokenizer, ex, mask_ids, MOVE)
    k = len(mask_ids)
    assert len(positions) == len(preds) > 0
    assert len(preds) <= len(ex["move_spans"]) * k


def test_predict_target_cube_and_moves(tiny_tokenizer):
    model = tiny_model()
    mask_ids = tiny_tokenizer.encode("[MASK]", add_special_tokens=False)
    ex, cube = make_ex(tiny_tokenizer)
    src = Cube(cube_size=3, batch_size=1)
    right = predict_target_cube(model, tiny_tokenizer, ex, mask_ids, src)
    assert right.state.shape == (1, 54)
    text = predict_moves_text(model, tiny_tokenizer, ex, mask_ids)
    assert isinstance(text, str) and len(text.splitlines()) <= len(ex["move_spans"])
