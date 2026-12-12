import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from rubik.engine import Cube
from rubik.engine.action import build_moves_from_expr
from rubik.interface.plot import CubeVisualizer
from rubik.learning.sft.collator import MOVE, TGT, CubeMaskingCollator
from rubik.learning.sft.config import MaskingConfig, TrainConfig
from rubik.learning.sft.data import make_example

LETTER_TO_COLOR = {"U": 1, "L": 2, "F": 3, "R": 4, "B": 5, "D": 6}


def load_model_and_tokenizer(config_path: str):
    cfg = TrainConfig.from_path(config_path)
    tok = AutoTokenizer.from_pretrained(cfg.out)
    base = AutoModelForCausalLM.from_pretrained(**cfg.model.to_dict())
    model = PeftModel.from_pretrained(base, cfg.out)
    model.eval()
    return cfg, tok, model


def render(cube: Cube, size: int):
    vis = CubeVisualizer(size)
    return vis(cube.coord[0], cube.state[0], size).update_layout(autosize=False, width=500, height=500)


def predict_section(model, tok, ex: dict, mask_ids: list[int], section: int) -> tuple[list[int], list[int]]:
    """
    Mask the whole given section (TGT or MOVE) of the example and return
    (supervised token positions, predicted token ids) at those positions.
    """
    force = MaskingConfig(
        src_cell_mask_prob=0.0,
        src_face_mask_prob=0.0,
        src_all_mask_prob=0.0,
        tgt_cell_mask_prob=0.0,
        tgt_face_mask_prob=0.0,
        tgt_all_mask_prob=1.0 if section == TGT else 0.0,
        move_mask_prob=0.0,
        move_all_mask_prob=1.0 if section == MOVE else 0.0,
        move_count_dist={0: 1.0},
    )
    collator = CubeMaskingCollator(mask_ids=mask_ids, pad_token_id=tok.pad_token_id or 0, mask_cfg=force, seed=0)
    batch = collator([ex])
    labels = batch["labels"].to(model.device)
    sel = (labels != -100) & (batch["section"].to(model.device) == section)
    positions = sel[0].nonzero().flatten().tolist()

    lm_head = model.get_output_embeddings()
    orig_forward = lm_head.forward
    lm_head.forward = lambda hidden, *args, **kwargs: hidden
    try:
        with torch.inference_mode():
            hidden = model(
                input_ids=batch["input_ids"].to(model.device),
                attention_mask=batch["attention_mask"].to(model.device),
            ).logits
    finally:
        lm_head.forward = orig_forward
    weight = lm_head.weight
    logits = hidden[0][sel[0]].to(weight.dtype) @ weight.T
    return positions, logits.argmax(-1).tolist()


def predict_target_cube(model, tok, ex: dict, mask_ids: list[int], src: Cube) -> Cube:
    """Predict the full target state; return a cube with predicted facet colors."""
    _, pred_ids = predict_section(model, tok, ex, mask_ids, TGT)
    id_to_letter = {v: k for k, v in LETTER_TO_COLOR.items()}
    letters = [id_to_letter.get(pid, "U") for pid in pred_ids]
    right = Cube(cube_size=src.cube_size, batch_size=1)
    right.coord = src.coord.clone()
    state = torch.arange(1, 6 * src.cube_size**2 + 1, dtype=torch.int64).unsqueeze(0)
    for j, letter in enumerate(letters[: 6 * src.cube_size**2]):
        state[0, j] = LETTER_TO_COLOR.get(letter, 1)
    right.state = state
    right.history = torch.empty((1, 0, 3), dtype=torch.int64)
    return right


def predict_moves_text(model, tok, ex: dict, mask_ids: list[int]) -> str:
    """Predict the masked move sequence; return one text line per move."""
    positions, pred_ids = predict_section(model, tok, ex, mask_ids, MOVE)
    n_moves = len(ex["move_spans"])
    k = len(mask_ids)
    lines = []
    for m in range(n_moves):
        chunk = pred_ids[m * k : (m + 1) * k]
        lines.append(tok.decode(chunk).strip())
    return "\n".join(lines)


def app(config_path: str = "conf/sft.yaml", server_port: int = 7861):
    cfg, tok, model = load_model_and_tokenizer(config_path)
    mask_ids = tok.encode(cfg.masking.mask_text, add_special_tokens=False)
    size = cfg.data.cube_size

    def solved_cube():
        return Cube(cube_size=size, batch_size=1)

    def apply_moves(cur, expr):
        """Apply the entered moves to the left cube without recording history."""
        moves = build_moves_from_expr(expr).unsqueeze(0)
        cur.apply_moves(moves, history=None)
        return cur, render(cur, size)

    def reset():
        cube = solved_cube()
        return cube, cube, render(cube, size), None, ""

    def predict(src, cur, expr):
        moves = build_moves_from_expr(expr).unsqueeze(0)
        ex = make_example(tok, src.to_grids()[0], moves[0].tolist(), cur.to_grids()[0])
        ex["perm"] = src.facet_permutation(moves)[0].tolist()
        right = predict_target_cube(model, tok, ex, mask_ids, src)
        moves_text = predict_moves_text(model, tok, ex, mask_ids)
        return render(right, size), moves_text

    with gr.Blocks(fill_height=True) as demo:
        gr.Markdown(
            "Cube move task — type a move sequence (e.g. 'X1 Y2i'), Apply to transform the left cube "
            "(no history), then Predict: the right cube is the LLM-predicted target state and the text "
            "box is the LLM-predicted move sequence."
        )
        src_cube = gr.State(None)
        cur_cube = gr.State(None)
        with gr.Row():
            with gr.Column():
                left_plot = gr.Plot(None, container=False)
                gr.Markdown("**Actual target** (left cube after applying the moves)")
            with gr.Column():
                right_plot = gr.Plot(None, container=False)
                gr.Markdown("**LLM-predicted target state**")
        with gr.Row():
            moves_box = gr.Textbox(value="X1 Y2i", label="Move sequence (engine expr syntax)")
            apply_btn = gr.Button("Apply moves")
            predict_btn = gr.Button("Predict")
            reset_btn = gr.Button("Reset")
        pred_moves = gr.Textbox(label="LLM-predicted move sequence", interactive=False)

        def init():
            cube = solved_cube()
            return cube, cube, render(cube, size), None, ""

        demo.load(init, None, [src_cube, cur_cube, left_plot, right_plot, pred_moves])
        apply_btn.click(apply_moves, [cur_cube, moves_box], [cur_cube, left_plot])
        predict_btn.click(predict, [src_cube, cur_cube, moves_box], [right_plot, pred_moves])
        reset_btn.click(reset, None, [src_cube, cur_cube, left_plot, right_plot, pred_moves])

    demo.launch(server_name="0.0.0.0", server_port=server_port)
