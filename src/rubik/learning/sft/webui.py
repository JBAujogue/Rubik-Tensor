import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from rubik.engine import Cube
from rubik.interface.plot import CubeVisualizer
from rubik.learning.sft.config import TrainConfig
from rubik.learning.sft.data import masked_grids_to_text

FACE_LABELS = list("ULFRBD")  # same order as Cube.colors / to_grids keys
LETTER_TO_COLOR = {"U": 1, "L": 2, "F": 3, "R": 4, "B": 5, "D": 6}
MASK_STATE = 7  # display-only state value; plot.py maps state-1=6 to black


def predict_masked(model, tokenizer, text: str, mask_id: int) -> dict[int, str]:
    """
    Run the model on a masked prompt; return {mask_rank: predicted_letter}.
    """
    enc = tokenizer(text, add_special_tokens=False, return_tensors="pt")
    ids = enc["input_ids"]
    mask_positions = [i for i, t in enumerate(ids[0].tolist()) if t == mask_id]
    captured = {}
    handle = model.get_output_embeddings().register_forward_hook(lambda m, i, o: captured.__setitem__("h", i[0]))
    try:
        with torch.inference_mode():
            model(input_ids=ids.to(model.device), attention_mask=enc["attention_mask"].to(model.device))
    finally:
        handle.remove()
    weight = model.get_output_embeddings().weight
    logits = captured["h"][0, mask_positions].to(weight.dtype) @ weight.T
    pred_ids = logits.argmax(-1).tolist()
    id_to_letter = {v: k for k, v in LETTER_TO_COLOR.items()}
    return {rank: id_to_letter.get(pid, "U") for rank, pid in enumerate(pred_ids)}


def load_model_and_tokenizer(config_path: str):
    cfg = TrainConfig.from_path(config_path)
    tok = AutoTokenizer.from_pretrained(cfg.out)
    base = AutoModelForCausalLM.from_pretrained(**cfg.model.to_dict())
    base.resize_token_embeddings(len(tok))
    model = PeftModel.from_pretrained(base, cfg.out)
    model.eval()
    return cfg, tok, model


def render(cube: Cube, size: int, selected: set[int] | None = None):
    vis = CubeVisualizer(size)
    state = cube.state.clone()
    if selected:
        for k in selected:
            state[0, k] = MASK_STATE
    disp = Cube(cube_size=size, batch_size=1)
    disp.coord = cube.coord.clone()
    disp.state = state
    disp.history = cube.history.clone()
    return vis(disp.coord[0], disp.state[0], size).update_layout(autosize=False, width=500, height=500)


def app(config_path: str = "conf/sft.yaml", server_port: int = 7861):
    cfg, tok, model = load_model_and_tokenizer(config_path)
    mask_ids = tok.encode(cfg.masking.mask_text, add_special_tokens=False)
    size = cfg.data.cube_size
    n_stickers = 6 * size**2

    def new_cube():
        cube = Cube(cube_size=size, batch_size=1)
        cube.scramble(num_moves=cfg.data.max_depth, seed=None)
        return cube

    def toggle(k, base, selected):
        selected = set(selected)
        selected.symmetric_difference_update({k})
        selected = sorted(selected)
        variants = [
            gr.Button(variant="primary") if i in selected else gr.Button(variant="secondary") for i in range(n_stickers)
        ]
        return base, selected, render(base, size, set(selected)), *variants

    def reset(base):
        variants = [gr.Button(variant="secondary") for _ in range(n_stickers)]
        return base, [], render(base, size), *variants, None

    def unmask(base, selected):
        grids = base.to_grids()[0]
        text = masked_grids_to_text(grids, set(selected))
        preds = predict_masked(model, tok, text, mask_ids)
        right = Cube(cube_size=size, batch_size=1)
        right.coord = base.coord.clone()
        state = base.state.clone()
        for k in selected:
            state[0, k] = LETTER_TO_COLOR.get(preds.get(k, "U"), 1)
        right.state = state
        right.history = base.history.clone()
        return render(right, size)

    with gr.Blocks(fill_height=True) as demo:
        gr.Markdown(
            "Masked cube state recovery — click stickers on the left to mask them, then Unmask to predict on the right."
        )
        base_cube = gr.State(None)
        selected = gr.State([])
        buttons: list[gr.Button] = []
        with gr.Row():
            with gr.Column():
                left_plot = gr.Plot(None, container=False)
                gr.Markdown("**Input cube** (masked stickers in white)")
                for fi, face in enumerate(FACE_LABELS):
                    with gr.Column():
                        gr.Markdown(f"**{face}**")
                        for r in range(size):
                            with gr.Row():
                                for c in range(size):
                                    k = fi * size**2 + r * size + c
                                    btn = gr.Button("■")
                                    buttons.append(btn)
                                    btn.click(
                                        toggle,
                                        [gr.State(k), base_cube, selected],
                                        [base_cube, selected, left_plot, *buttons],
                                    )
            with gr.Column():
                right_plot = gr.Plot(None, container=False)
                gr.Markdown("**LLM prediction**")
        with gr.Row():
            unmask_btn = gr.Button("Unmask (predict)")
            reset_btn = gr.Button("Reset")

        def init():
            cube = new_cube()
            variants = [gr.Button(variant="secondary") for _ in range(n_stickers)]
            return cube, [], render(cube, size), *variants

        demo.load(init, None, [base_cube, selected, left_plot, *buttons])
        unmask_btn.click(unmask, [base_cube, selected], right_plot)
        reset_btn.click(reset, base_cube, [base_cube, selected, left_plot, *buttons, right_plot])

    demo.launch(server_name="0.0.0.0", server_port=server_port)
