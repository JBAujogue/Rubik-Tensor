import random
from typing import Any

from datasets import Dataset

from rubik.engine import Cube

TASK_PREFIX = "Task: recover the masked stickers of the cube state.\n"


def masked_grids_to_text(grids: dict[str, list[list[str]]], masked: set[int]) -> str:
    """
    Render grids to prompt text, replacing masked sticker letters by [MASK].
    """
    text = TASK_PREFIX
    k = 0
    for face, grid in grids.items():
        text += f"{face}:\n"
        for row in grid:
            for ch in row:
                text += " [MASK]" if k in masked else f" {ch}"
                k += 1
            text += "\n"
    return text


def grids_to_text(
    grids: dict[tuple[str, str, int], list[list[str]]],
) -> tuple[str, list[tuple[int, int]], list[list[tuple[int, int]]]]:
    """
    Render face grids to text (cube -> grids -> str).
    Returns the text, the character span of each sticker, and the character spans grouped per face.
    """
    axes = ["X", "Y", "Z"]
    text = TASK_PREFIX
    sticker_spans: list[tuple[int, int]] = []
    face_groups: list[list[tuple[int, int]]] = []
    for (face, ax, v), grid in grids.items():
        frame = [a for a in axes if a != ax]
        text += (
            f"Face {face} (slice {ax}={v} of the 3d space with coordinates (X, Y, Z), "
            f"expressed as a 2d grid in the frame ({frame[0]}, {frame[1]})):\n"
        )
        group: list[tuple[int, int]] = []
        for row in grid:
            for ch in row:
                start = len(text)
                text += " " + ch
                group.append((start, len(text)))
                sticker_spans.append((start, len(text)))
            text += "\n"
        face_groups.append(group)
    return text, sticker_spans, face_groups


def make_example(tokenizer, grids: dict[tuple[str, str, int], list[list[str]]]) -> dict[str, Any]:
    """
    Full pipeline: cube grids -> template text -> tokens with spans.
    """
    text, char_spans, char_groups = grids_to_text(grids)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = enc["input_ids"]
    offsets: list[tuple[int, int]] = enc["offset_mapping"]

    def to_token_span(cs: int, ce: int) -> tuple[int, int]:
        toks = [i for i, (a, b) in enumerate(offsets) if a < ce and b > cs]
        return (toks[0], toks[-1] + 1)

    sticker_spans = [to_token_span(cs, ce) for cs, ce in char_spans]
    face_groups = [[to_token_span(cs, ce) for cs, ce in group] for group in char_groups]
    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    return {
        "input_ids": ids,
        "length": len(ids),
        "sticker_spans": sticker_spans,
        "face_groups": face_groups,
    }


def generate_dataset(
    tokenizer,
    cube_size: int,
    max_depth: int,
    n_examples: int,
    outer_only: bool,
    seed: int = 0,
    chunk: int = 256,
) -> Dataset:
    rng = random.Random(seed)
    examples = []
    done = 0
    while done < n_examples:
        # generate a batch of scrambled cubes
        batch_size = min(chunk, n_examples - done)
        num_moves = rng.randint(1, max_depth)
        cube = Cube(cube_size=cube_size, batch_size=batch_size)
        cube.scramble(num_moves=num_moves, seed=seed + done, outer_only=outer_only)

        # collect each cube's grid of facets
        examples += [make_example(tokenizer, cube.to_grids(i)) for i in range(batch_size)]
        done += batch_size

    return Dataset.from_list(examples)
