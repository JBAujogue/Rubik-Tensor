import random
from typing import Any

from datasets import Dataset

from rubik.engine import Cube

MASK_TEXT = "[MASK]"
TASK_PREFIX = f"Task: recover the stickers masked with '{MASK_TEXT}' of the NxNxN rubik cube of a 3d space (X, Y, Z).\n"


def masked_grids_to_text(
    grids: dict[tuple[str, str, int], list[list[str]]], masked: set[int], mask_text: str = MASK_TEXT
) -> str:
    """Render grids to prompt text, replacing masked sticker letters by mask_text."""
    masked_grids = {}
    k = 0
    for key, grid in grids.items():
        rows = []
        for row in grid:
            new_row = []
            for ch in row:
                new_row.append(mask_text if k in masked else ch)
                k += 1
            rows.append(new_row)
        masked_grids[key] = rows
    text, _, _ = grids_to_text(masked_grids)
    return text


def grids_to_text(
    grids: dict[tuple[str, str, int], list[list[str]]],
) -> tuple[str, list[tuple[int, int]], list[list[tuple[int, int]]]]:
    """
    Render face grids to text (cube -> grids -> str).
    Returns the text, the character span of each sticker, and the character spans grouped per face.
    """
    text = TASK_PREFIX
    sticker_spans: list[tuple[int, int]] = []
    face_groups: list[list[tuple[int, int]]] = []
    for (face, ax, v), grid in grids.items():
        text += f"Face {face} (slice {ax}={v}):\n"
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
        examples += [make_example(tokenizer, grid) for grid in cube.to_grids()]
        done += batch_size

    return Dataset.from_list(examples)
