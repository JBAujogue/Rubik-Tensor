import random
from typing import Any

import torch
from datasets import Dataset

from rubik.engine import Cube
from rubik.engine.action import sample_moves

TASK_PREFIX = (
    "Task: recover the facets and moves masked with '[MASK]'.\n"
    "The cube is NxNxN in a 3d space (X, Y, Z). A state is given face by face; each face is a "
    "grid of color letters keyed by its slice (e.g. 'Face U (slice Z=N)').\n"
    "A move is one line 'axis=A, slice=i, orientation=BC': it rotates slice i (1-based, 1 is the "
    "outermost layer) around axis A; 'orientation' is the rotation plane as an ordered pair "
    "(source axis -> target axis), e.g. about X the base orientation is ZY; swap the pair (YZ) "
    "for the inverse rotation.\n"
)
MASK_TEXT = "[MASK]"


def grids_to_text(
    grids: dict[tuple[str, str, int], list[list[str]]],
    header: str = "",
) -> tuple[str, list[tuple[int, int]], list[list[tuple[int, int]]]]:
    """
    Render face grids to text. Returns the text, the character span of each sticker,
    and the character spans grouped per face.
    """
    text = header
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


def sections_to_text(
    src_grids: dict[tuple[str, str, int], list[list[str]]],
    moves: list[tuple[int, int, int]],
    tgt_grids: dict[tuple[str, str, int], list[list[str]]],
) -> tuple[str, dict[str, Any]]:
    """
    Build the full prompt text (source state / moves / target state) and record the
    character span of every maskable unit: source stickers (+face groups), move lines,
    target stickers (+face groups).
    """
    from rubik.engine.action import move_to_text

    text = TASK_PREFIX
    src_text, src_spans, src_groups = grids_to_text(src_grids, header="Source state:\n")
    text += src_text
    move_spans: list[tuple[int, int]] = []
    text += "Moves:\n"
    for m in moves:
        start = len(text)
        text += move_to_text(torch.tensor(m)) + "\n"
        move_spans.append((start, len(text) - 1))
    tgt_text, tgt_spans, tgt_groups = grids_to_text(tgt_grids, header="Target state:\n")
    text += tgt_text
    spans = {
        "src_spans": src_spans,
        "src_groups": src_groups,
        "move_spans": move_spans,
        "tgt_spans": tgt_spans,
        "tgt_groups": tgt_groups,
    }
    return text, spans


def make_example(
    tokenizer,
    src_grids: dict[tuple[str, str, int], list[list[str]]],
    moves: list[tuple[int, int, int]],
    tgt_grids: dict[tuple[str, str, int], list[list[str]]],
) -> dict[str, Any]:
    """Full pipeline: source grids + move triples + target grids -> prompt text -> tokens with spans."""
    text, char = sections_to_text(src_grids, moves, tgt_grids)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = enc["input_ids"]
    offsets: list[tuple[int, int]] = enc["offset_mapping"]

    def to_token_span(cs: int, ce: int) -> tuple[int, int]:
        toks = [i for i, (a, b) in enumerate(offsets) if a < ce and b > cs]
        return (toks[0], toks[-1] + 1)

    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    return {
        "input_ids": ids,
        "length": len(ids),
        "src_spans": [to_token_span(cs, ce) for cs, ce in char["src_spans"]],
        "src_groups": [[to_token_span(cs, ce) for cs, ce in g] for g in char["src_groups"]],
        "move_spans": [to_token_span(cs, ce) for cs, ce in char["move_spans"]],
        "tgt_spans": [to_token_span(cs, ce) for cs, ce in char["tgt_spans"]],
        "tgt_groups": [[to_token_span(cs, ce) for cs, ce in g] for g in char["tgt_groups"]],
    }


def generate_dataset(
    tokenizer,
    cube_size: int,
    max_depth: int,
    move_len_range: list[int],
    n_examples: int,
    outer_only: bool,
    seed: int = 0,
    chunk: int = 256,
) -> Dataset:
    """
    Generate (source state, moves, target state) triplets: scramble a cube, record the
    source state, apply a fresh move sequence, record the target state. Each example also
    carries the facet permutation of the move sequence (perm[j] = source facet of target j).
    """
    rng = random.Random(seed)
    examples = []
    done = 0
    while done < n_examples:
        batch_size = min(chunk, n_examples - done)
        cube = Cube(cube_size=cube_size, batch_size=batch_size)
        cube.scramble(num_moves=rng.randint(1, max_depth), seed=seed + done, outer_only=outer_only)
        src_grids = cube.to_grids()
        n_moves = rng.randint(move_len_range[0], move_len_range[1])
        moves = sample_moves(num_moves=n_moves, cube_size=cube_size, batch_size=batch_size, seed=seed + done + 1)
        perm = cube.facet_permutation(moves)
        cube.apply_moves(moves, history="update")
        tgt_grids = cube.to_grids()
        for i in range(batch_size):
            ex = make_example(tokenizer, src_grids[i], cube.history[i].tolist(), tgt_grids[i])
            ex["perm"] = perm[i].tolist()
            examples.append(ex)
        done += batch_size

    return Dataset.from_list(examples)
