import random
from typing import Any

from datasets import Dataset

from rubik.engine import Cube

# TODO: let the labels be the keys of a dict cube.to_grids(index)
FACE_LABELS = ["U", "R", "F", "D", "L", "B"]
TASK_PREFIX = "Task: recover the masked stickers of the cube state.\n"


# TODO: make a more systematic cube --> grids --[template]--> str --[tokenize]--> tokens
def make_example(tokenizer, grids) -> dict[str, Any]:
    ids = tokenizer.encode(TASK_PREFIX, add_special_tokens=False)
    sticker_spans = []
    face_groups = []
    for face, grid in zip(FACE_LABELS, grids, strict=False):
        ids += tokenizer.encode(face + ":\n", add_special_tokens=False)
        group = []
        for row in grid:
            for ch in row:
                piece_ids = tokenizer.encode(" " + ch, add_special_tokens=False)
                start = len(ids)
                ids += piece_ids
                group.append((start, len(ids)))
            ids += tokenizer.encode("\n", add_special_tokens=False)
        face_groups.append(group)
        sticker_spans.extend(group)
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
