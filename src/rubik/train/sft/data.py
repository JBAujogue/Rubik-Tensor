import random

from rubik.train.sft.engine import FACE_LABELS, scramble_batch

TASK_PREFIX = "Task: recover the masked stickers of the cube state.\n"


def make_example(tokenizer, grids):
    ids = tokenizer.encode(TASK_PREFIX, add_special_tokens=False)
    sticker_spans = []
    face_groups = []
    for face, grid in zip(FACE_LABELS, grids):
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


def generate_dataset(tokenizer, n_examples, cube_size=3, max_depth=20, seed=0, chunk=256, outer_only=True):
    rng = random.Random(seed)
    examples = []
    done = 0
    while done < n_examples:
        b = min(chunk, n_examples - done)
        depth = rng.randint(1, max_depth)
        cube = scramble_batch(cube_size, b, depth, seed=seed + done, outer_only=outer_only)
        for i in range(b):
            examples.append(make_example(tokenizer, cube.to_grids(i)))
        done += b
    return examples
