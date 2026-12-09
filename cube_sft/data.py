from cube import Cube, FACES

TASK_PREFIX = "<task:mask-state>\n"


def make_example(tokenizer, cube):
    ids = tokenizer.encode(TASK_PREFIX, add_special_tokens=False)
    sticker_spans = []
    face_groups = []
    for face in FACES:
        ids += tokenizer.encode(face + ":\n", add_special_tokens=False)
        group = []
        for row in cube.grid(face):
            for ch in row:
                piece_ids = tokenizer.encode(" " + ch, add_special_tokens=False)
                start = len(ids)
                ids += piece_ids
                group.append((start, len(ids)))
            ids += tokenizer.encode("\n", add_special_tokens=False)
        face_groups.append(group)
        sticker_spans.extend(group)
    eos = tokenizer.eos_token_id
    if eos is not None:
        ids.append(eos)
    return {
        "input_ids": ids,
        "sticker_spans": sticker_spans,
        "face_groups": face_groups,
    }


def generate_dataset(tokenizer, n_examples, max_depth=20, seed=0):
    import random

    rng = random.Random(seed)
    examples = []
    for _ in range(n_examples):
        cube = Cube()
        depth = rng.randint(1, max_depth)
        cube.scramble(depth, rng)
        examples.append(make_example(tokenizer, cube))
    return examples
