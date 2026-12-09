import random

import torch

from rubik.train.sft.engine import scramble_batch
from rubik.engine import Cube as TensorCube
from rubik.train.sft import reference_cube as ref

SIZE = 3
N = SIZE - 1
AXIS_SLICE = {"U": (2, N), "D": (2, 0), "F": (1, N), "B": (1, 0), "R": (0, N), "L": (0, 0)}


def derive_mapping():
    mapping = {}
    for face, (axis, sl) in AXIS_SLICE.items():
        r = ref.Cube()
        r.move(face)
        ref_grids = [r.grid(f) for f in ref.FACES]
        for orient in (0, 1):
            e = TensorCube(SIZE, 1)
            e.apply_moves(torch.tensor([[[axis, sl, orient]]]))
            if e.to_grids(0) == ref_grids:
                mapping[face] = (axis, sl, orient)
                break
        else:
            raise AssertionError(f"no engine orient matches Singmaster {face}")
    return mapping


def engine_apply_moves(size, moves_triples):
    e = TensorCube(size, 1)
    if moves_triples:
        e.apply_moves(torch.tensor([moves_triples]))
    return e.to_grids(0)


def singmaster_to_triples(mapping, seq):
    triples = []
    for m in seq:
        face, suffix = m[0], m[1:]
        axis, sl, orient = mapping[face]
        if suffix == "'":
            triples.append((axis, sl, 1 - orient))
        elif suffix == "2":
            triples.append((axis, sl, orient))
            triples.append((axis, sl, orient))
        else:
            triples.append((axis, sl, orient))
    return triples


def main():
    mapping = derive_mapping()
    print("derived Singmaster->engine mapping:", mapping)

    rng = random.Random(2024)
    for trial in range(50):
        depth = rng.randint(1, 30)
        r = ref.Cube()
        seq = r.scramble(depth, rng)
        ref_grids = [r.grid(f) for f in ref.FACES]
        eng_grids = engine_apply_moves(SIZE, singmaster_to_triples(mapping, seq))
        assert eng_grids == ref_grids, f"state mismatch at trial {trial} depth {depth}"

    cube = scramble_batch(SIZE, 8, 12, seed=7)
    grids = [cube.to_grids(i) for i in range(8)]
    uniq = {tuple(tuple(tuple(c for c in row) for row in face) for face in g) for g in grids}
    assert len(uniq) == 8
    print("EQUIVALENCE OK: 50 random scrambles (depth 1-30) match between reference and engine")


if __name__ == "__main__":
    main()
