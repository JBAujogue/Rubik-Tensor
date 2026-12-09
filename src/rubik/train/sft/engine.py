import numpy as np
import torch
from rubik.engine import Cube as TensorCube

FACE_LABELS = ["U", "R", "F", "D", "L", "B"]


def sample_moves(num_moves, cube_size, batch_size=1, seed=0, outer_only=True):
    rng = np.random.default_rng(seed)
    axes = rng.integers(0, 3, size=(batch_size, num_moves))
    if outer_only:
        slices = rng.choice([0, cube_size - 1], size=(batch_size, num_moves))
    else:
        slices = rng.integers(0, cube_size, size=(batch_size, num_moves))
    orients = rng.integers(0, 2, size=(batch_size, num_moves))
    return torch.tensor(np.stack([axes, slices, orients]), dtype=torch.int64).moveaxis(0, -1)


def scramble_batch(cube_size, batch_size, depth, seed=0, outer_only=True):
    cube = TensorCube(cube_size, batch_size)
    moves = sample_moves(depth, cube_size, batch_size, seed, outer_only)
    cube.apply_moves(moves)
    return cube


def apply_expr(cube, expr):
    cube(expr)
    return cube
