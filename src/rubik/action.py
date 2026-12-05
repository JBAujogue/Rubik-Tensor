import re

import numpy as np
import torch
import torch.nn.functional as F

from rubik.state import build_permutation_matrix, build_cube_tensor


POS_ROTATIONS = torch.stack(
    [
        # rot about X: Z -> Y
        torch.tensor(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
                [0, 0, -1, 0],
            ],
            dtype=torch.int64,
        ),
        # rot about Y: X -> Z
        torch.tensor(
            [
                [1, 0, 0, 0],
                [0, 0, 0, -1],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
            ],
            dtype=torch.int64,
        ),
        # rot about Z: Y -> X
        torch.tensor(
            [
                [1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, -1, 0, 0],
                [0, 0, 0, 1],
            ],
            dtype=torch.int64,
        ),
    ]
)

POS_SHIFTS = torch.tensor(
    [
        [0, 0, 0, 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
    ],
    dtype=torch.int64,
)


# rotation about X axis: 0 (Up)   -> 2 (Front) -> 5 (Down)  -> 4 (Back)  -> 0 (Up)
# rotation about Y axis: 0 (Up)   -> 1 (Left)  -> 5 (Down)  -> 3 (Right) -> 0 (Up)
# rotation about Z axis: 1 (Left) -> 2 (Front) -> 3 (Right) -> 4 (Back)  -> 1 (Left)
FACE_ROTATIONS = torch.stack(
    [
        build_permutation_matrix(cube_size=6, perm="0254"),
        build_permutation_matrix(cube_size=6, perm="0153"),
        build_permutation_matrix(cube_size=6, perm="1234"),
    ]
)


def build_permutation_table(cube_size: int) -> torch.Tensor:
    """
    Built the 2D tensor with size (6*size, 6*(size**2)) carrying the stack of
    all elementary permutations of facets of a cube.
    """
    return torch.tensor(
        [
            build_permutation_from_coordinate(cube_size=cube_size, axis=axis, slice=slice, orient=orient)
            for axis in range(3)
            for slice in range(cube_size)
            for orient in range(2)
        ],
        dtype=torch.int64,
    )


def build_permutation_from_coordinate(cube_size: int, axis: int, slice: int, orient: int) -> list[int]:
    """
    Compute the permutation whose effect on a position-frozen color vector is the rotation
    along the specified axis, within the specified slice and the specified orientation.
    """
    tensor = build_cube_tensor(cube_size)[0].to_sparse().to(dtype=torch.int64)
    length = 6 * (cube_size**2)

    # extract faces impacted by the move
    indices = tensor.indices().to(dtype=torch.int64)  # size = (4, length)
    changes = (indices[axis + 1] == slice).nonzero().reshape(-1)  # size = (n,), n < length
    extract = indices[:, changes]  # size = (4, n)

    # apply coordinate rotation
    rotated = POS_ROTATIONS[axis] @ extract  # size = (4, n)
    offsets = (POS_SHIFTS[axis] * (cube_size - 1)).repeat(extract.shape[-1], 1).transpose(0, 1)  # size = (4, n)
    rotated = rotated + offsets  # size = (4, n)

    # apply face rotation
    rotated[0] = (F.one_hot(rotated[0].long(), num_classes=6).to(torch.int64) @ FACE_ROTATIONS[axis]).argmax(dim=-1)

    # from this point on, convert rotation into a position-based permutation of colors
    (inputs, outputs) = (rotated, extract) if bool(orient) else (extract, rotated)
    inputs = inputs.transpose(0, 1).tolist()  # size = (n, 4)
    outputs = outputs.transpose(0, 1).tolist()  # size = (n, 4)

    # compute position-based permutation of colors equivalent to rotation converting inputs into outputs
    local_perm = {i: outputs.index(inputs[i]) for i in range(len(inputs))}
    local_to_total = dict(enumerate(changes.tolist()))
    total_to_local = {ind: i for i, ind in local_to_total.items()}

    # return permutation on total list of facelet positions
    return [(i if i not in total_to_local else local_to_total[local_perm[total_to_local[i]]]) for i in range(length)]


# TODO: vector creation on cuda yields significant overhead
def build_move_indices_from_coordinates(tensor: torch.Tensor, cube_size: int) -> torch.Tensor:
    """
    Convert a tensor with size (B, N, 3) into a tensor with size (B, N), by doing the mapping
        (axis, slice, orient) -> axis * size * 2 + slice * 2 + orient
    Because this does a matmul, tensors are moved to float32 when not operating on cpu.
    The returned tensor has always dtype int64.
    """
    dtype = torch.int64 if tensor.device == torch.device("cpu") else torch.float32
    vector = torch.tensor([cube_size * 2, 2, 1], dtype=dtype, device=tensor.device)
    return (tensor.to(dtype=dtype) @ vector).to(dtype=torch.int64)


def build_move_from_expr(expr: str) -> torch.Tensor:
    """
    Convert the name of an action into a triple (axis, slice, inverse) as tensor with size (3,).
    Examples:
        'X1'  -> (0, 1, 0)
        'X2i' -> (0, 2, 1)
    """
    axis = "XYZ".index(expr[0])
    slice = int(re.findall(r"^\d+", expr[1:])[0])
    inverse = int(len(expr) > (1 + len(str(slice))))
    return torch.tensor([axis, slice, inverse], dtype=torch.int64)


def build_moves_from_expr(expr: str) -> torch.Tensor:
    """
    Convert a sequence of N actions in a string into triples (axis, slice, inverse) as tensor with size (N, 3).
    Examples:
        'X1 X2i'  -> [[0, 1, 0], [0, 2, 1]]
    """
    return torch.stack([build_move_from_expr(chunk) for chunk in expr.strip().split()])


def sample_moves(num_moves: int, cube_size: int, batch_size: int = 1, seed: int = 0) -> torch.Tensor:
    """
    Generate batch_size (B) * num_moves (N) moves, outputing a tensor with size (B, N, 3).
    """
    rng = np.random.default_rng(seed=seed)
    tensor = torch.tensor(
        np.array(
            [
                rng.integers(low=0, high=3, size=(batch_size, num_moves)),
                rng.integers(low=0, high=cube_size, size=(batch_size, num_moves)),
                rng.integers(low=0, high=2, size=(batch_size, num_moves)),
            ]
        ),
        dtype=torch.int64,
    )
    return tensor.moveaxis(0, -1)
