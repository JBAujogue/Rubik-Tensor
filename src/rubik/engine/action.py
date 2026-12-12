import re

import numpy as np
import torch
import torch.nn.functional as F

from rubik.engine.state import build_cube_tensor, build_permutation_matrix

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


def build_move_indices_from_coordinates(tensor: torch.Tensor, cube_size: int) -> torch.Tensor:
    """
    Convert a tensor with size (B, N, 3) into a tensor with size (B, N),
    by doing the mapping along dim -1
        (axis, slice, orient) -> axis * size * 2 + slice * 2 + orient
    """
    return tensor[:, :, 0] * cube_size * 2 + tensor[:, :, 1] * 2 + tensor[:, :, 2]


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


def sample_moves(num_moves: int, cube_size: int, batch_size: int = 1, seed: int = 0, outer_only: bool = False):
    """
    Generate batch_size (B) * num_moves (N) moves, outputing a tensor with size (B, N, 3).
    """
    rng = np.random.default_rng(seed)
    size = (batch_size, num_moves)
    axes = rng.integers(0, 3, size=size)
    slices = rng.choice([0, cube_size - 1], size=size) if outer_only else rng.integers(0, cube_size, size=size)
    orients = rng.integers(0, 2, size=size)
    return torch.tensor(np.stack([axes, slices, orients]), dtype=torch.int64).moveaxis(0, -1)


def gather(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """
    Sequential gathering of a tensor along dim, squeezing the dim.
    """
    tensor = tensor.moveaxis(dim, 0)
    result = tensor[0]
    for i in range(1, tensor.shape[0]):
        result = torch.gather(result, dim=-1, index=tensor[i])
    return result


# canonical (orient=0) rotation direction per axis, as ordered pair source->target
# (see POS_ROTATIONS comments: about X: Z->Y, about Y: X->Z, about Z: Y->X)
BASE_ORIENTATION = {"X": "ZY", "Y": "XZ", "Z": "YX"}


def move_to_text(move: torch.Tensor) -> str:
    """
    Convert a move triple (axis, slice, inverse) into its textual form, e.g.
    'axis=X, slice=2, orientation=ZY' (inverse rotation swaps the orientation: 'YZ').
    The slice is 1-based in the text (0-based in the engine triple).
    """
    axis, slice_, inverse = (int(v) for v in move.tolist())
    axis_letter = "XYZ"[axis]
    orientation = BASE_ORIENTATION[axis_letter]
    if inverse:
        orientation = orientation[::-1]
    return f"axis={axis_letter}, slice={slice_ + 1}, orientation={orientation}"


def moves_to_text(moves: torch.Tensor) -> str:
    """Convert a (N, 3) tensor of move triples into one text line per move."""
    return "\n".join(move_to_text(m) for m in moves)


def text_to_move(line: str) -> torch.Tensor:
    """Inverse of move_to_text: parse one 'axis=X, slice=i, orientation=ZY' line into a (3,) triple."""
    import re

    axis_m = re.search(r"axis=([XYZ])", line)
    slice_m = re.search(r"slice=(\d+)", line)
    orient_m = re.search(r"orientation=([XYZ]{2})", line)
    if not (axis_m and slice_m and orient_m):
        raise ValueError(f"invalid move line: {line!r}")
    axis_letter = axis_m.group(1)
    slice_ = int(slice_m.group(1)) - 1
    orientation = orient_m.group(1)
    expected = BASE_ORIENTATION[axis_letter]
    inverse = int(orientation != expected)
    return torch.tensor(["XYZ".index(axis_letter), slice_, inverse], dtype=torch.int64)


def text_to_moves(text: str) -> torch.Tensor:
    """Inverse of moves_to_text: parse one move per line into a (N, 3) tensor."""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return torch.stack([text_to_move(ln) for ln in lines])
