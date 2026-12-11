from typing import Literal, Self

import torch

from rubik.engine.action import (
    build_move_indices_from_coordinates,
    build_moves_from_expr,
    build_permutation_table,
    sample_moves,
)
from rubik.engine.state import build_cube_tensor


class Cube:
    """
    A sparse 5D tensor filled with colors. Dimensions have the following interpretation:
        - Index of a cube in the batch
        - Face (from 0 to 5, with 0 = "Up", 1 = "Left", 2 = "Front", 3 = "Right", 4 = "Back", 5 = "Down").
        - X coordinate (from 0 to self.size - 1, from Left to Right).
        - Y coordinate (from 0 to self.size - 1, from Back to Front).
        - Z coordinate (from 0 to self.size - 1, from Down to Up).

    Colors filling each tensor cell are from 0 to 6, 0 being the "dark" color,
    the rest is given in "colors" attribute.
    """

    # Notations:
    # B = batch_size
    # N = number of moves
    # F = 6*(cube_size**2) = total number of facets
    # C = 6*cube_size = total number of elementary moves (3 dims * cube_size slices * 2 orientation)

    def __init__(self, cube_size: int, batch_size: int = 1):
        """
        Create Cube of a given size.
        """
        if cube_size < 2:
            raise ValueError(f"Cube size must be >= 2, got {cube_size}")
        if batch_size < 1:
            raise ValueError(f"Batch size must be >= 1, got {batch_size}")

        dense_cubes = build_cube_tensor(cube_size=cube_size, batch_size=batch_size)
        sparse_cubes = [cube.to_sparse() for cube in dense_cubes]

        # static
        self.cube_size = cube_size
        self.batch_size = batch_size
        self.colors = list("ULFRBD")

        # dynamic
        self.coord = torch.stack([c.indices() for c in sparse_cubes])  # (B, 4, F)
        self.state = torch.stack([c.values() for c in sparse_cubes])  # (B, F)
        self.history = torch.empty((batch_size, 0, 3), dtype=torch.int64)  # (B, N, 3)
        self.actions = build_permutation_table(cube_size)  # (C, F)

    def _reset_history(self) -> None:
        """
        Reset internal history of moves.
        """
        size = (self.batch_size, 0, 3)
        self.history = torch.empty(size=size, device=self.history.device, dtype=self.history.dtype)
        return

    def _update_history(self, moves: torch.Tensor) -> None:
        """
        Append moves with size (B, N, 3) to history along dim 1.
        """
        self.history = torch.cat((self.history, moves), dim=1)
        return

    def _gather_moves_into_permutation(self, moves: torch.Tensor) -> torch.Tensor:
        """
        combine a batch of move indices with size (B, N), N the sequence length,
        filled with move indices ready to be read by the lookup table self.actions,
        into a batch of composed moves with size (B, F), F the num of facets.
        """
        moves = moves.to(device=self.actions.device, dtype=torch.int64)
        inds = build_move_indices_from_coordinates(moves, cube_size=self.cube_size)
        perm = gather(tensor=self.actions[inds], dim=1)
        return perm

    def _apply_permutation(self, perm: torch.Tensor) -> None:
        """
        Apply a batch of permutations with size (B, F).
        """
        self.state = torch.gather(self.state, -1, perm)
        return

    # TODO: use to_grids() here
    def _stringify(self, index: int = 0) -> str:
        """
        Compute a string representation of the facelets of a cube.
        """
        size = (6, self.cube_size, self.cube_size, self.cube_size)
        batch = torch.sparse_coo_tensor(indices=self.coord[index], values=self.state[index], size=size)
        batch = batch.to(device="cpu", dtype=torch.int64, copy=True).to_dense()

        n = self.cube_size - 1
        face_indices = [
            batch[0, :, :, n].transpose(0, 1),  # up
            batch[1, 0, :, :].flip(1).transpose(0, 1),  # left
            batch[2, :, n, :].flip(1).transpose(0, 1),  # front
            batch[3, n, :, :].flip(0).flip(1).transpose(0, 1),  # right
            batch[4, :, 0, :].flip(0).flip(1).transpose(0, 1),  # back
            batch[5, :, :, 0].flip(1).transpose(0, 1),  # down
        ]
        face_colors = [[[self.colors[i - 1] for i in row] for row in face.tolist()] for face in face_indices]

        space = " " * self.cube_size
        l1 = "\n".join(" ".join([space, "".join(row), space, space]) for row in face_colors[0])
        l2 = "\n".join(" ".join("".join(face[i]) for face in face_colors[1:5]) for i in range(self.cube_size))
        l3 = "\n".join(" ".join((space, "".join(row), space, space)) for row in face_colors[-1])
        return "\n".join([l1, l2, l3])

    def to_grids(self, index: int = 0) -> dict[tuple[str, str, int], list[list[str]]]:
        """
        Return the six faces of a cube in the batch as grids of color letters,
        each a 2D grid defined by a slice 'axis=v', axis=X, Y or Z and v=0 or cube_size.
        Each grid carries the triple (color, axis, v) as key of the returned dict.
        """
        size = (6, self.cube_size, self.cube_size, self.cube_size)
        batch = torch.sparse_coo_tensor(indices=self.coord[index], values=self.state[index], size=size)
        batch = batch.to(device="cpu", dtype=torch.int64, copy=True).to_dense()

        n = self.cube_size - 1
        faces = [
            batch[0, :, :, n],  # up
            batch[1, 0, :, :],  # left
            batch[2, :, n, :],  # front
            batch[3, n, :, :],  # right
            batch[4, :, 0, :],  # back
            batch[5, :, :, 0],  # down
        ]
        colors = self.colors
        coords = [
            (colors[0], "Z", n),
            (colors[1], "X", 0),
            (colors[2], "Y", n),
            (colors[3], "X", n),
            (colors[4], "Y", 0),
            (colors[5], "Z", 0),
        ]
        palette = dict(enumerate(self.colors))
        return {c: [[palette[j - 1] for j in row] for row in faces[i].tolist()] for i, c in enumerate(coords)}

    def to(self, device: str | torch.device) -> Self:
        """
        Move data to the supplied device.
        """
        self.coord = self.coord.to(device=device)
        self.state = self.state.to(device=device)
        self.actions = self.actions.to(device=device)
        self.history = self.history.to(device=device)
        return self

    def apply_moves(self, moves: torch.Tensor, history: Literal["reset", "update"] | None = None) -> None:
        """
        Randomly shuffle each cube of the batch by the supplied number of steps, and reset history of moves.
        """
        perm = self._gather_moves_into_permutation(moves)
        self._apply_permutation(perm)
        if history == "reset":
            self._reset_history()
        elif history == "update":
            self._update_history(moves)
        return

    def scramble(self, num_moves: int, seed: int = 0, outer_only: bool = False) -> None:
        """
        Randomly shuffle each cube of the batch by the supplied number of steps, and reset history of moves.
        """
        moves = sample_moves(
            num_moves=num_moves,
            cube_size=self.cube_size,
            batch_size=self.batch_size,
            seed=seed,
            outer_only=outer_only,
        )
        self.apply_moves(moves=moves, history="reset")
        return

    def __call__(self, expr: str) -> None:
        """
        Apply moves described in the supplied expression to all cubes of the batch.
        """
        moves = build_moves_from_expr(expr).unsqueeze(0).expand((self.batch_size, -1, -1))
        self.apply_moves(moves=moves, history="update")
        return

    def __str__(self) -> str:
        """
        Compute a string representation of a batch of cubes.
        """
        return "\n\n".join(self._stringify(index) for index in range(self.batch_size))


def gather(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """
    Sequential gathering of a tensor along dim, squeezing the dim.
    """
    tensor = tensor.moveaxis(dim, 0)
    result = tensor[0]
    for i in range(1, tensor.shape[0]):
        result = torch.gather(result, dim=-1, index=tensor[i])
    return result
