from typing import Literal, Self

import torch

from rubik.engine.action import (
    build_move_indices_from_coordinates,
    build_moves_from_expr,
    build_permutation_table,
    gather,
    sample_moves,
)
from rubik.engine.state import (
    build_cube_tensor,
    dense_to_sparse_cube,
    get_cube_boundary,
    sparse_to_dense_cube,
)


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
    # S = cube_size
    # F = 6*(S**2) = total number of facets
    # C = 6*S = total number of elementary moves (3 dims * S slices * 2 orientation)

    def __init__(self, cube_size: int, batch_size: int = 1):
        """
        Create Cube of a given size.
        """
        if cube_size < 2:
            raise ValueError(f"Cube size must be >= 2, got {cube_size}")
        if batch_size < 1:
            raise ValueError(f"Batch size must be >= 1, got {batch_size}")

        cube = build_cube_tensor(cube_size=cube_size, batch_size=batch_size)

        # static
        self.cube_size = cube_size
        self.batch_size = batch_size
        self.colors = list("ULFRBD")

        # dynamic
        self.coord, self.state = dense_to_sparse_cube(cube)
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

    # display orientation of each face w.r.t. its raw boundary grid from to_grids():
    # (letter, flip rows, flip cols) before transposing
    _NET_LAYOUT = [
        ("U", False, False),
        ("L", False, True),
        ("F", False, True),
        ("R", True, True),
        ("B", True, True),
        ("D", False, True),
    ]

    def _net_str(self, grids: dict[tuple[str, str, int], list[list[str]]]) -> str:
        """
        Render one cube from its to_grids() output as an unfolded net of the six faces.
        """
        size = self.cube_size
        space = " " * size
        by_letter = {letter: grid for (letter, _, _), grid in grids.items()}

        def oriented(letter: str, flip_rows: bool, flip_cols: bool) -> list[list[str]]:
            rows = by_letter[letter][::-1] if flip_rows else by_letter[letter]
            rows = [row[::-1] if flip_cols else row for row in rows]
            return [list(col) for col in zip(*rows, strict=True)]

        up, left, front, right, back, down = (oriented(*face) for face in self._NET_LAYOUT)
        l1 = "\n".join(" ".join([space, "".join(row), space, space]) for row in up)
        l2 = "\n".join(" ".join("".join(face[i]) for face in (left, front, right, back)) for i in range(size))
        l3 = "\n".join(" ".join((space, "".join(row), space, space)) for row in down)
        return "\n".join([l1, l2, l3])

    def to_grids(self) -> list[dict[tuple[str, str, int], list[list[str]]]]:
        """
        Return the six faces of a cube in the batch as grids of color letters,
        each a 2D grid defined by a slice 'axis=v', axis=X, Y or Z and v=0 or cube_size.
        Each grid carries the triple (color, axis, v) as key of the returned dict.
        """
        cubes = sparse_to_dense_cube(indices=self.coord, values=self.state, cube_size=self.cube_size)
        boundaries = get_cube_boundary(cubes).to(device="cpu")  # (B, 6, S, S)

        n = self.cube_size - 1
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
        return [
            {c: [[palette[j - 1] for j in row] for row in boundary[i].tolist()] for i, c in enumerate(coords)}
            for boundary in boundaries
        ]

    def to(self, device: str | torch.device) -> Self:
        """
        Move data to the supplied device.
        """
        self.coord = self.coord.to(device=device)
        self.state = self.state.to(device=device)
        self.actions = self.actions.to(device=device)
        self.history = self.history.to(device=device)
        return self

    def facet_permutation(self, moves: torch.Tensor) -> torch.Tensor:
        """
        Return the facet permutation induced by moves, with size (B, F): perm[b, j] is the
        0-based index of the source facet that ends up at target facet j in batch b.
        """
        n_facets = 6 * self.cube_size**2
        tracker = Cube(cube_size=self.cube_size, batch_size=self.batch_size)
        tracker.state = (
            torch.arange(1, n_facets + 1, dtype=torch.int64).unsqueeze(0).expand(self.batch_size, -1).clone()
        )
        tracker.apply_moves(moves, history=None)
        return tracker.state - 1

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
        return "\n\n".join(self._net_str(grids) for grids in self.to_grids())
