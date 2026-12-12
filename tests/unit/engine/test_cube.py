import pytest
import torch

from rubik.engine import Cube
from rubik.engine.action import build_moves_from_expr


class TestCube:
    """
    A testing class for the Cube class.
    """

    @pytest.mark.parametrize("cube_size, batch_size", [(3, 10), (5, 2), (10, 3), (25, 1)])
    def test__init__(self, cube_size: int, batch_size: int):
        """
        Test that the __init__ method produce expected attributes.
        """
        cube = Cube(cube_size=cube_size, batch_size=batch_size)
        state_exp = (batch_size, 6 * (cube_size**2))
        state_obs = cube.state.shape
        actions_exp = (6 * cube_size, state_exp[-1])
        actions_obs = cube.actions.shape
        history_exp = (batch_size, 0, 3)
        history_obs = cube.history.shape
        assert state_obs == state_exp, f"'state' has incorrect shape: {state_obs} != {state_exp}"
        assert actions_obs == actions_exp, f"'actions' has incorrect shape: {actions_obs} != {actions_exp}"
        assert history_obs == history_exp, f"'history' has incorrect shape: {history_obs} != {history_exp}"

    @pytest.mark.parametrize("device", ["cpu"])
    def test_to(self, device: str | torch.device):
        """
        Test that the .to method behaves as expected.
        """
        cube = Cube(3)
        cube_2 = cube.to(device)
        assert torch.equal(cube.state, cube_2.state), "cube has different state after calling 'to' method"

    @pytest.mark.parametrize("batch_size", [1, 50])
    def test_reset_history(self, batch_size: int):
        """
        Test that the ._reset_history method behaves as expected.
        """
        cube = Cube(cube_size=3, batch_size=batch_size)
        cube("X2 X1i Y1i Z1i Y0 Z0i X2 X1i Y1i Z1i Y0 Z0i")
        cube._reset_history()
        assert cube.history.shape == (batch_size, 0, 3), "method 'reset_history' does not flush history"

    @pytest.mark.parametrize("num_moves, seed", [[50, 42]])
    def test_scramble(self, num_moves: int, seed: int):
        """
        Test that the .scramble method behaves as expected.
        """
        cube = Cube(3)
        cube_state = cube.state.clone()
        cube.scramble(num_moves=num_moves, seed=seed)
        assert cube.history.shape == (1, 0, 3), "method 'scramble' does not flush history"
        assert not torch.equal(cube_state, cube.state), "method 'scramble' does not change state"

    @pytest.mark.parametrize("batch_size", [1, 50])
    @pytest.mark.parametrize(
        "expr",
        [
            "X2 X1i Y1i Z1i Y0 Z0i X2 X1i Y1i Z1i Y0 Z0i",
            "X2 X1i Y1i Z1i Y0 Z0i X2 X1i Y1i Z1i Y0 Z0i" * 2,
        ],
    )
    def test___call__(self, expr: str, batch_size: int):
        """
        Test that the .__call__ method behaves as expected.
        """
        cube = Cube(cube_size=3, batch_size=batch_size)
        cube_state = cube.state.clone()
        cube(expr)
        history_obs = cube.history.shape
        history_exp = (batch_size, len(expr.split()), 3)
        assert history_obs == history_exp, f"method '__call__' wrongly update history: {history_obs} != {history_exp}"
        assert not torch.equal(cube_state, cube.state), "method '__call__' does not change state"

    @pytest.mark.parametrize(
        "axis, slice, orient",
        [
            [0, 2, 0],
            [1, 1, 1],
            [2, 0, 0],
        ],
    )
    def test__apply_permutation(self, axis: int, slice: int, orient: int):
        """
        Test that the ._apply_permutation method behaves as expected.
        """
        cube = Cube(3)
        cube_state = cube.state.clone()

        move = torch.tensor([axis, slice, orient]).view(1, 1, -1)
        perm = cube._gather_moves_into_permutation(move)
        cube._apply_permutation(perm)
        assert not torch.equal(cube_state, cube.state), "method '_apply_permutation' does not change state"

        move = torch.tensor([axis, slice, 1 - orient]).view(1, 1, -1)
        perm = cube._gather_moves_into_permutation(move)
        cube._apply_permutation(perm)
        assert torch.equal(cube_state, cube.state), "method '_apply_permutation' does not restore init state"

    @pytest.mark.parametrize("batch_size", [1, 50])
    @pytest.mark.parametrize(
        "expr",
        [
            "X2 X1i Y1i",
            "X2 X1i Y1i Z1i Y0 Z0i X2 X1i Y1i Z1i Y0 Z0i " * 2,
        ],
    )
    def test__gather_moves_into_permutation(self, expr: str, batch_size: int):
        """
        Test that the ._gather_moves_into_permutation method behaves as expected.
        """
        cube = Cube(cube_size=3, batch_size=batch_size)

        moves = build_moves_from_expr(expr).unsqueeze(0).expand((batch_size, -1, -1))
        perm = cube._gather_moves_into_permutation(moves)
        expected = torch.gather(cube.state.clone(), -1, perm)

        cube(expr)
        observed = cube.state
        assert torch.equal(expected, observed), "method 'compute_changes' does not behave correctly: "

    def test__str__len(self):
        """
        Test that the __str__ method behaves as expected.
        """
        cube = Cube(3)
        repr = str(cube)
        assert len(repr), "__str__ method returns an empty representation"

    def test__str__solved_cube_golden(self):
        """
        Test that __str__ renders the classic unfolded net of a solved 3x3 cube.
        """
        expected = (
            "    UUU        \n"
            "    UUU        \n"
            "    UUU        \n"
            "LLL FFF RRR BBB\n"
            "LLL FFF RRR BBB\n"
            "LLL FFF RRR BBB\n"
            "    DDD        \n"
            "    DDD        \n"
            "    DDD        "
        )
        assert str(Cube(3)) == expected

    @pytest.mark.parametrize("cube_size", [3, 5, 8, 10])
    def test__str__content(self, cube_size: int):
        """
        Test that stringify behaves as expected.
        """
        cube = Cube(cube_size)
        repr = str(cube)
        lens = {len(line) for line in repr.split("\n")}
        assert len(lens) == 1, f"'stringify' lines have variable length: {lens}"

    @pytest.mark.parametrize("cube_size", [2, 3, 5])
    def test__str__matches_to_grids(self, cube_size: int):
        """
        Test that __str__ renders exactly the stickers of to_grids (as a multiset).
        """
        cube = Cube(cube_size)
        cube.scramble(num_moves=10, seed=0)
        from_str = sorted(ch for ch in str(cube) if ch in "ULFRBD")
        from_grids = sorted(ch for face in cube.to_grids()[0].values() for row in face for ch in row)
        assert from_str == from_grids


class TestToGrids:
    @pytest.mark.parametrize("cube_size", [2, 3, 4])
    def test_solved_cube_grids_are_label_keyed(self, cube_size: int):
        grids = Cube(cube_size=cube_size, batch_size=1).to_grids()[0]
        assert len(grids) == 6
        for (color, axis, v), grid in grids.items():
            assert axis in "XYZ" and v in (0, cube_size - 1)
            assert len(grid) == cube_size and all(len(row) == cube_size for row in grid)
            assert all(ch == color for row in grid for ch in row)

    @pytest.mark.parametrize("cube_size", [2, 3])
    def test_scramble_preserves_sticker_multiset(self, cube_size: int):
        cube = Cube(cube_size=cube_size, batch_size=1)
        cube.scramble(num_moves=10, seed=0)
        grid = cube.to_grids()[0]
        flat = [ch for face in grid.values() for row in face for ch in row]
        assert sorted(flat) == sorted([key[0] for key in grid for _ in range(cube_size**2)])


class TestFacetPermutation:
    @pytest.mark.parametrize("cube_size", [2, 3])
    def test_permutation_matches_to_grids(self, cube_size):
        from rubik.engine.action import sample_moves

        cube = Cube(cube_size=cube_size, batch_size=1)
        cube.scramble(num_moves=8, seed=0)
        before = [ch for grid in cube.to_grids()[0].values() for row in grid for ch in row]
        moves = sample_moves(num_moves=5, cube_size=cube_size, batch_size=1, seed=1)
        perm = cube.facet_permutation(moves)[0]
        cube.apply_moves(moves)
        after = [ch for grid in cube.to_grids()[0].values() for row in grid for ch in row]
        assert [before[p] for p in perm.tolist()] == after

    def test_inverse_move_is_identity(self):
        move = torch.tensor([[1, 2, 0]])
        inv = torch.tensor([[1, 2, 1]])
        cube = Cube(cube_size=3, batch_size=1)
        perm = cube.facet_permutation(torch.cat([move, inv], dim=0).unsqueeze(0))[0]
        assert torch.equal(perm, torch.arange(54))
