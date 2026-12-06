import torch


def build_cube_tensor(cube_size: int, batch_size: int = 1) -> torch.Tensor:
    """
    Convert a size into a dense 5D tensor representing a batch of cubes.
    """
    n = cube_size - 1
    tensor = torch.zeros([6, cube_size, cube_size, cube_size], dtype=torch.int64)
    tensor[0, :, :, n] = 1  # up
    tensor[1, 0, :, :] = 2  # left
    tensor[2, :, n, :] = 3  # front
    tensor[3, n, :, :] = 4  # right
    tensor[4, :, 0, :] = 5  # back
    tensor[5, :, :, 0] = 6  # down
    return tensor.repeat([batch_size] + [1] * tensor.dim())


def build_permutation_matrix(cube_size: int, perm: str) -> torch.Tensor:
    """
    Convert a permutation sting into a sparse 2D matrix.
    """
    perm_list = [int(p) for p in (perm + perm[0])]
    perm_dict = {perm_list[i]: perm_list[i + 1] for i in range(len(perm))}
    indices = torch.tensor(
        [list(range(cube_size)), [(perm_dict.get(i, i)) for i in range(cube_size)]],
        dtype=torch.int64,
    )
    values = torch.tensor([1] * cube_size, dtype=torch.int64)
    return torch.sparse_coo_tensor(
        indices=indices,
        values=values,
        size=(cube_size, cube_size),
        dtype=torch.int64,
    ).coalesce()
