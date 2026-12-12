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


def dense_to_sparse_cube(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert a dense 5D tensor with size (B, 6, S, S, S) into a tensor of indices
    with size (B, 4, F) and of values with size (B, F).
    """
    sparse = [slice.to_sparse() for slice in tensor]
    indices = torch.stack([c.indices() for c in sparse])  # (B, 4, F)
    values = torch.stack([c.values() for c in sparse])  # (B, F)
    return indices, values


def sparse_to_dense_cube(indices: torch.Tensor, values: torch.Tensor, cube_size: int) -> torch.Tensor:
    """
    Convert a tensor of indices with size (B, 4, F) and of values with size (B, F)
    to a dense 5D tensor with size (B, 6, S, S, S).
    """
    size = (6, cube_size, cube_size, cube_size)
    return torch.stack(
        [
            torch.sparse_coo_tensor(
                indices=indices[i],
                values=values[i],
                dtype=torch.int64,
                size=size,
            ).to_dense()
            for i in range(indices.shape[0])
        ]
    )


def get_cube_boundary(tensor: torch.Tensor) -> torch.Tensor:
    """
    Convert a dense 5D tensor with size (B, 6, S, S, S) into a 4D boundary tensor
    with size (B, 6, S, S).
    """
    n = tensor.shape[-1] - 1
    return torch.stack(
        tensors=[
            tensor[:, 0, :, :, n],  # up
            tensor[:, 1, 0, :, :],  # left
            tensor[:, 2, :, n, :],  # front
            tensor[:, 3, n, :, :],  # right
            tensor[:, 4, :, 0, :],  # back
            tensor[:, 5, :, :, 0],  # down
        ],
        dim=1,
    )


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
