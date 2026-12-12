import pytest
import yaml
from tests.unit.helpers import build_tiny_tokenizer, example_config_dict, solved_cube


@pytest.fixture(scope="session")
def tiny_tokenizer():
    return build_tiny_tokenizer()


@pytest.fixture(scope="session")
def mask_ids(tiny_tokenizer):
    return tiny_tokenizer.encode("[MASK]", add_special_tokens=False)


@pytest.fixture(params=[2, 3, 4], ids=lambda s: f"size{s}")
def cube_size(request):
    return request.param


@pytest.fixture
def solved_cube_of(cube_size):
    return solved_cube(cube_size)


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "conf.yaml"
    path.write_text(yaml.safe_dump(example_config_dict()))
    return path
