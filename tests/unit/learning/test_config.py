import pytest
from tests.unit.helpers import example_config_dict, write_config

from rubik.learning.sft.config import DataConfig, TrainConfig


def test_from_path_loads_sections(config_file):
    cfg = TrainConfig.from_path(config_file)
    assert cfg.data.train_size == 8
    assert cfg.model.pretrained_model_name_or_path == "Qwen/Qwen3.5-4B"
    assert cfg.eval.eval_at_step_zero is True
    assert cfg.tracking.root == "artifacts/trackio"


def test_defaults():
    cfg = TrainConfig()
    assert cfg.data.cube_size == 3
    assert cfg.model.device_map == "cuda:0"
    assert cfg.training.use_liger_kernel is False


def test_sft_kwargs_forces_remove_unused_columns():
    cfg = TrainConfig()
    kw = cfg.sft_kwargs("run-x")
    assert kw["remove_unused_columns"] is False
    assert kw["output_dir"] == cfg.out
    assert kw["run_name"] == "run-x"
    assert kw["seed"] == cfg.seed
    assert "per_device_train_batch_size" in kw


def test_outer_only_rejected_for_big_cubes():
    with pytest.raises(ValueError, match="outer_only"):
        TrainConfig(data=DataConfig(cube_size=4, outer_only=True))


@pytest.mark.parametrize("cube_size", [2, 3, 4])
def test_outer_only_allowed_when_false(cube_size):
    cfg = TrainConfig(data=DataConfig(cube_size=cube_size, outer_only=False))
    assert cfg.data.cube_size == cube_size


def test_unknown_top_level_key_rejected(tmp_path):
    bad = example_config_dict()
    bad["bogus"] = 1
    with pytest.raises(TypeError):
        TrainConfig.from_path(write_config(tmp_path, bad))


def test_repo_conf_loads():
    """The shipped conf/sft.yaml must always parse into TrainConfig."""
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    cfg = TrainConfig.from_path(repo_root / "conf" / "sft.yaml")
    assert cfg.data.cube_size == 3
    assert cfg.masking.move_count_dist
    assert cfg.model.dtype == "bfloat16"
