from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class BaseConfig:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DataConfig(BaseConfig):
    train_size: int = 50000
    eval_size: int = 256
    cube_size: int = 3
    max_depth: int = 20
    move_len_range: list = field(default_factory=lambda: [1, 10])
    outer_only: bool = False


@dataclass
class MaskingConfig(BaseConfig):
    mask_text: str = "[MASK]"  # encoded with the base vocab (may split into several tokens); NOT added to the vocab
    src_cell_mask_prob: float = 0.15
    src_face_mask_prob: float = 0.05
    src_all_mask_prob: float = 0.0
    tgt_cell_mask_prob: float = 0.15
    tgt_face_mask_prob: float = 0.05
    tgt_all_mask_prob: float = 0.0
    move_mask_prob: float = 0.1
    move_all_mask_prob: float = 0.0
    move_count_dist: dict = field(default_factory=lambda: {0: 0.7, 1: 0.25, 2: 0.05})
    # optional curriculum: list of {"until_epoch": float, **masking overrides}, applied in order
    curriculum: list = field(default_factory=list)

    def phase_at(self, epoch: float) -> "MaskingConfig":
        """Return the MaskingConfig for the phase active at the given epoch."""
        phase = MaskingConfig(**{k: v for k, v in self.__dict__.items() if k != "curriculum"})
        for entry in self.curriculum:
            if epoch < entry["until_epoch"]:
                overrides = {k: v for k, v in entry.items() if k != "until_epoch"}
                phase = MaskingConfig(**{**phase.__dict__, **overrides, "curriculum": []})
                break
        return phase

    def __post_init__(self):
        probs = [
            self.src_cell_mask_prob,
            self.src_face_mask_prob,
            self.src_all_mask_prob,
            self.tgt_cell_mask_prob,
            self.tgt_face_mask_prob,
            self.tgt_all_mask_prob,
            self.move_mask_prob,
            self.move_all_mask_prob,
        ]
        if any(not 0.0 <= p <= 1.0 for p in probs):
            raise ValueError("masking probabilities must be in [0, 1]")
        if abs(sum(self.move_count_dist.values()) - 1.0) > 1e-6 or any(k < 0 for k in self.move_count_dist):
            raise ValueError("move_count_dist must be a distribution over non-negative counts")
        last = 0.0
        for entry in self.curriculum:
            if "until_epoch" not in entry or entry["until_epoch"] <= last:
                raise ValueError("curriculum entries need increasing 'until_epoch'")
            last = entry["until_epoch"]


@dataclass
class LoraConfig(BaseConfig):
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])


@dataclass
class ModelConfig(BaseConfig):
    pretrained_model_name_or_path: str = "Qwen/Qwen3.5-4B"
    dtype: str = "bfloat16"  # load dtype for non-quantized modules (lm_head, embeddings, norms)
    use_kernels: bool = False
    device_map: str = "cuda:0"
    attn_implementation: str = "sdpa"


@dataclass
class TrackingConfig(BaseConfig):
    project: str = "cube-sft-out"
    root: str = "artifacts/trackio"


@dataclass
class TrainingConfig(BaseConfig):
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    activation_checkpointing: bool = True
    optim: str = "paged_adamw_8bit"
    learning_rate: float = 1.0e-4
    lr_scheduler_type: str = "cosine"
    warmup_steps: float = 0.03
    max_length: int = 512
    packing: bool = False
    length_column_name: str = "length"
    bf16: bool = True
    use_liger_kernel: bool = False  # liger-kernel is linux-only; set true on WSL/Linux
    num_train_epochs: float = 2.0
    logging_steps: int = 20
    save_strategy: str = "epoch"
    report_to: str = "trackio"


@dataclass
class EvalConfig(BaseConfig):
    mask_text: str = "[MASK]"
    n: int = 200
    batch_size: int = 8
    eval_steps: int = 200
    eval_at_step_zero: bool = False
    max_depth: int = 20
    cell_mask_prob: float = 0.15
    seed: int = 123


@dataclass
class TrainConfig:
    out: str = "artifacts/checkpoints/cube-sft-out"
    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self):
        if self.data.outer_only and self.data.cube_size > 3:
            raise ValueError("outer_only = True is only accepted for cube_size = 3")

    def sft_kwargs(self, run_name):
        return {
            **asdict(self.training),
            "output_dir": self.out,
            "run_name": run_name,
            "seed": self.seed,
            "remove_unused_columns": False,
        }

    @classmethod
    def from_path(cls, path):
        raw = yaml.safe_load(Path(path).read_text()) or {}
        section_types = {f.name: f.type for f in fields(cls)}
        kwargs = {}
        for name, value in raw.items():
            if name in section_types and isinstance(value, dict):
                kwargs[name] = section_types[name](**value)
            else:
                kwargs[name] = value
        return cls(**kwargs)
