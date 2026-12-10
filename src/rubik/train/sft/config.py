from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    examples: int = 50000
    eval_examples: int = 256
    cube_size: int = 3
    max_depth: int = 20
    all_slices: bool = True


@dataclass
class MaskingConfig:
    mlm_prob: float = 0.25
    face_mask_prob: float = 0.05


@dataclass
class LoraConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])


@dataclass
class TrainingConfig:
    epochs: float = 2.0
    batch_size: int = 8
    grad_accum: int = 4
    learning_rate: float = 1.0e-4
    lr_scheduler: str = "cosine"
    warmup_steps: float = 0.03  # transformers v5: float in [0,1) is interpreted as a ratio
    max_length: int = 512
    packing: bool = False
    length_column_name: str = "length"
    logging_steps: int = 20
    bf16: bool = True
    use_kernels: bool = False


@dataclass
class TrackingConfig:
    project: str = "rubik-sft"
    root: str = "./trackio"


@dataclass
class EvalConfig:
    n: int = 200
    max_depth: int = 20
    mlm_prob: float = 0.25
    seed: int = 123


@dataclass
class TrainConfig:
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    out: str = "./cube-sft-out"
    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self):
        if not self.data.all_slices and self.data.cube_size > 3:
            raise ValueError(
                f"all_slices=false with cube_size={self.data.cube_size} leaves inner facets unmoved; "
                "set data.all_slices=true for cube_size > 3"
            )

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
