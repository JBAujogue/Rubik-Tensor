from dataclasses import asdict, dataclass, field, fields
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
class ModelConfig:
    name: str = "Qwen/Qwen3.5-4B"
    use_kernels: bool = False
    device_map: str = "cuda:0"  # pin to the discrete GPU; 'auto' can spread layers onto the iGPU

    def load_kwargs(self):
        return {k: v for k, v in asdict(self).items() if k != "name"}


@dataclass
class TrackingConfig:
    project: str = "rubik-sft"
    root: str = "./trackio"


@dataclass
class TrainingConfig:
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
class EvalConfig:
    n: int = 200
    eval_steps: int = 200
    eval_at_step_zero: bool = False
    max_depth: int = 20
    mlm_prob: float = 0.25
    seed: int = 123


@dataclass
class TrainConfig:
    out: str = "./cube-sft-out"
    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self):
        if not self.data.all_slices and self.data.cube_size > 3:
            raise ValueError(
                f"all_slices=false with cube_size={self.data.cube_size} leaves inner facets unmoved; "
                "set data.all_slices=true for cube_size > 3"
            )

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
