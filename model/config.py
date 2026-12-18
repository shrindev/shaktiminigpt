from dataclasses import dataclass, asdict
from typing import Dict


@dataclass
class ShaktiConfig:
    """Configuration for Shakti Mini GPT (from-scratch GPT-style Transformer)."""
    name: str = "mini"
    vocab_size: int = 2048
    max_seq_len: int = 256
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 688
    dropout: float = 0.05
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ShaktiConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


PRESETS: Dict[str, ShaktiConfig] = {
    # ~3.69M parameters: fast CPU end-to-end verification
    "mini": ShaktiConfig(
        name="mini",
        vocab_size=2048,
        max_seq_len=256,
        d_model=256,
        n_layers=4,
        n_heads=8,
        d_ff=688,
        dropout=0.05,
    ),
    # ~28.32M parameters: target v1 model for free Google Colab T4 GPU (~56 MB fp16 / ~113 MB fp32)
    "v1_25m": ShaktiConfig(
        name="v1_25m",
        vocab_size=8192,
        max_seq_len=512,
        d_model=512,
        n_layers=8,
        n_heads=8,
        d_ff=1280,
        dropout=0.05,
    ),
}


def get_config(name: str, **overrides) -> ShaktiConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown config preset '{name}'. Available: {list(PRESETS.keys())}")
    data = PRESETS[name].to_dict()
    data.update(overrides)
    return ShaktiConfig.from_dict(data)
