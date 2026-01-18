"""
Configuration for MiniGPT

This module contains all hyperparameters and settings for the model,
training, and generation. Adjust these based on your hardware and dataset size.
"""

from dataclasses import dataclass
from typing import Optional
import torch


@dataclass
class ModelConfig:
    """
    GPT Model Configuration
    
    Based on the GPT architecture from "Language Models are Few-Shot Learners"
    Scaled down for educational purposes and smaller datasets.
    
    NOTE: Default values optimized for 8GB RAM systems (M1 Air)
    """
    # Vocabulary and sequence settings
    vocab_size: int = 5000           # Size of the tokenizer vocabulary (reduced for memory)
    max_seq_len: int = 256           # Maximum sequence length (reduced for memory)
    
    # Model architecture (smaller defaults for 8GB RAM)
    n_layers: int = 4                # Number of transformer decoder layers
    n_heads: int = 4                 # Number of attention heads
    n_embd: int = 256                # Embedding dimension (must be divisible by n_heads)
    
    # Regularization
    dropout: float = 0.1             # Dropout probability
    
    # Optimization
    bias: bool = False               # Use bias in Linear layers (GPT-2 style: False)
    
    def __post_init__(self):
        """Validate configuration"""
        assert self.n_embd % self.n_heads == 0, \
            f"Embedding dim ({self.n_embd}) must be divisible by n_heads ({self.n_heads})"


@dataclass
class TrainingConfig:
    """
    Training Configuration
    
    Settings for the training loop, optimizer, and learning rate schedule.
    
    NOTE: Default values optimized for 8GB RAM systems (M1 Air)
    """
    # Data
    data_dir: str = "data/"
    
    # Training (reduced for 8GB RAM)
    batch_size: int = 8              # Batch size (small for memory)
    grad_accum_steps: int = 8        # Gradient accumulation (effective batch = 64)
    max_epochs: int = 5              # Maximum training epochs
    max_steps: Optional[int] = None  # Max steps (overrides epochs if set)
    
    # Optimizer (AdamW, as used in GPT-3)
    learning_rate: float = 3e-4      # Peak learning rate
    weight_decay: float = 0.1        # Weight decay for regularization
    beta1: float = 0.9               # Adam beta1
    beta2: float = 0.95              # Adam beta2 (GPT-3 uses 0.95)
    eps: float = 1e-8                # Adam epsilon
    grad_clip: float = 1.0           # Gradient clipping norm
    
    # Learning rate schedule (cosine with warmup)
    warmup_steps: int = 100          # Linear warmup steps
    min_lr: float = 1e-5             # Minimum learning rate (at end of decay)
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints/"
    save_every: int = 1000           # Save checkpoint every N steps
    eval_every: int = 500            # Evaluate every N steps
    log_every: int = 10              # Log every N steps
    
    # Misc
    seed: int = 42                   # Random seed for reproducibility
    device: str = "auto"             # Device: "auto", "cuda", "mps", or "cpu"
    compile: bool = False            # Use torch.compile (PyTorch 2.0+)
    
    def get_device(self) -> str:
        """Auto-detect best available device"""
        if self.device != "auto":
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        return "cpu"


@dataclass
class GenerationConfig:
    """
    Text Generation Configuration
    
    Settings for sampling and generating text from the model.
    """
    max_new_tokens: int = 200        # Maximum tokens to generate
    temperature: float = 0.8         # Sampling temperature (higher = more random)
    top_k: int = 50                  # Top-k sampling (0 = disabled)
    top_p: float = 0.9               # Nucleus sampling threshold
    repetition_penalty: float = 1.1  # Penalty for repeating tokens


# Preset configurations for different model sizes
# NOTE: For 8GB RAM (M1 Air), use "tiny" or "small"
MODEL_PRESETS = {
    # ~3M params - RECOMMENDED for 8GB RAM
    "tiny": ModelConfig(
        vocab_size=5000,
        max_seq_len=256,
        n_layers=4,
        n_heads=4,
        n_embd=256,
        dropout=0.1
    ),
    # ~10M params - OK for 8GB RAM with small batch
    "small": ModelConfig(
        vocab_size=5000,
        max_seq_len=256,
        n_layers=6,
        n_heads=6,
        n_embd=384,
        dropout=0.1
    ),
    # ~30M params - May be tight on 8GB RAM
    "medium": ModelConfig(
        vocab_size=10000,
        max_seq_len=512,
        n_layers=6,
        n_heads=8,
        n_embd=512,
        dropout=0.1
    ),
    # ~85M params - NOT recommended for 8GB RAM
    "large": ModelConfig(
        vocab_size=20000,
        max_seq_len=512,
        n_layers=8,
        n_heads=8,
        n_embd=768,
        dropout=0.1
    )
}


def get_model_config(size: str = "small") -> ModelConfig:
    """Get a preset model configuration by size name"""
    if size not in MODEL_PRESETS:
        raise ValueError(f"Unknown model size: {size}. Choose from: {list(MODEL_PRESETS.keys())}")
    return MODEL_PRESETS[size]
