"""Model configuration definitions for MiniGPT-Infer."""

from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Hyperparameters for the decoder-only Transformer architecture.

    Attributes:
        vocab_size: Token vocabulary size.
        d_model: Hidden representation dimension.
        num_heads: Number of multi-head attention heads (must divide d_model).
        num_layers: Number of stacked Pre-Norm Transformer decoder blocks.
        max_len: Maximum supported context length (prompt + generated tokens).
        use_flash: Whether to dispatch attention to PyTorch SDPA (FlashAttention).
    """

    vocab_size: int = 50257
    d_model: int = 768
    num_heads: int = 12
    num_layers: int = 12
    max_len: int = 1024
    use_flash: bool = False


def tiny_config(use_flash: bool = False) -> GPTConfig:
    """Compact ~100K-parameter preset for fast regression and equivalence tests."""
    return GPTConfig(
        vocab_size=20,
        d_model=64,
        num_heads=4,
        num_layers=2,
        max_len=64,
        use_flash=use_flash,
    )


def gpt2_small_config(use_flash: bool = False, max_len: int = 1024) -> GPTConfig:
    """GPT-2 Small scale (~163M parameters with untied embeddings) for inference benchmarking."""
    return GPTConfig(
        vocab_size=50257,
        d_model=768,
        num_heads=12,
        num_layers=12,
        max_len=max_len,
        use_flash=use_flash,
    )
