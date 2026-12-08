"""Native PyTorch decoder-only GPT inference model with KV Cache and SDPA support."""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import GPTConfig

KVCache = tuple[torch.Tensor, torch.Tensor]


class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention supporting incremental KV caching and SDPA.

    Tensor shape convention:
        B: batch size
        S: current input sequence length (S_prompt during prefill; 1 during decode)
        T: total cached + current sequence length
        H: number of attention heads
        D: hidden dimension (d_model = H * head_dim)
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.num_heads != 0:
            raise ValueError(
                f"d_model ({cfg.d_model}) must be divisible by num_heads ({cfg.num_heads})."
            )
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads
        self.use_flash = cfg.use_flash

        self.W_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
    ) -> tuple[torch.Tensor, KVCache]:
        B, S, D = x.shape

        # Project to Q/K/V and reshape to [B, H, S, head_dim] for batched attention.
        Q = self.W_q(x).reshape(B, S, self.num_heads, self.head_dim).transpose(-3, -2)
        K = self.W_k(x).reshape(B, S, self.num_heads, self.head_dim).transpose(-3, -2)
        V = self.W_v(x).reshape(B, S, self.num_heads, self.head_dim).transpose(-3, -2)

        # Append current K/V states along the sequence dimension (dim=2) during decode.
        if kv_cache is not None:
            K_past, V_past = kv_cache
            K = torch.cat([K_past, K], dim=2)
            V = torch.cat([V_past, V], dim=2)
        updated_kv: KVCache = (K, V)

        if self.use_flash:
            # Prefill (S > 1) requires causal masking over the prompt; decode (S == 1)
            # attends over all past and current K/V positions, so is_causal must be False.
            out = F.scaled_dot_product_attention(Q, K, V, is_causal=(S > 1))
        else:
            # Explicit O(S^2) scaled dot-product attention retained as ablation baseline.
            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if S > 1:
                causal_mask = torch.triu(
                    torch.ones(S, S, device=x.device, dtype=torch.bool),
                    diagonal=1,
                )
                scores = scores.masked_fill(causal_mask, float("-inf"))
            out = torch.softmax(scores, dim=-1) @ V

        # Merge heads back to [B, S, D] and apply output projection.
        out = out.transpose(-3, -2).contiguous().view(B, S, D)
        return self.W_o(out), updated_kv


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer decoder layer with residual attention and SiLU FFN."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model * 4, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.d_model * 4, cfg.d_model, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
    ) -> tuple[torch.Tensor, KVCache]:
        attn_out, updated_kv = self.attn(self.ln1(x), kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, updated_kv


class MiniGPT(nn.Module):
    """Lightweight decoder-only GPT model supporting prefill/decode KV caching."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_embed = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.ln_final = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(
        self,
        token_ids: torch.Tensor,
        kv_caches: Optional[list[KVCache]] = None,
    ) -> tuple[torch.Tensor, list[KVCache]]:
        _, S = token_ids.shape

        # Compute absolute position offsets from cached prefix length.
        past_len = 0 if kv_caches is None else kv_caches[0][0].shape[2]
        if past_len + S > self.cfg.max_len:
            raise ValueError(
                f"Total sequence length ({past_len + S}) exceeds max_len ({self.cfg.max_len})."
            )

        pos = torch.arange(past_len, past_len + S, device=token_ids.device)
        x = self.token_embed(token_ids) + self.pos_embed(pos)

        updated_caches: list[KVCache] = []
        for idx, block in enumerate(self.blocks):
            layer_cache = None if kv_caches is None else kv_caches[idx]
            x, updated_kv = block(x, kv_cache=layer_cache)
            updated_caches.append(updated_kv)

        logits = self.lm_head(self.ln_final(x))
        return logits, updated_caches

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Greedy autoregressive decoding.

        Args:
            prompt_ids: Prompt token indices of shape [B, S_prompt].
            max_new_tokens: Number of tokens to generate.
            use_cache: If False, recomputes full context every step (V0 baseline);
                if True, runs prefill once followed by incremental single-token decode.

        Returns:
            Token sequence of shape [B, S_prompt + max_new_tokens].
        """
        self.eval()
        ids = prompt_ids.clone()
        if max_new_tokens <= 0:
            return ids

        if not use_cache:
            for _ in range(max_new_tokens):
                logits, _ = self(ids, kv_caches=None)
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                ids = torch.cat([ids, next_token], dim=1)
            return ids

        # Stage 1: Prefill over the full prompt to initialize per-layer KV caches.
        logits, kv_caches = self(ids, kv_caches=None)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_token], dim=1)

        # Stage 2: Autoregressive decode processing one token per step.
        for _ in range(max_new_tokens - 1):
            logits, kv_caches = self(next_token, kv_caches=kv_caches)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, next_token], dim=1)

        return ids
