"""Correctness and numerical equivalence tests across V0/V1/V2 inference modes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from config import gpt2_small_config, tiny_config
from model import MiniGPT


def test_autoregressive_equivalence() -> None:
    """Verify V0 (FP32 no-cache), V1 (FP32 KV-cache), and V2 (BF16 + KV + SDPA)
    produce identical autoregressive predictions on a deterministic recurrence task
    a[t] = (a[t-1] + a[t-2]) mod vocab_size.
    """
    torch.manual_seed(42)
    cfg = tiny_config(use_flash=False)
    model = MiniGPT(cfg).to("cuda")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    model.train()
    for _ in range(300):
        seqs = torch.zeros(64, 9, dtype=torch.long, device="cuda")
        seqs[:, 0] = torch.randint(0, cfg.vocab_size, (64,), device="cuda")
        seqs[:, 1] = torch.randint(0, cfg.vocab_size, (64,), device="cuda")
        for t in range(2, 9):
            seqs[:, t] = (seqs[:, t - 1] + seqs[:, t - 2]) % cfg.vocab_size

        inputs = seqs[:, :-1]
        targets = seqs[:, 1:].clone()
        targets[:, 0] = -100  # Mask unpredictable initial transition.

        optimizer.zero_grad()
        logits, _ = model(inputs)
        loss = criterion(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    prompt = torch.tensor([[1, 2]], device="cuda", dtype=torch.long)
    expected = [1, 2, 3, 5, 8, 13, 1, 14]

    out_v0 = model.generate(prompt, max_new_tokens=6, use_cache=False)[0].tolist()
    out_v1 = model.generate(prompt, max_new_tokens=6, use_cache=True)[0].tolist()

    model_v2 = MiniGPT(tiny_config(use_flash=True)).to(device="cuda", dtype=torch.bfloat16)
    model_v2.load_state_dict(model.state_dict())
    out_v2 = model_v2.generate(prompt, max_new_tokens=6, use_cache=True)[0].tolist()

    assert out_v0 == expected, f"V0 mismatch: {out_v0} != {expected}"
    assert out_v1 == expected, f"V1 mismatch: {out_v1} != {expected}"
    assert out_v2 == expected, f"V2 mismatch: {out_v2} != {expected}"
    print("[PASS] Autoregressive equivalence (V0 == V1 == V2 == ground truth)")


def test_kv_cache_and_sdpa_parity() -> None:
    """Verify exact KV-cache parity in FP32 and SDPA numerical parity in BF16 at 163M scale."""
    torch.manual_seed(0)
    prompt = torch.randint(0, 50257, (1, 128), device="cuda", dtype=torch.long)

    # 1. Exact FP32 parity between full recomputation and incremental KV cache.
    m_fp32 = MiniGPT(gpt2_small_config(use_flash=False)).to("cuda").eval()
    gen_no_cache = m_fp32.generate(prompt, max_new_tokens=32, use_cache=False)
    gen_kv_cache = m_fp32.generate(prompt, max_new_tokens=32, use_cache=True)
    assert torch.equal(gen_no_cache, gen_kv_cache), "KV Cache output diverged from FP32 baseline."
    print("[PASS] GPT-2 Small FP32 KV Cache exact token parity (32 steps)")

    # 2. Exact FP32 parity between explicit naive attention and SDPA.
    m_fp32_flash = MiniGPT(gpt2_small_config(use_flash=True)).to("cuda").eval()
    m_fp32_flash.load_state_dict(m_fp32.state_dict())
    with torch.no_grad():
        logits_fp32_naive, _ = m_fp32(prompt)
        logits_fp32_flash, _ = m_fp32_flash(prompt)
        fp32_diff = (logits_fp32_naive - logits_fp32_flash).abs().max().item()
        fp32_top1_match = torch.equal(logits_fp32_naive.argmax(dim=-1), logits_fp32_flash.argmax(dim=-1))
    assert fp32_diff < 1e-4, f"SDPA FP32 max abs diff too large: {fp32_diff}"
    assert fp32_top1_match, "FP32 top-1 predictions diverged between naive attention and SDPA."
    print(f"[PASS] GPT-2 Small FP32 Naive vs. SDPA parity (max_diff={fp32_diff:.2e}, top1_match=True)")

    # 3. BF16 numerical parity between explicit naive attention and FlashAttention (SDPA).
    # Note: BF16 has 7-bit mantissa precision (~7.8e-3 ULP at magnitude 1.0), so random-weight
    # argmax ties over 50k vocab are non-deterministic; we assert tight L_inf and cosine similarity.
    m_bf16_naive = m_fp32.to(dtype=torch.bfloat16)
    m_bf16_flash = m_fp32_flash.to(dtype=torch.bfloat16)
    with torch.no_grad():
        logits_naive, _ = m_bf16_naive(prompt)
        logits_flash, _ = m_bf16_flash(prompt)
        max_diff = (logits_naive - logits_flash).abs().max().item()
        cos_sim = torch.nn.functional.cosine_similarity(
            logits_naive.float().flatten(), logits_flash.float().flatten(), dim=0
        ).item()

    assert max_diff < 5e-2, f"SDPA BF16 max abs diff too large: {max_diff}"
    assert cos_sim > 0.9999, f"SDPA BF16 cosine similarity too low: {cos_sim}"
    print(f"[PASS] GPT-2 Small BF16 Naive vs. SDPA parity (max_diff={max_diff:.5f}, cos_sim={cos_sim:.6f})")


if __name__ == "__main__":
    test_autoregressive_equivalence()
    test_kv_cache_and_sdpa_parity()
