# MiniGPT-Infer

A lightweight, native PyTorch inference engine for decoder-only GPT architectures, implemented from scratch without high-level serving or modeling frameworks.

Targeting **GPT-2 Small scale (163M parameters, 12 layers, 12 heads, `d_model=768`)**, this repository implements and benchmarks incremental **Prefill / Decode KV Cache**, **BF16 mixed-precision inference**, and **FlashAttention (PyTorch SDPA)**, alongside deterministic correctness tests and an automated ablation benchmark suite.

---

## Key Features

- **Pure Native PyTorch Implementation**: Self-contained `MultiHeadAttention`, `TransformerBlock`, `MiniGPT`, and `@dataclass`-based `GPTConfig`, with presets for fast functional verification (`tiny_config`, ~100K params) and GPU inference profiling (`gpt2_small_config`, ~163M params).
- **Two-Stage Prefill / Decode KV Cache**: Separates compute-bound prompt prefill from memory-bandwidth-bound single-token decode via incremental `K/V` concatenation along the sequence dimension (`dim=2`) and explicit `past_len` positional indexing, eliminating $O(S^2)$ redundant projection and attention recomputation.
- **BF16 + FlashAttention (SDPA)**: Toggleable attention backend (`use_flash`) comparing explicit $O(S^2)$ scaled dot-product attention against `torch.nn.functional.scaled_dot_product_attention`, using `is_causal=(S > 1)` to handle causal prompt prefill and full-history single-token decode in a unified code path.
- **End-to-End Correctness & Numerical Parity Tests**: Verifies exact autoregressive equivalence (`V0 == V1 == V2 == ground truth`) on a deterministic modular recurrence task, bit-exact FP32 KV-cache decoding at 163M scale, and FP32/BF16 numerical parity between naive attention and SDPA.

---

## Project Structure

```text
MiniGPT-Infer/
├── config.py                   # Model hyperparameters and preset configurations
├── model.py                    # Native PyTorch GPT model with KV Cache and SDPA
├── benchmark.py                # End-to-end ablation and long-context prefill benchmark
├── tests/
│   └── test_correctness.py     # Autoregressive equivalence and numerical parity tests
├── results/
│   └── benchmark_summary.png   # 4-panel throughput, latency, and VRAM comparison figure
├── pyproject.toml              # Project metadata and uv dependency specification
└── README.md
```

---

## Inference Dataflow

```text
Prompt Token IDs [B, S_prompt]
       │
       ▼  Stage 1: Prefill  (pos = [0, 1, ..., S_prompt - 1])
  Token Embedding + Positional Embedding
       │
       ▼  12 × TransformerBlock (Pre-Norm + MultiHeadAttention + SiLU FFN)
       │     ├─ is_causal = True   (causal attention over prompt)
       │     └─ initialize per-layer KV cache: kv_caches[0..11] = (K, V)
       │
       ▼  Final LayerNorm -> lm_head -> argmax -> first generated token (TTFT)
       │
       ▼  Stage 2: Decode Loop  (input [B, 1], pos = [past_len])
       │     ├─ concatenate (K_past, K_new) and (V_past, V_new) along dim=2
       │     └─ is_causal = False  (attend to all cached + current tokens) -> TPOT
```

---

## Benchmark Results

> **Hardware / Software**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) · PyTorch `2.15.0+cu132` · Python `3.12`  
> **Model**: GPT-2 Small (`vocab_size=50257`, `d_model=768`, `num_heads=12`, `num_layers=12`, **163M parameters**)

![MiniGPT-Infer Benchmark Summary](results/benchmark_summary.png)

### 1. End-to-End Autoregressive Generation Ablation (Prompt = 128 tokens)

#### Generate 256 tokens

| Version | Configuration | Total (s) | TTFT (ms) | TPOT (ms) | Throughput (tok/s) | Peak VRAM (MB) | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V0** | FP32, No Cache, Naive Attention | `4.112` | `7.10` | `16.10` | `62.3` | `822.2` | `1.00×` |
| **V1** | FP32, +KV Cache, Naive Attention | `0.783` | `5.35` | `3.05` | `326.8` | `700.7` | **`5.25×`** |
| **V2** | **BF16, +KV Cache, +FlashAttention (SDPA)** | **`0.463`** | **`2.22`** | **`1.81`** | **`552.4`** | **`352.9`** | **`8.87×`** |

#### Generate 512 tokens

| Version | Configuration | Total (s) | TTFT (ms) | TPOT (ms) | Throughput (tok/s) | Peak VRAM (MB) | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V0** | FP32, No Cache, Naive Attention | `11.999` | `6.16` | `23.47` | `42.7` | `925.8` | `1.00×` |
| **V1** | FP32, +KV Cache, Naive Attention | `1.668` | `5.94` | `3.25` | `306.9` | `722.7` | **`7.19×`** |
| **V2** | **BF16, +KV Cache, +FlashAttention (SDPA)** | **`0.929`** | **`2.17`** | **`1.81`** | **`551.2`** | **`371.3`** | **`12.92×`** |

**Observations**:
- **KV Cache (V0 → V1)**: At 512 generated tokens, TPOT drops from `23.47 ms` to `3.25 ms` and throughput scales from `42.7` to `306.9 tok/s` (**7.19× speedup**), converting per-step complexity from quadratic recomputation to linear cache scan.
- **BF16 + SDPA (V1 → V2)**: Halving parameter and KV-cache precision reduces end-to-end peak VRAM from `925.8 MB` to `371.3 MB` (**59.9% reduction**) and raises decode throughput to **`551.2 tok/s`** (**12.92× speedup** over V0).

---

### 2. Long-Context Prefill Ablation (BF16, Batch Size = 4)

Full-model prefill latency and isolated single-layer `MultiHeadAttention` activation memory comparing explicit $O(S^2)$ attention against SDPA:

| Sequence Length | Naive Latency (ms) | SDPA Latency (ms) | Prefill Speedup | Naive Attn VRAM (MB) | SDPA Attn VRAM (MB) | VRAM Saved |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **512** | `44.25` | `27.36` | `1.62×` | `71.9` | `23.6` | **`67.1%`** |
| **1024** | `111.92` | `59.35` | `1.89×` | `231.1` | `38.1` | **`83.5%`** |
| **2048** | `354.39` | `121.49` | **`2.92×`** | `840.1` | **`68.1`** | **`91.9%`** |

At `seq_len = 2048`, materializing the `(B, H, S, S)` attention score matrix consumes `840.1 MB` of activation memory in a single layer; fused tiled SDPA keeps activation overhead linear at `68.1 MB` (**91.9% savings**) while delivering a **2.92× prefill speedup**.

---

## Engineering Notes

1. **Unified Causal Masking Invariant (`is_causal=(S > 1)`)**: PyTorch SDPA applies an upper-triangular causal mask aligned to the top-left of the `(S, T)` matrix when `is_causal=True`. Passing `is_causal=True` during single-token decode (`S = 1, T = past_len + 1`) would mask out cached history positions `1..past_len`. Setting `is_causal=(S > 1)` preserves strict causality during prefill while allowing single-token decode to attend across the entire cached context.
2. **Isolating Attention Activation VRAM**: In full-model long-context prefill (`B = 4, S = 2048, V = 50257`), the output logits tensor from `lm_head` alone occupies ~785 MB in BF16 and masks attention memory scaling. `benchmark.py` therefore isolates single-layer `MultiHeadAttention` peak delta VRAM alongside full-model latency.
3. **BF16 Parity Verification**: Because BF16 uses a 7-bit mantissa (~`7.8e-3` ULP near magnitude `1.0`), `tests/test_correctness.py` asserts exact token parity for FP32 KV Cache (`V0 == V1`) and FP32 SDPA (`max_diff < 1e-4`), and verifies BF16 SDPA via $L_\infty$ bound (`< 5e-2`) and cosine similarity (`> 0.9999`) in addition to exact trained-model generation parity.

---

## Quick Start

Requires Python 3.12, CUDA-enabled PyTorch, and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Create virtual environment and install dependencies
uv sync

# 2. Run correctness and numerical parity test suite
uv run python tests/test_correctness.py

# 3. Run end-to-end and long-context prefill benchmarks (regenerates results/benchmark_summary.png)
uv run python benchmark.py
```
