"""End-to-end ablation and long-context prefill benchmark suite for MiniGPT-Infer.

Benchmarks:
    1. End-to-end autoregressive generation (V0 -> V1 -> V2) measuring total latency,
       TTFT, TPOT, throughput (tokens/s), and peak GPU memory (MB).
    2. Long-context prefill ablation (seq_len = 512 / 1024 / 2048, batch = 4) comparing
       explicit O(S^2) attention against PyTorch SDPA (FlashAttention) in BF16.

Outputs a 4-panel summary figure to results/benchmark_summary.png.
"""

import gc
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from config import gpt2_small_config
from model import MiniGPT, MultiHeadAttention


def cleanup_gpu() -> None:
    """Release cached GPU allocations and reset peak memory tracking counters."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def bench_end_to_end(
    version_name: str,
    dtype: torch.dtype,
    use_cache: bool,
    use_flash: bool,
    prompt_len: int = 128,
    gen_len: int = 256,
) -> dict[str, float | str]:
    """Run synchronized end-to-end generation benchmark for a single configuration."""
    cleanup_gpu()
    torch.manual_seed(42)
    cfg = gpt2_small_config(use_flash=use_flash, max_len=prompt_len + gen_len + 16)
    model = MiniGPT(cfg).to(device="cuda", dtype=dtype).eval()
    weight_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    prompt = torch.randint(0, cfg.vocab_size, (1, prompt_len), device="cuda", dtype=torch.long)

    # Warm up CUDA kernels and allocator pools before timing.
    model.generate(prompt, max_new_tokens=5, use_cache=use_cache)

    # Measure TTFT (single prefill forward pass).
    with torch.no_grad():
        torch.cuda.synchronize()
        t_prefill = time.perf_counter()
        model(prompt, kv_caches=None)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t_prefill) * 1000.0

    # Measure full generation latency and peak allocated VRAM.
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.generate(prompt, max_new_tokens=gen_len, use_cache=use_cache)
    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    throughput = gen_len / total_s
    tpot_ms = (total_s * 1000.0 - ttft_ms) / max(gen_len - 1, 1)

    del model, prompt
    cleanup_gpu()

    return {
        "name": version_name,
        "weight_mb": weight_mb,
        "peak_mb": peak_mb,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "total_s": total_s,
        "throughput": throughput,
    }


def bench_long_seq_prefill(
    seq_lens: tuple[int, ...] = (512, 1024, 2048),
    batch_size: int = 4,
    iters: int = 3,
) -> list[dict[str, float | int]]:
    """Compare full-model prefill latency and isolated attention activation VRAM."""
    records: list[dict[str, float | int]] = []
    for seq_len in seq_lens:
        row: dict[str, float | int] = {"seq_len": seq_len}
        for label, use_flash in [("naive", False), ("flash", True)]:
            # 1. Full-model prefill latency in BF16.
            cleanup_gpu()
            cfg = gpt2_small_config(use_flash=use_flash, max_len=seq_len + 16)
            model = MiniGPT(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
            x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device="cuda", dtype=torch.long)

            with torch.no_grad():
                model(x, kv_caches=None)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    model(x, kv_caches=None)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / iters

            del model, x
            cleanup_gpu()

            # 2. Isolated single-layer attention activation VRAM (excluding lm_head logits).
            attn = MultiHeadAttention(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
            h = torch.randn(batch_size, seq_len, cfg.d_model, device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                attn(h, kv_cache=None)
                torch.cuda.synchronize()
                base_mb = torch.cuda.memory_allocated() / (1024 ** 2)
                torch.cuda.reset_peak_memory_stats()
                attn(h, kv_cache=None)
                torch.cuda.synchronize()
                attn_act_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) - base_mb

            row[f"{label}_ms"] = ms
            row[f"{label}_attn_mb"] = attn_act_mb

            del attn, h
            cleanup_gpu()
        records.append(row)
    return records


def save_charts(
    e2e_256: list[dict[str, float | str]],
    e2e_512: list[dict[str, float | str]],
    prefill_rows: list[dict[str, float | int]],
    out_path: Path,
) -> None:
    """Render and save a 4-panel ablation comparison chart."""
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8), dpi=160, layout="constrained")

    labels = ["V0\nFP32\nNo Cache", "V1\nFP32\n+KV Cache", "V2\nBF16+KV\n+FlashAttn"]
    x = list(range(len(labels)))
    w = 0.34

    # Panel 1: End-to-end throughput.
    tps_256 = [float(r["throughput"]) for r in e2e_256]
    tps_512 = [float(r["throughput"]) for r in e2e_512]
    b1 = axes[0].bar([i - w / 2 for i in x], tps_256, width=w, label="Gen 256 tokens", color="#4C78A8")
    b2 = axes[0].bar([i + w / 2 for i in x], tps_512, width=w, label="Gen 512 tokens", color="#F58518")
    axes[0].set_title("End-to-End Throughput (Higher=Better)")
    axes[0].set_ylabel("Throughput (tokens/s)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, max(tps_256 + tps_512) * 1.18)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 10, f"{h:.0f}", ha="center", va="bottom", fontsize=8)

    # Panel 2: End-to-end peak VRAM at 512 generated tokens.
    peaks = [float(r["peak_mb"]) for r in e2e_512]
    b3 = axes[1].bar(x, peaks, width=0.5, color=["#E45756", "#72B7B2", "#54A24B"])
    axes[1].set_title("End-to-End Peak VRAM @ 512 Gen")
    axes[1].set_ylabel("Peak VRAM (MB)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, max(peaks) * 1.18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 18, f"{h:.0f} MB", ha="center", va="bottom", fontsize=9)

    # Panel 3: Long-context prefill latency.
    seqs = [int(r["seq_len"]) for r in prefill_rows]
    naive_ms = [float(r["naive_ms"]) for r in prefill_rows]
    flash_ms = [float(r["flash_ms"]) for r in prefill_rows]
    axes[2].plot(seqs, naive_ms, marker="o", linewidth=2.2, color="#E45756", label="Naive Attention")
    axes[2].plot(seqs, flash_ms, marker="s", linewidth=2.2, color="#54A24B", label="FlashAttention (SDPA)")
    axes[2].set_title("Prefill Latency (BF16, Batch=4)")
    axes[2].set_xlabel("Sequence Length (tokens)")
    axes[2].set_ylabel("Latency (ms)")
    axes[2].set_xticks(seqs)
    axes[2].set_ylim(0, max(naive_ms) * 1.18)
    axes[2].legend()
    axes[2].grid(True, linestyle="--", alpha=0.4)
    for sx, nm, fm in zip(seqs, naive_ms, flash_ms):
        axes[2].text(sx, nm + 12, f"{nm:.0f}ms", ha="center", fontsize=8, color="#E45756")
        axes[2].text(sx, fm - 22, f"{fm:.0f}ms", ha="center", fontsize=8, color="#54A24B")

    # Panel 4: Isolated single-layer attention activation VRAM.
    naive_m = [float(r["naive_attn_mb"]) for r in prefill_rows]
    flash_m = [float(r["flash_attn_mb"]) for r in prefill_rows]
    axes[3].plot(seqs, naive_m, marker="o", linewidth=2.2, color="#E45756", label="Naive O(S^2)")
    axes[3].plot(seqs, flash_m, marker="s", linewidth=2.2, color="#54A24B", label="FlashAttention O(S)")
    axes[3].set_title("Attention Activation VRAM (Batch=4)")
    axes[3].set_xlabel("Sequence Length (tokens)")
    axes[3].set_ylabel("Activation VRAM (MB)")
    axes[3].set_xticks(seqs)
    axes[3].set_ylim(0, max(naive_m) * 1.18)
    axes[3].legend()
    axes[3].grid(True, linestyle="--", alpha=0.4)
    for sx, nm, fm in zip(seqs, naive_m, flash_m):
        axes[3].text(sx, nm + 22, f"{nm:.0f}MB", ha="center", fontsize=8, color="#E45756")
        axes[3].text(sx, fm + 22, f"{fm:.0f}MB", ha="center", fontsize=8, color="#54A24B")

    fig.suptitle(
        f"MiniGPT-Infer (163M GPT-2 Small) on {torch.cuda.get_device_name(0)}",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Device: {gpu_name} | PyTorch {torch.__version__}\n")

    configs = [
        ("V0 (FP32, No Cache)",         torch.float32,  False, False),
        ("V1 (FP32, +KV Cache)",        torch.float32,  True,  False),
        ("V2 (BF16, +KV Cache, +SDPA)", torch.bfloat16, True,  True),
    ]

    e2e_results: dict[int, list[dict[str, float | str]]] = {}
    for gen_len in (256, 512):
        print(f"=== End-to-End Generation (Prompt=128 -> Gen={gen_len}) ===")
        print(
            f"{'Config':<28s} | {'Total(s)':>8s} | {'TTFT(ms)':>8s} | "
            f"{'TPOT(ms)':>8s} | {'Tok/s':>8s} | {'Peak(MB)':>9s} | {'Speedup':>7s}"
        )
        print("-" * 92)
        rows = []
        base_t: float | None = None
        for name, dtype, use_cache, use_flash in configs:
            r = bench_end_to_end(name, dtype, use_cache, use_flash, prompt_len=128, gen_len=gen_len)
            if base_t is None:
                base_t = float(r["total_s"])
            speedup = base_t / float(r["total_s"])
            r["speedup"] = speedup
            rows.append(r)
            print(
                f"{str(r['name']):<28s} | {float(r['total_s']):8.3f} | {float(r['ttft_ms']):8.2f} | "
                f"{float(r['tpot_ms']):8.2f} | {float(r['throughput']):8.1f} | "
                f"{float(r['peak_mb']):9.1f} | {speedup:6.2f}x"
            )
        e2e_results[gen_len] = rows
        print()

    print("=== Long-Context Prefill Ablation (BF16, Batch=4) ===")
    prefill_rows = bench_long_seq_prefill(seq_lens=(512, 1024, 2048), batch_size=4)
    print(
        f"{'SeqLen':>6s} | {'Naive(ms)':>9s} | {'SDPA(ms)':>9s} | {'Speedup':>7s} | "
        f"{'NaiveAttn(MB)':>13s} | {'SDPAAttn(MB)':>12s} | {'VRAM Saved':>10s}"
    )
    print("-" * 82)
    for r in prefill_rows:
        sp = float(r["naive_ms"]) / float(r["flash_ms"])
        mem_save = (1.0 - float(r["flash_attn_mb"]) / float(r["naive_attn_mb"])) * 100.0
        print(
            f"{int(r['seq_len']):6d} | {float(r['naive_ms']):9.2f} | {float(r['flash_ms']):9.2f} | "
            f"{sp:6.2f}x | {float(r['naive_attn_mb']):13.1f} | {float(r['flash_attn_mb']):12.1f} | "
            f"{mem_save:9.1f}%"
        )

    chart_path = Path(__file__).resolve().parent / "results" / "benchmark_summary.png"
    save_charts(e2e_results[256], e2e_results[512], prefill_rows, chart_path)
    print(f"\nSaved benchmark chart to: {chart_path}")


if __name__ == "__main__":
    main()
