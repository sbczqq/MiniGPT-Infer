# MiniGPT-Infer

基于原生 PyTorch 从零实现的轻量级 GPT 解码器推理引擎，不依赖高层推理或建模框架。

本项目面向 **GPT-2 Small 规模（1.63 亿参数，12 层，12 头，`d_model=768`）** 的 Decoder-only 架构，手写实现并系统评估了 **Prefill / Decode 两阶段 KV Cache**、**BF16 半精度推理** 与 **FlashAttention（PyTorch SDPA）** 优化，配套完整的端到端正确性回归测试与自动化消融基准压测。

---

## 核心特性

- **原生 PyTorch 实现**：独立实现 `MultiHeadAttention`、`TransformerBlock`、`MiniGPT` 与基于 `@dataclass` 的 `GPTConfig`，内置快速功能回归配置（`tiny_config`，约 10 万参数）与性能基准配置（`gpt2_small_config`，约 1.63 亿参数）。
- **两阶段 Prefill / Decode KV Cache**：通过沿序列维度（`dim=2`）增量拼接历史 `K/V` 状态，并基于已缓存前缀长度 `past_len` 动态计算位置编码偏移，将计算密集的提示词预填充（Prefill）与显存带宽密集的逐词解码（Decode）解耦，消除自回归生成过程中的 $O(S^2)$ 重复计算。
- **BF16 混合精度与 FlashAttention（SDPA）**：支持通过 `use_flash` 开关在显式 $O(S^2)$ 朴素注意力与 `torch.nn.functional.scaled_dot_product_attention` 之间切换；利用 `is_causal=(S > 1)` 在同一路径下同时保证 Prefill 阶段因果掩码与 Decode 阶段全历史注意力语义正确。
- **端到端正确性与数值一致性测试**：在确定性模递推序列任务上验证 `V0 == V1 == V2 == 真实序列` 完全一致；在 1.63 亿参数规模下验证 FP32 KV Cache 逐词严格一致、FP32 朴素注意力与 SDPA 精确一致，以及 BF16 场景下的误差上界与余弦相似度校验。

---

## 项目结构

```text
MiniGPT-Infer/
├── config.py                   # 模型超参数与预设配置定义
├── model.py                    # 支持 KV Cache 与 SDPA 的原生 PyTorch GPT 模型
├── benchmark.py                # 端到端三级消融与长序列 Prefill 基准压测脚本
├── tests/
│   └── test_correctness.py     # 自回归等价性与数值一致性回归测试
├── results/
│   └── benchmark_summary.png   # 吞吐量、延迟与显存对比 4 合 1 图表
├── pyproject.toml              # 项目元信息与 uv 依赖配置
└── README.md                   # 项目说明文档
```

---

## 推理数据流架构

```text
输入提示词序列 [B, S_prompt]
       │
       ▼  阶段一：Prefill 预填充（位置索引 pos = [0, 1, ..., S_prompt - 1]）
  词嵌入 + 位置嵌入
       │
       ▼  12 × TransformerBlock（Pre-Norm + 多头注意力 + SiLU 前馈网络）
       │     ├─ is_causal = True   （提示词内部启用因果掩码）
       │     └─ 初始化各层历史缓存 kv_caches[0..11] = (K, V)
       │
       ▼  末尾 LayerNorm -> lm_head -> 贪心解码输出首个新词（对应 TTFT）
       │
       ▼  阶段二：Decode 增量解码循环（单步输入 [B, 1]，位置索引 pos = [past_len]）
       │     ├─ 沿 dim=2 拼接历史缓存 (K_past, V_past) 与当前新状态 (K_new, V_new)
       │     └─ is_causal = False  （新词关注全部历史与当前键值）-> 逐词输出（对应 TPOT）
```

---

## 基准压测结果

> **测试环境**：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存） · PyTorch `2.15.0+cu132` · Python `3.12`  
> **模型配置**：GPT-2 Small（`vocab_size=50257`，`d_model=768`，`num_heads=12`，`num_layers=12`，**1.63 亿参数**）

![MiniGPT-Infer 性能与显存对比图](results/benchmark_summary.png)

### 一、端到端自回归生成三级消融（提示词长度 = 128）

#### 1. 生成 256 个 Token

| 版本 | 推理配置 | 总耗时 (秒) | 首字延迟 TTFT (毫秒) | 单字延迟 TPOT (毫秒) | 吞吐量 (tokens/s) | 峰值显存 (MB) | 加速比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V0** | FP32 + 无缓存 + 朴素注意力 | `4.112` | `7.10` | `16.10` | `62.3` | `822.2` | `1.00×` |
| **V1** | FP32 + KV Cache + 朴素注意力 | `0.783` | `5.35` | `3.05` | `326.8` | `700.7` | **`5.25×`** |
| **V2** | **BF16 + KV Cache + FlashAttention (SDPA)** | **`0.463`** | **`2.22`** | **`1.81`** | **`552.4`** | **`352.9`** | **`8.87×`** |

#### 2. 生成 512 个 Token

| 版本 | 推理配置 | 总耗时 (秒) | 首字延迟 TTFT (毫秒) | 单字延迟 TPOT (毫秒) | 吞吐量 (tokens/s) | 峰值显存 (MB) | 加速比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V0** | FP32 + 无缓存 + 朴素注意力 | `11.999` | `6.16` | `23.47` | `42.7` | `925.8` | `1.00×` |
| **V1** | FP32 + KV Cache + 朴素注意力 | `1.668` | `5.94` | `3.25` | `306.9` | `722.7` | **`7.19×`** |
| **V2** | **BF16 + KV Cache + FlashAttention (SDPA)** | **`0.929`** | **`2.17`** | **`1.81`** | **`551.2`** | **`371.3`** | **`12.92×`** |

**实验结论**：
- **KV Cache 收益（V0 → V1）**：在生成 512 个 Token 时，单字延迟 TPOT 由 `23.47 ms` 降至 `3.25 ms`，吞吐量由 `42.7` 提升至 `306.9 tokens/s`（**7.19× 加速**），有效消除了随输出增长产生的平方级重复计算开销。
- **BF16 + SDPA 收益（V1 → V2）**：权重与缓存精度减半配合算子融合后，端到端峰值显存由 `925.8 MB` 降至 `371.3 MB`（**降低 59.9%**），吞吐量进一步提升至 **`551.2 tokens/s`**，相对 V0 基线综合提速 **`12.92×`**。

---

### 二、长序列 Prefill 消融（BF16 精度，批大小 = 4）

对比显式 $O(S^2)$ 朴素注意力与 FlashAttention（SDPA）在整网 Prefill 耗时及单层 `MultiHeadAttention` 激活显存上的表现：

| 序列长度 | 朴素注意力耗时 (毫秒) | SDPA 耗时 (毫秒) | Prefill 加速比 | 朴素注意力激活显存 (MB) | SDPA 激活显存 (MB) | 显存节省比例 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **512** | `44.25` | `27.36` | `1.62×` | `71.9` | `23.6` | **`67.1%`** |
| **1024** | `111.92` | `59.35` | `1.89×` | `231.1` | `38.1` | **`83.5%`** |
| **2048** | `354.39` | `121.49` | **`2.92×`** | `840.1` | **`68.1`** | **`91.9%`** |

当序列长度达到 `2048` 时，朴素注意力因需在显存中显式构造 `(B, H, S, S)` 注意力分数矩阵，单层激活显存膨胀至 `840.1 MB`；采用分块融合计算的 SDPA 将其压缩至线性量级的 `68.1 MB`（**节省 91.9%**），同时带来 **2.92×** 的 Prefill 耗时加速。

---

## 关键工程设计说明

1. **统一的因果掩码不变量（`is_causal=(S > 1)`）**：PyTorch SDPA 在 `is_causal=True` 时会将上三角掩码对齐至 `(S, T)` 矩阵左上角。若在单步 Decode（`S = 1, T = past_len + 1`）时误传 `is_causal=True`，会导致缓存中的历史键值 `1..past_len` 被错误屏蔽。通过设置 `is_causal=(S > 1)`，可在 Prefill 阶段保持严格因果约束，同时保证 Decode 阶段完整关注全部历史缓存。
2. **隔离测量注意力激活显存**：在长序列全模型 Prefill（`B = 4, S = 2048, V = 50257`）中，输出层 `lm_head` 产生的 BF16 Logits 张量单独占用约 785 MB 显存，会掩盖注意力层自身的显存增长规律。因此 `benchmark.py` 在统计整网 Prefill 延迟的同时，单独隔离测量单层 `MultiHeadAttention` 的峰值激活增量显存。
3. **BF16 数值一致性校验策略**：由于 BF16 仅具备 7 位尾数精度（量级 1.0 附近最小步长约 `7.8e-3`），`tests/test_correctness.py` 在 FP32 下严格校验 KV Cache 逐词完全一致以及 SDPA 与朴素注意力最大误差小于 `1e-4`；在 BF16 下除验证已训练模型的自回归生成完全一致外，对随机权重 1.63 亿参数模型采用 $L_\infty$ 误差上界（`< 5e-2`）与余弦相似度（`> 0.9999`）进行稳定性验证。

---

## 快速复现

环境要求：Python 3.12、支持 CUDA 的 PyTorch，以及 [`uv`](https://docs.astral.sh/uv/) 包管理工具。

```bash
# 1. 创建虚拟环境并同步依赖
uv sync

# 2. 运行正确性与数值一致性回归测试
uv run python tests/test_correctness.py

# 3. 运行端到端与长序列 Prefill 基准压测（重新生成 results/benchmark_summary.png）
uv run python benchmark.py
```
