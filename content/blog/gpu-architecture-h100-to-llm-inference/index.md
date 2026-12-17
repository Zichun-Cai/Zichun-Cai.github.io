---
title: "GPU 架构与性能模型（H100 视角）：从硬件到 LLM 推理"
date: 2026-12-17
description: "H100 视角精简版：以 H100 SXM 80 GB 为例，从 GPU 内部架构、计算模型与通信/Roofline 模型出发，系统理解 LLM Prefill、Decode 与 KV Cache 推理性能"
tags:
  - GPU Architecture
  - AI Infra
  - LLM
image:
  preview_only: true
---

理解大模型推理性能，先理解三个问题：GPU 有什么硬件资源、如何完成计算、数据如何移动。最后将同一套模型用于 Prefill 与 Decode。

本文以 H100 SXM 80 GB 为例。图中橙色是计算、蓝色是存储、绿色是数据移动，红框标出本节重点。硬件规格为标称峰值，性能计算为理想估算，不是实测。

## 1. GPU 内部架构

### 1.1 从整张 H100 到一个 SM

![H100 整卡架构](01-h100-overview.svg)

GPU 不是由大量彼此独立的 CPU 式核心构成，而是由 SM（Streaming Multiprocessor）组织执行。H100 SXM 有 132 个启用的 SM；每个 SM 内有专用的计算单元和片上存储，整卡共享 L2，并访问 HBM。（完整 GH100 芯片有 144 SM，不能混用 SKU。）

| H100 SXM | 单个 SM | 整卡 |
|---|---:|---:|
| SM | 1 | 132 |
| FP32 CUDA Core | 128 | 16,896 |
| Tensor Core | 4 | 528 |
| Warp Scheduler | 4 | 528 |
| Register File | 256 KiB | SM 局部 |
| Shared Memory / L1 | 合计 256 KiB | SM 局部 |
| L2 Cache | — | 50 MB |
| HBM3 | — | 80 GB |

### 1.2 打开一个 SM

![SM 内部架构](02-sm-internal.svg)

一个 H100 SM 有四个处理分区；每分区含一个 Warp Scheduler、32 个 FP32 Core 与一个 Tensor Core 等资源。红框突出本节讨论的两类计算单元。

| 部件 | 做什么 | LLM 示例 |
|---|---|---|
| FP32 CUDA Core | 标量浮点运算 | Residual、部分 Normalization |
| Tensor Core | 矩阵乘累加 | QKV、FFN、Attention |
| INT32 / SFU | 整数、部分特殊函数 | 索引、地址、exp、rsqrt（视实现） |
| Warp Scheduler | 调度就绪 Warp | 隐藏访存延迟 |
| LD/ST | 加载、存储指令 | 权重与激活读写 |
| TMA | Hopper 异步搬运多维 Tile | 为 GEMM 提供数据 |
| Register / Shared Memory | 局部操作数、片上复用 | 累加结果、矩阵 Tile |

注意：CUDA 是编程平台，CUDA Core 是执行资源；Tensor 是数据对象，Tensor Core 是专门的矩阵计算资源。PyTorch Tensor 运算不一定使用 Tensor Core。

### 1.3 存储层级：为什么不能每次都去 HBM？

| 存储 | 容量 | 共享范围 | 主要用途 |
|---|---:|---|---|
| Registers | 256 KiB/SM | 线程逻辑私有 | 操作数、累加 |
| Shared Memory | 最大 228 KiB/SM | 普通 CTA | Tile 复用 |
| L1 | 与 Shared Memory 合计 256 KiB/SM | SM | 硬件缓存 |
| L2 | 50 MB | GPU | 跨 SM 复用 |
| HBM3 | 80 GB | GPU | 权重、KV Cache、激活 |

一个 4096 × 4096 的 BF16 矩阵约 32 MiB，而一个 128 × 64 的 BF16 Tile 只需 16 KiB。整个矩阵通常不能驻留 SM 片上存储，但小块可以。这是 Tiling 的硬件出发点。

## 2. GPU 的计算模型

### 2.1 Kernel 如何映射到硬件？

![CUDA 执行模型](03-cuda-execution.svg)

一次 Kernel Launch 创建一个 Grid，由许多 CTA（Thread Block）组成。每个 CTA 包含若干线程，每 32 个线程组成一个 Warp；普通 CTA 在一个 SM 上执行，SM 的硬件调度器选择就绪 Warp。当某个 Warp 等待数据时，可以发射其他就绪 Warp 的指令。

例如 264 个 CTA、每个 128 线程，逻辑上有 1,056 个 Warp。它们由 132 个 SM 动态调度，并不是 33,792 个独立物理核心。

H100 的每个 SM 最多驻留 64 Warp、32 CTA；实际受 Register 和 Shared Memory 等资源限制。SM 覆盖率、Warp Occupancy、Tensor Core 活动率是不同的指标。

### 2.2 CUDA Core 与 Tensor Core

![FMA 与 MMA 对照](04-fma-mma.svg)

标量 FMA：d = a × b + c，每次按 2 FLOPs 计。矩阵 MMA：D = A × B + C，多个线程协作提供矩阵操作数、积累结果。

| H100 SXM 执行资源 | 峰值算力 |
|---|---:|
| FP32 CUDA Core | 67 TFLOP/s |
| BF16 Tensor Core（Dense） | 989.5 TFLOP/s |
| FP8 Tensor Core（Dense） | 1,979 TFLOP/s |
| BF16 Tensor Core（2:4 Sparse，有效） | 1,979 TFLOP/s |

Tensor Core 虽然数量更少，却能并行处理矩阵计算。表中的倍数不是单个核心之间的速度比，也不能把结构化稀疏峰值直接用于普通 MoE 或 Delta 稀疏。

### 2.3 GEMM 如何被执行？

![分块 GEMM 与数据流](05-tiled-gemm-animated.svg)

设 C = AB，A 的形状为 M × K、B 为 K × N。计算工作量为 F = 2MNK FLOPs。GPU 将 C 划分成许多输出 Tile，由 CTA 分担；每个 CTA 沿 K 维分块加载 A、B，累加输出。Hopper 的 WGMMA 可由四个 Warp 协作发出异步 MMA；TMA 可将 Global Memory 的多维数据块异步搬入 Shared Memory，减少显式搬运开销。

Tiling 的意义是提高片上数据复用。Double Buffering 则在计算当前 Tile 的同时搬运下一个 Tile。Tile 过大可能增加 Register / Shared Memory 占用或减少 CTA 数量，因此不是越大越好。

### 2.4 计算时间与并行度

设 F 为总 FLOPs，P 为相关精度和执行资源的峰值算力，则理想计算时间下界为：

**T_compute ≥ F / P**

总工作量相同，不代表并行度相同。Work–Span 模型用工作量 W、关键路径 S 和 p 个等效处理器表示执行下界：

**T_p ≥ max(W / p, S)**

例如输出 Tile 固定为 128 × 128，N=K=4096，M=1 时仅有 32 个 CTA；M=1024 时有 256 个 CTA。前者可能无法覆盖 H100 的全部 132 SM，而后者可覆盖，但实际调度受资源和形状约束。

## 3. GPU 的通信模型

### 3.1 从片上通信到 GPU Cluster

![计算与通信路径](06-communication.svg)

GPU 的计算需要数据移动：SM 内部寄存器和片上存储、SM 与 L2、L2 与 HBM、GPU 与 GPU、以及节点间网络。不同通路的速度差异很大。

| 路径 | 常见技术 | 用途 |
|---|---|---|
| 片内 | Register / Shared Memory / L2 | Tile 复用与数据加载 |
| GPU–HBM | HBM Memory Bus | 权重与 KV Cache |
| GPU–GPU | NVLink / NVSwitch | TP、EP、集合通信 |
| GPU–Host / NIC | PCIe | Offload、RDMA |
| 节点–节点 | InfiniBand / RoCE | 跨机通信 |

GPUDirect RDMA 允许受支持的 RNIC 访问已注册的 GPU 内存，避免 Host DRAM 中转；不代表没有 CPU 控制开销或网络延迟。

### 3.2 带宽和延迟

![H100 数据移动带宽](07-bandwidth.svg)

| 通路 | 峰值带宽 | 理想搬运 1 GB |
|---|---:|---:|
| HBM3 | 3,350 GB/s | 0.30 ms |
| NVLink | 450 GB/s（单向合计） | 2.22 ms |
| PCIe Gen5 x16 | 约 64 GB/s（单向标称） | 15.6 ms |
| 400 Gb/s NIC 示例 | 50 GB/s（线速） | 20.0 ms |

用 α–β（Hockney）模型描述单次传输：**T_comm = α + D / B**。α 是启动延迟，D 为数据量，B 为有效带宽。小数据更容易受启动延迟影响，大数据更容易受带宽影响。表格用标称带宽估算，未计拓扑、协议、同步和竞争。

### 3.3 将计算模型与通信模型结合：Roofline

![H100 BF16 Roofline](08-roofline.svg)

设计算量 F（FLOP）、数据搬运量 D（Byte）、算力 P（FLOP/s）、带宽 B（Byte/s）。

**算术强度 I = F / D；理论时间 T ≥ max(F / P, D / B)**

**性能上界 = min(P, B × I)**

以 H100 BF16 Dense 矩阵计算为例：P = 989.5 TFLOP/s，B = 3.35 TB/s，所以临界算术强度 P/B ≈ 295 FLOP/Byte。I 较低更容易带宽受限，I 较高更容易算力受限。该图仅比较 Tensor Core 与 HBM 理想上限，CUDA Core 运算需用对应算力；L2 命中、片上带宽、并行度等也影响实际结果。

## 4. 用同一套模型理解 LLM 推理

### 4.1 Prefill 与 Decode 为什么不同？

![Prefill 与 Decode 权重复用对照](09-prefill-decode.svg)

Prefill 的许多输入 token 已知，可以同时参与矩阵计算；自回归 Decode 每条序列每步通常仅产生一个新 token，多个并发请求可以合成 Batch。

取一个 4096 × 4096 BF16 Linear Layer，Y = XW，M 为参与同一次计算的 token 数。假设输入、权重与输出各传输一次，F = 2Md²，D = 2(d² + 2Md) Bytes，d=4096。

| 指标 | Prefill M=1024 | Decode M=1 |
|---|---:|---:|
| 权重大小 | 32 MiB | 32 MiB |
| 理想总数据量 | 48 MiB | 32.016 MiB |
| FLOPs | 34.36 GFLOPs | 33.55 MFLOPs |
| 算术强度 | 682.67 FLOP/B | ≈1 FLOP/B |
| H100 理想计算时间 | 34.72 μs | 0.034 μs |
| H100 理想 HBM 时间 | 15.02 μs | 10.02 μs |
| 主要倾向 | 算力瓶颈 | 带宽瓶颈 |

同一份权重，计算量相差 1024 倍，而理想数据量仅相差约 1.5 倍。这就是 Prefill 与小 Batch Decode 的主要差异。这里只分析一个 Linear，不代表整模型；批处理、缓存和实际 Kernel 可能改变瓶颈。

### 4.2 长上下文 Decode：KV Cache

![Decode Attention 的 KV 读取](10-kv-cache.svg)

Attention 为 Softmax(QKᵀ / √d_h)V。Decode 计算新的 Query，却仍需访问历史 KV。对单个 Query Head，若使用 BF16 且忽略其他开销，QK 与加权 V 约为 4Ld_h FLOPs，读取约 4Ld_h Bytes，算术强度约为 1 FLOP/Byte。

假设 48 层、4 个 KV Head、Head Dimension=128，BF16，每 token 的全模型 KV 为 96 KiB。单序列 4096 token 约 384 MiB，32 条序列则约 12 GiB。GQA、KV Quantization、Paged Attention 等分别从共享、数据大小、内存管理等角度优化实际执行；实际读取量也受缓存和 Kernel 复用影响。

### 4.3 从瓶颈理解优化

| 现象 | 更值得关注的方向 |
|---|---|
| Prefill GEMM 计算受限 | Tensor Core 效率、低精度、Tiling |
| Decode 权重读取受限 | Weight Quantization、Continuous Batching |
| 长上下文 KV 读取受限 | GQA / MLA、KV 量化、Attention Kernel |
| 小 GEMM 的 SM 覆盖不足 | 合适的 Tile、Split-K、Grouped GEMM |
| 大量短 Kernel 出现 Launch Gap | CUDA Graph、Kernel Fusion |
| 多卡推理通信受限 | TP / EP 划分、集合通信与重叠 |

CUDA Graph 减少重复 Host 提交开销，不直接提高 HBM 带宽或 Tensor Core 峰值；Kernel Fusion 可能减少中间结果写回，也可能增加寄存器压力。所有瓶颈最终应使用 Profiling 验证。

## 参考资料

- [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- [NVIDIA H100 官方产品规格](https://www.nvidia.com/en-us/data-center/h100/)
- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [NVIDIA Matrix Multiplication Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/)
- [PTX ISA（WGMMA）](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [Roofline Model](https://doi.org/10.1145/1498765.1498785)
- [GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/)
