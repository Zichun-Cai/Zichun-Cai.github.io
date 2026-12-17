---
title: "GPU 计算与通信（完整版）：从并行计算到 LLM 训推"
date: 2026-12-14
description: "完整版：从 GPU 计算存储结构与并行计算性能模型出发，结合 H100、B300 与昇腾 950DT 量化分析 LLM 推理与训练全流程"
tags:
  - GPU Architecture
  - AI Infra
  - LLM
image:
  preview_only: true
---

> 本版采用 **图文结合** 的呈现方式：大图用于总览和动态过程，小图用于补充概念，尽量避免纯文本框图。能用动图说明的内容直接使用动画 SVG，不再同时保留对应的静态版本。

在深入了解大模型的推理与训练优化之前，我们不妨先从高性能计算（HPC）出发，理解 GPU 如何进行计算，以及数据如何在不同计算设备和存储单元之间移动。本文以 NVIDIA GPU 的术语为主，使用通用的性能模型，并结合 H100、B300 和昇腾 950DT 分析 LLM 的典型任务。

本文按三个问题展开：GPU 有什么资源，计算任务如何使用资源，LLM 为什么在不同阶段出现不同瓶颈。先认识硬件，再建立数学模型，最后代入实际任务。

## 1. GPU 的计算、存储与通信资源

### 1.1 从 GPU 到 GPU Cluster

整个集群可以划分为三类资源：计算单元（Compute）、存储单元（Memory）和通信链路（Interconnect）。无论是片内访存还是跨服务器通信，本质上都是数据移动，但其延迟、带宽和粒度各不相同。

<div align="center">
  <img src="/blog/gpu-compute-and-communication/01-cluster-animated.svg" alt="GPU 集群结构" width="100%">
</div>

图中橙色为计算单元，蓝色为存储，绿色为通信。GPU 位于上方，主机 DRAM 和 RDMA NIC 位于下方。图是逻辑示意，并非所有数据都必须逐级经过 Register、Shared Memory、L2；GPUDirect RDMA 在支持的拓扑和软件条件下可以绕开主机 DRAM。

| 层级 | NVIDIA 术语 | 作用 |
| :--- | :--- | :--- |
| 计算组织 | SM（Streaming Multiprocessor） | 驻留、调度和执行线程块 |
| 矩阵运算 | Tensor Core | 矩阵乘累加（MMA） |
| 通用运算 | CUDA Core 等 | 浮点、整数、逐元素操作 |
| 特殊函数 | SFU 等 | 部分特殊数学函数 |
| 线程局部存储 | Registers | 操作数和中间结果 |
| SM 局部存储 | Shared Memory / L1 | 局部数据复用 |
| 设备级缓存 | L2 Cache | 跨 SM 数据复用 |
| 设备内存 | HBM / VRAM | 权重、KV Cache、激活、梯度 |
| 主机内存 | Host DRAM | 数据集、CPU Offload 等 |

昇腾 NPU 中的 Cube Core 和 Vector Core 分别承担矩阵及向量计算；其组织方式不应直接等同于 NVIDIA SM。

### 1.2 GPU 如何组织计算

<div align="center">
  <img src="/blog/gpu-compute-and-communication/02-execution.svg" alt="CUDA 执行模型" width="60%">
</div>

Kernel 是在 GPU 上执行的程序。一次普通 CUDA Kernel Launch 对应一个 Grid；Grid 包含多个 Thread Block（CTA），每个 Block 包含多个 Thread。NVIDIA GPU 以 32 个线程组成 Warp，并由 SM 上的 Warp Scheduler 调度。普通 CTA 被分配到一个 SM；一个 SM 可以驻留多个 CTA，受寄存器、Shared Memory、线程数等资源限制。Tensor Core 指令通常由多个线程协作发出，不能把一个线程直接理解为一个 Tensor Core。

### 1.3 多级存储：容量、共享范围、带宽和延迟

GPU 的存储并不是一个统一的大空间。离计算单元越近，通常局部带宽越高、访问延迟越低，但容量也越小。缓存（Cache）和软件管理的片上存储需要区分：L1/L2 通常由硬件管理，Shared Memory 则由程序显式管理。Register 是线程局部操作数存储，并不是 Cache。HBM 本身也是 DRAM，只是采用高带宽堆叠封装；下文 Host DRAM 指 CPU 主机内存。

<div align="center">
  <img src="/blog/gpu-compute-and-communication/28-memory-hierarchy.svg" alt="存储层级" width="85%">
</div>

以 H100 SXM（132 SM）为例，以下为公开规格 [11,12]：

| 层级 | 容量 | 共享范围 | 管理与用途 |
|---|---:|---|---|
| Register File | 64K 个 32-bit Register/SM，即 256 KiB | SM 内物理资源，线程逻辑私有 | 操作数与累加器 |
| Shared Memory / L1 | 合计 256 KiB/SM；Shared Memory 最大 228 KiB/SM | 普通 Shared Memory 在 CTA 内共享，L1 为 SM 局部 | Tile 缓冲、缓存 |
| L2 Cache | 50 MB/设备（官方标称） | 跨 SM | 硬件缓存 |
| HBM3 | 80 GB/设备 | GPU 全局 | 模型权重、KV、Activation |
| Host DRAM | 取决于服务器，如 512 GB | CPU 与受支持设备 | 数据集、Offload |

Shared Memory 与 L1 的容量不可简单相加；Hopper 支持配置 carveout。全部 SM 的局部存储容量也不能当作一个可以任意访问的大缓存。Thread Block Cluster 的 Distributed Shared Memory 是例外机制，而不是所有 SM 无条件共享。

**带宽与延迟不是同一个概念。** 延迟描述一次访问多久才能完成，带宽描述连续传输每秒能移动多少数据。为了给出数量级，以下列出 Hopper H800 PCIe 的公开微基准 [13]，不是 H100 SXM 的实测值：

| 层级 | 访问延迟（cycle） | 吞吐（原始测试口径） |
|---|---:|---:|
| L1 | 32 | 125.8 B/cycle/SM（FP32） |
| Shared Memory | 29 | 127.9 B/cycle/SM（float4） |
| L2 | 264.5–502 | 4472.3 B/cycle（整卡 FP32） |
| Global Memory | 656 | 1861.5 GB/s（整卡） |

以该实验设备 1.755 GHz 最大时钟作名义换算，L2 约 7.85 TB/s；Shared Memory 约 224 GB/s/SM（114 SM 合计约 25.6 TB/s，仅为各局部通路吞吐求和）。这不是 H100 保证带宽，也不意味着一个 CTA 可以使用整卡 Shared Memory 带宽。Register 没有适合与 HBM 直接对比的统一公开带宽规格，不能随意填写。微基准的访问模式、频率、缓存命中与 bank conflict 都会影响结果。

例如一个 BF16 4096×4096 权重矩阵约 32 MiB，可能适合放进 50 MB L2 的容量范围，但不保证缓存命中；整个 30B BF16 模型约 60 GB，显然无法驻留 L2。一个 128×64 BF16 Tile 则仅 16 KiB，能够进入 Shared Memory。这个容量差异解释了为什么 GEMM 需要 Tiling：把大型数据的局部工作集留在片上。

### 1.4 通信结构：从片内到跨节点

| 通信路径 | 技术 | 典型场景 |
| :--- | :--- | :--- |
| SM 内部 | Register、Shared Memory 数据通路 | 局部计算和复用 |
| SM ↔ L2 | 片内互联 | Tile 加载 |
| GPU ↔ HBM | Memory Bus | 权重、KV 读取 |
| GPU ↔ GPU | NVLink / NVSwitch；昇腾 UB | TP、EP |
| GPU ↔ Host / NIC | PCIe / C2C | Offload、RDMA |
| Node ↔ Node | InfiniBand / RoCE | 跨节点 DP、EP、PP |

Scale-up 构建紧密耦合的设备域，Scale-out 扩大集群规模。RDMA 是远程直接内存访问机制，而不是物理网络本身。

> 关于多卡与跨节点集合通信原语（AllReduce、AllGather、ReduceScatter、All-to-All）以及 DP、TP、PP、EP 等大模型并行策略的系统讲解，可以参考前一篇博客 [《分布式通信与 GPU 并行计算》](../distributed-communication-and-gpu-parallel/)。

以下以 H100 SXM 和一台示例服务器说明实际带宽的数量级。设备链路均按单方向估计；HBM 为标称峰值，不等同于同时读写各有一份峰值。

| 数据通路 | 带宽 | 口径 |
|---|---:|---|
| H100 ↔ HBM | 3350 GB/s | 单 GPU 标称 |
| H100 ↔ NVLink fabric | 450 GB/s | 单 GPU 所有链路单向合计 |
| H100 ↔ PCIe Gen5 x16 | 约 64 GB/s | 单向标称，实际 payload 更低 |
| CPU ↔ DDR5-4800（8 通道示例） | 307.2 GB/s | 8 × 4.8 GT/s × 8 B；非特定服务器实测 |
| RNIC ↔ 400 Gb/s 网络（单端口示例） | 50 GB/s | 单向线速，未扣协议开销 |

<div align="center">
  <img src="/blog/gpu-compute-and-communication/29-bandwidth.svg" alt="通信带宽数量级" width="80%">
</div>

例如传输 1 GB，理想 HBM 耗时约 0.30 ms，NVLink 约 2.22 ms，PCIe 约 15.63 ms，400 Gb/s 网络约 20 ms。这些路径的资源范围不同，不能把它们相加当作设备带宽；跨节点传输还受 PCIe、交换网络、NIC 数量和拓扑约束。

### 1.5 通信补充：DMA、RDMA 与 GPUDirect RDMA

DMA（Direct Memory Access）是设备在本地直接读写内存的机制。CPU 可以发起传输，但不必逐字节复制。例如普通 NIC 也会使用 DMA，因此不能将 TCP/IP 简化为 CPU 亲手搬运所有数据。

RDMA（Remote Direct Memory Access）允许 RNIC 访问远端已经注册且授权的内存区域。CPU 负责建立 Queue Pair、注册内存、提交 Work Request 等控制操作；单边 RDMA Read/Write 不要求远端 CPU 逐次处理传输。数据可经过 CPU 的 I/O root complex 或内存控制器，但这不等于 CPU Core 执行复制指令。

GPUDirect RDMA 则使 RNIC 在支持的 PCIe 拓扑、驱动和内存注册机制下直接访问 GPU 内存，避免 Host DRAM bounce buffer [14]。注意 GPU 与 GPU 之间的 NVLink 互联和跨节点 GPUDirect RDMA 并不是同一概念。

<div align="center">
  <img src="/blog/gpu-compute-and-communication/30-rdma-animated.svg" alt="RDMA 与 GPUDirect RDMA" width="90%">
</div>

| 方式 | 逻辑数据路径（发送端到接收端） |
|---|---|
| Host RDMA | DRAM → RNIC → Network → RNIC → DRAM |
| GPU 通信（主机中转） | HBM → DRAM → RNIC → Network → RNIC → DRAM → HBM |
| GPUDirect RDMA | HBM → RNIC → Network → RNIC → HBM |

绿色实线为数据路径，灰色虚线为典型 CPU 控制路径。RDMA 不会消除网络传输时间，也不保证绕开所有 CPU 封装内的 I/O 硬件。实际通信性能需结合注册、同步、链路带宽及拓扑判断。

## 2. GPU 如何执行计算：从基础运算到性能模型

### 2.1 基础运算：Scalar、Vector 与 Reduction

标量运算如 `c = a + b` 仅处理单个数值。GPU 的优势在于大量类似操作能够并行执行。

向量加法是逐元素操作：

$$[1,2,3,4]+[5,6,7,8]=[6,8,10,12]$$

每个结果独立，可以由不同线程执行。BF16 向量加法包含 $N$ 次加法、理想读写 $6N$ Bytes，因此算术强度仅为 $1/6$ FLOPs/Byte。

Reduction（归约）将多个元素合并为一个结果，例如求和或最大值。树形求和的总工作量仍为 $N-1$ 次加法，但关键路径由 $O(N)$ 缩短到 $O(\log N)$。线程间需要通过 Warp Shuffle、Shared Memory 或其他机制交换中间结果。

<div align="center">
  <img src="/blog/gpu-compute-and-communication/03-vector-reduction.svg" alt="向量加法与归约" width="60%">
</div>

| 运算 | 主要执行资源 | LLM 示例 |
| :--- | :--- | :--- |
| Scalar / Element-wise | CUDA Core 等 | Residual Add、SiLU、AdamW |
| Reduction | CUDA Core、Shuffle、Shared Memory | RMSNorm、Softmax、Gradient Norm |
| 特殊函数 | SFU 或其他指令序列 | `exp`、`rsqrt` 等，视实现而定 |
| Matrix Multiply | Tensor Core 或通用计算单元 | Linear、Attention、FFN |

### 2.2 从向量点积到 GEMV、GEMM

向量点积是逐元素乘法加归约：

$$[1,2,3]\cdot[4,5,6]=4+10+18=32$$

长度 $K$ 的点积包含 $K$ 次乘法与 $K-1$ 次加法；使用 FMA（Fused Multiply-Add）计数时通常近似为 $2K$ FLOPs。

GEMV（General Matrix-Vector Multiplication）的标准形式为 $y=\alpha Ax+\beta y_0$。对于 $M\times K$ 的矩阵，计算量约为 $2MK$ FLOPs。矩阵每一行与向量做一次点积。

GEMM（General Matrix-Matrix Multiplication）的标准形式为：

$$C=\alpha AB+\beta C_0$$

其中 $A$ 为 $M\times K$，$B$ 为 $K\times N$，$C$ 为 $M\times N$。在 LLM 中经常使用简化形式 $Y=XW$。每个输出元素是 $A$ 的一行与 $B$ 的一列的点积。

<div align="center">
  <img src="/blog/gpu-compute-and-communication/04-gemm.svg" alt="GEMV 与 GEMM" width="80%">
</div>

GEMV 可以由 CUDA Core 或 Tensor Core 实现；大规模 GEMM 通常更适合 Tensor Core。QKV Projection、Attention 的矩阵乘法、FFN 以及反向传播都包含 GEMM，实际实现可能融合多个操作。

#### CUDA Core 与 Tensor Core：FMA 和 MMA

<div align="center">
  <img src="/blog/gpu-compute-and-communication/17-fma-mma.svg" alt="FMA 与 MMA" width="70%">
</div>

标量 FMA 执行 $c=ab+c$，按两次浮点运算计数。以一个教学用 $4\times4\times4$ MMA 为例，16 个输出元素各做 4 次乘累加，对应 128 FLOPs。实际 Tensor Core 由专门的矩阵数据通路与并行乘累加资源组成，多个线程协作发出指令；这一例子不表示一个 Tensor Core 在一周期内完成 128 FLOPs。矩阵指令可复用操作数，减少逐标量指令调度开销，但要求合适的形状、精度与数据布局。

### 2.3 计算量与并行度

FLOPs 表示运算总量，FLOPS 表示每秒运算能力。对于矩阵乘法：

$$F=2MNK,\qquad T_{\text{compute}}\ge \frac{F}{P}$$

$P$ 是对应精度和计算单元的峰值算力。实际效率可用 $\eta$ 表示，计算时间近似为 $F/(\eta P)$。

Work–Span Model 用总工作量 $W$、关键路径 $S$ 和并行处理器数 $p$ 描述执行下界：

$$T_p\ge\max\left(\frac{W}{p}, S\right)$$

例如 12 个单位任务可以组成四条长度为 3 的独立路径，也可以组成一条长度为 12 的串行路径。两者总工作量相同，但并行能力不同。

### 2.4 Tiling：GPU 如何执行大型矩阵乘法？

#### 2.4.1 Tile 是什么？

Tile 是从大型矩阵中划分出的小块数据或对应的计算区域，不是 GPU 的硬件单元。一个 $8\times8$ 矩阵可以划分成 16 个 $2\times2$ Tile。Tile 可以存在于 HBM、Shared Memory 或 Register 中，具体取决于数据所在的执行阶段。

<div align="center">
  <img src="/blog/gpu-compute-and-communication/18-tile-blocks-animated.svg" alt="Tile 划分与分块 GEMM" width="85%">
</div>

设 $C=AB$，将矩阵分块之后，输出块的计算为：

$$C_{ij}=\sum_k A_{ik}B_{kj}$$

这里的 $A_{ik}$、$B_{kj}$ 和 $C_{ij}$ 是矩阵块，而非标量。例如计算 $C_{23}$，需要 A 的第二块行和 B 的第三块列，将对应的四组 Tile 乘积累加。不同输出 Tile 通常相互独立，因此可以分配给不同 CTA，由多个 SM 并行执行。

#### 2.4.2 多级 Tiling

<div align="center">
  <img src="/blog/gpu-compute-and-communication/19-tile-hierarchy.svg" alt="多级 Tiling" width="70%">
</div>

| 层级 | 示例形状 | 执行资源 |
|---|---|---|
| Global Matrix | 4096×4096 | 整个 GPU |
| CTA Tile | 128×128 | Thread Block / SM |
| Warp Tile | 64×64 | Warp 或 Warp Group |
| MMA Tile | 例如 16×16 输出区域 | Tensor Core 矩阵指令 |
| Thread Fragment | 部分操作数或累加结果 | Register 等 |

形状仅为教学示意，实际指令形状与架构、数据精度和实现有关。CTA Tile 描述输出区域，输入 A、B Tile 则分别为 $B_M\times B_K$ 和 $B_K\times B_N$。一个 CTA 沿 K 维度分批加载数据、执行 MMA、累加，直到整个 K 维度完成。

#### 2.4.3 Tile 的数据流

<div align="center">
  <img src="/blog/gpu-compute-and-communication/20-tile-dataflow.svg" alt="GEMM 存储层级与数据流" width="85%">
</div>

首先从 HBM 读取当前输入块，经由片上缓存或异步搬运进入 Shared Memory；Warp 或 Warp Group 使用这些数据执行 MMA，累加结果保存在 Register 或专用累加存储中。下一轮沿 K 维度载入新数据，继续累加，最后将输出写回。不是所有架构的操作数都必须经过 Register：Hopper 的 WGMMA 可使用 Shared Memory 操作数，Blackwell 还引入 Tensor Memory 等机制。

#### 2.4.4 为什么 Tiling 能减少通信量？

考虑两个 $n\times n$ 方阵，假设每计算一个输出元素都重新读取两组输入，完全没有复用，那么输入元素读取数为 $2n^3$。例如 $n=4$ 时，需要读 128 个元素，而两个输入矩阵一共只有 32 个元素。

使用 $b\times b$ Tile，假设整除、CTA 内充分复用、不考虑 CTA 之间复用。每个输出 Tile 需要 $n/b$ 轮计算，每轮加载 $2b^2$ 个输入元素，共有 $(n/b)^2$ 个输出 Tile。因此：

$$Q_{\mathrm{input}}=\left(\frac nb\right)^2\frac nb\,2b^2=\frac{2n^3}{b}$$

加入输出写回，元素传输总量为：

$$Q=\frac{2n^3}{b}+n^2$$

对于 BF16，字节数为 $2Q$，计算量仍为 $2n^3$。以 $n=4096$ 为例：

| Tile b | 数据搬运模型（GiB） | 算术强度（FLOPs/B） | 输出 Tile 数 |
|---:|---:|---:|---:|
| 16 | 16.031 | 7.98 | 65536 |
| 32 | 8.031 | 15.94 | 16384 |
| 64 | 4.031 | 31.75 | 4096 |
| 128 | 2.031 | 63.02 | 1024 |
| 256 | 1.031 | 124.12 | 256 |

<div align="center">
  <img src="/blog/gpu-compute-and-communication/21-tile-reuse.svg" alt="Tile 大小与读取量" width="70%">
</div>

这些是无跨 CTA 复用的简化加载模型，不是实际 HBM 流量。L2 Cache 命中能够减少 HBM 读取，实际 Tile 布局与有限片上容量也会改变数据量。本章后续 Roofline 使用的输入输出各一次是理想数据量下界，两者不能混淆。

#### 2.4.5 Tile 是否越大越好？

设 CTA Tile 形状为 $(B_M,B_N,B_K)$，BF16 输入的单级缓冲所需 Shared Memory 为：

$$S_{\mathrm{SMEM}}=2B_K(B_M+B_N)$$

若采用双缓冲，需要两倍容量。FP32 输出累加的逻辑存储量为 $4B_MB_N$ Bytes。

| CTA Tile | 单级 Shared Memory | 双缓冲 | FP32 累加逻辑容量 |
|---|---:|---:|---:|
| 32×32×32 | 4 KiB | 8 KiB | 4 KiB |
| 64×64×32 | 8 KiB | 16 KiB | 16 KiB |
| 128×128×32 | 16 KiB | 32 KiB | 64 KiB |
| 128×128×64 | 32 KiB | 64 KiB | 64 KiB |
| 256×256×64 | 64 KiB | 128 KiB | 256 KiB |

较大 Tile 可以减少重复读取，但会增加 CTA 的片上资源需求，减少驻留 CTA 数量，并可能降低整个 GPU 的任务覆盖率。表格不包含对齐、额外寄存器、流水线状态等开销；最后一行的累加容量不意味着该形状可在任意 SM 上实现。

#### 2.4.6 Double Buffering 与通信计算重叠

<div align="center">
  <img src="/blog/gpu-compute-and-communication/22-double-buffer-animated.svg" alt="双缓冲流水线" width="90%">
</div>

如果每轮都先加载再计算，Tensor Core 在加载期间可能等待。Double Buffering 使用两组输入缓冲：计算当前 Tile 时，异步加载下一 Tile；之后交换缓冲区。NVIDIA 的 cp.async、TMA 等机制可辅助实现，具体支持取决于架构。

设加载时间为 $T_L$、计算时间为 $T_C$、共 $q$ 轮：

$$T_{\mathrm{serial}}=q(T_L+T_C)$$

$$T_{\mathrm{pipeline}}=T_L+(q-1)\max(T_L,T_C)+T_C$$

例如加载 3 μs、计算 5 μs，8 轮串行需要 64 μs，理想双缓冲需要 43 μs。实际还受同步、带宽竞争和缓冲容量限制。这也为本章后续 Roofline 中取计算与通信时间的最大值提供直观解释。

### 2.5 矩阵规模如何影响 SM 资源占用

GEMM 通常将输出矩阵分成 Tile，每个 CTA 负责一个输出 Tile，并沿 $K$ 维度循环加载输入 Tile、执行 MMA 和累加。

<div align="center">
  <img src="/blog/gpu-compute-and-communication/06-tiling.svg" alt="GEMM Tiling" width="65%">
</div>

以一个拥有 132 个 SM 的 H100 SXM 为例，假设使用 $128\times 128$ 输出 Tile，每个 CTA 负责一个 Tile，不使用 Split-K 或 persistent 调度，则 CTA 数量为：

$$N_{\text{CTA}}=\lceil M/128\rceil\lceil N/128\rceil$$

<div align="center">
  <img src="/blog/gpu-compute-and-communication/05-sm-scaling.svg" alt="矩阵规模与 SM 覆盖" width="80%">
</div>

| 方阵维度 $M=N=K$ | CTA 数量 | 首轮 SM 覆盖上限 | FLOPs | 理想 BF16 数据量 |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 4 | 4/132 = 3.0% | 33.55 MFLOPs | 384 KiB |
| 1024 | 64 | 64/132 = 48.5% | 2.15 GFLOPs | 6 MiB |
| 4096 | 1024 | 132/132 = 100% | 137.44 GFLOPs | 96 MiB |

如果简化为每 SM 同时运行一个 CTA，三种情况分别需要 1、1、8 轮调度。实际驻留数量、Tile 形状、调度顺序和尾部效应会改变这一结果。

这里要区分三个指标：SM 覆盖率表示有多少 SM 可以分到工作；Occupancy 表示每个 SM 驻留的活跃 Warp 数相对于其上限的比例；Tensor Core 利用率则取决于矩阵指令实际执行情况。三者并不等价。

例如固定 $K=N=4096$，$M$ 从 $1$ 增加到 $1024$，在同一假设下 CTA 数量由 $32$ 增至 $256$。$M=1$ 时还存在 Tile 内有效行不足的问题；实际 Decode Kernel 往往选择更小 Tile、Split-K 或专用 GEMV，而不是机械套用上述方案。仅增大 $K$ 会增加每个 CTA 的工作量，不一定增加 CTA 数量。

#### Tile Shape 与 SM 覆盖率、Occupancy

对固定输出矩阵 $M\times N$，CTA 数为 $\lceil M/B_M\rceil\lceil N/B_N\rceil$，每 CTA 沿 K 维度执行 $\lceil K/B_K\rceil$ 轮迭代。增加 M/N 会增加输出任务，增加 K 则主要增加每个任务的累加深度。

以 H100 的 132 个 SM 和 1024×1024 输出为例，假设每 SM 一次执行一个 CTA：

| 输出 Tile | CTA 数 | 首轮 SM 覆盖上限 | 简化调度轮数 |
|---|---:|---:|---:|
| 32×32 | 1024 | 100% | 8 |
| 64×64 | 256 | 100% | 2 |
| 128×128 | 64 | 48.5% | 1 |
| 256×256 | 16 | 12.1% | 1 |

<div align="center">
  <img src="/blog/gpu-compute-and-communication/23-tile-sm.svg" alt="Tile 与 SM 覆盖" width="80%">
</div>

若 SM 拥有 $R_{SM}$ 个 Register、$S_{SM}$ Bytes Shared Memory、最多 $W_{SM}$ 个 Warp，而每 CTA 分别占用 $R_b,S_b,W_b$，则驻留 CTA 数的上界为：

$$N_{\mathrm{resident}}\le\min\left(\left\lfloor\frac{R_{SM}}{R_b}\right\rfloor,\left\lfloor\frac{S_{SM}}{S_b}\right\rfloor,\left\lfloor\frac{W_{SM}}{W_b}\right\rfloor,N_{\mathrm{CTA,max}}\right)$$

理论 Occupancy 为 $N_{\mathrm{resident}}W_b/W_{SM}$（以可驻留最大 CTA 数计算）。实际还需考虑资源分配粒度与线程数限制。SM Coverage 是有多少 SM 获得任务，Occupancy 是 SM 内驻留 Warp 比例，而 Tensor Core Utilization 是矩阵单元实际执行活动；三个指标并不等价。

方阵边长翻倍，理想输入输出数据量增至 4 倍，数学计算量增至 8 倍，固定输出 Tile 数增至 4 倍，理想算术强度增至 2 倍。大矩阵因此不仅产生更多任务，也可能提高数据复用效率。

例如 H100 的 65536 个 32-bit Register、228 KiB Shared Memory、64 Warp 上限，假设每 CTA 128 线程、每线程 64 Register、双缓冲 64 KiB，则 Register 限制 8 CTA，Shared Memory 限制 3 CTA，Warp 限制 16 CTA；忽略分配粒度等约束，最多 3 CTA，理论 Occupancy 为 12/64=18.75%。如果仅将 Shared Memory 降到 32 KiB，其他资源保持不变，最多 7 CTA，理论 Occupancy 为 28/64=43.75%。实际应使用 occupancy API 或 Nsight Compute 验证。较低 Occupancy 不必然意味着较差的 Tensor Core 吞吐。

### 2.6 通信模型

经典 $\alpha\text{–}\beta$ Model：

$$T_{\text{comm}}=\alpha+\frac{D}{B}$$

$\alpha$ 是启动延迟，$D$ 为数据量，$B$ 为带宽。小消息容易受延迟限制，大消息通常更关注带宽。对于不同层级可分别建模 $T_i=\alpha_i+D_i/B_i$。

### 2.7 Roofline Model

计算与访存充分重叠时，忽略其他开销的理论下界为：

$$T\ge\max\left(\frac{F}{P},\frac{D}{B}\right)$$

算术强度（Arithmetic Intensity）定义为 $I=F/D$，单位 FLOPs/Byte。设备临界点为 $R=P/B$，因此：

$$\mathrm{Performance}\le\min(P,BI)$$

| 情况 | 理论瓶颈 |
| :--- | :--- |
| $I < P/B$ | Memory Bandwidth Bound |
| $I > P/B$ | Compute Bound |
| $I$ 接近 $P/B$ | 两种资源均需关注 |

对 BF16 GEMM，假设输入与输出仅搬运一次、$\beta=0$：

$$D=2(MK+KN+MN),\qquad I=\frac{MNK}{MK+KN+MN}$$

方阵情况下（$M=N=K=n$）有 $I=n/3$；大型 GEMV 的 $I$ 约为 $1$；向量加法仅为 $1/6$。高并行度并不代表高算术强度。

### 2.8 多层级性能模型

普通 Roofline 只分析一个带宽层级。实际可扩展到矩阵计算、向量计算、L2、HBM 和设备互联：

$$T\gtrsim\max\left(\frac{F_m}{P_m},\frac{F_v}{P_v},\frac{D_{\text{L2}}}{B_{\text{L2}}},\frac{D_{\text{HBM}}}{B_{\text{HBM}}},\frac{D_{\text{link}}}{B_{\text{link}}},T_{\text{critical}}\right)$$

这是理想资源约束，不是精确运行时间。真实数据搬运量可能因有限 Cache、Tile 重复加载等超过理想值。显存容量不足则属于 Capacity Bound；Kernel Launch、同步等还可能引入 Latency Bound。

## 3. AI 计算设备的量化分析

### 3.1 硬件规格

采用 H100 SXM、HGX B300 单 GPU，以及完整规格的昇腾 950DT。矩阵算力使用 Dense / Cube 口径，不将稀疏有效算力或 Vector 算力混入。三款设备主要规格均已对照厂商数据表及白皮书 [1–3]。950DT 使用最高 Cube 配置，互联为标称峰值。

| 指标 | H100 | B300 | 950DT |
| :--- | ---: | ---: | ---: |
| TF32 矩阵 TFLOPS | 494.5 | 1100 | 243 |
| BF16 矩阵 TFLOPS | 989.5 | 2250 | 486 |
| FP8 矩阵 TFLOPS | 1979 | 4500 | 973 |
| FP4 矩阵 TFLOPS | — | 14000 | 1946（MXFP4） |
| FP32 通用/Vector TFLOPS | 67 | 75 | 30 |
| 设备内存 GB | 80 | 270 | 96/144 |
| L2 Cache（标称 MB） | 50 | 未在所用数据表确认 | 128 |
| 内存带宽 TB/s | 3.35 | 7.7 | 4 |
| 设备互联 GB/s（双向） | 900 | 1800 | 2016 |
| PCIe GB/s（双向） | 128 | 256 | 128 |

950DT 的 L2 Cache 标称 128 MB；其 L1 Buffer、L0A/L0B/L0C 和 Unified Buffer 是不同于 NVIDIA 的局部存储组织，不能直接对应 SM 的 Shared Memory 或 Register。白皮书表 4-2 给出每 AI Core 的 L1 Buffer 512 KB、L0A/L0B 各 64 KB、L0C 256 KB、Unified Buffer 512 KB。

950DT 的 UB、PCIe 部分端口复用，不能简单相加；互联峰值也不代表任意拓扑下的集合通信有效带宽。B300 的 FP4 Dense 值采用数据表直接列出的数值，而非将 Sparse 值除以二。

### 3.2 算力与内存带宽

<div align="center">
  <img src="/blog/gpu-compute-and-communication/07-roofline-animated.svg" alt="三款设备 BF16 Roofline" width="90%">
</div>

| 设备 | BF16 $P/B$ | FP8 $P/B$ | FP4 $P/B$ | FP32 通用 $P/B$ |
| :--- | ---: | ---: | ---: | ---: |
| H100 | 295.4 | 590.7 | — | 20.0 |
| B300 | 292.2 | 584.4 | 1818.2 | 9.74 |
| 950DT | 121.5 | 243.3 | 486.5 | 7.5 |

单位 FLOPs/Byte。以 BF16 矩阵任务为例，算术强度为 $1$ 时理论上界分别为 $3.35$、$7.7$、$4$ TFLOPS；$I=100$ 时分别为 $335$、$770$、$400$；$I=1000$ 时分别为 $989.5$、$2250$、$486$。

B300 的 BF16 算力和 HBM 带宽相对 H100 均约提升 2.3 倍，资源配比基本不变，但容量增长约 3.38 倍。950DT 相对自身算力具有更充足的内存和设备互联带宽，低算术强度任务在理想模型中有机会受益。这不是实际性能排名。

另一个值得关注的指标是矩阵算力相对于通用 FP32 算力的比例。H100、B300、950DT 分别约为 14.77、30.00、16.20。B300 的 BF16 矩阵算力较 H100 增加约 127%，通用 FP32 算力仅增加约 12%。这反映峰值资源配置的差异，并不意味着两类指令在实际任务上的速度比就是 30:1。Optimizer、Norm 等非矩阵运算必须使用对应执行资源的性能模型。

### 3.3 互联与容量指标

用双向标称互联的一半作为理想单向带宽进行资源配比估计：

| 设备 | BF16 $P$ / 单向 Link（FLOPs/B） | HBM / 单向 Link | 满容量扫描时间 $C/B$ |
| :--- | ---: | ---: | ---: |
| H100 | 2199 | 7.44 | 23.9 ms |
| B300 | 2500 | 8.56 | 35.1 ms |
| 950DT | 482 | 3.97 | 36.0 ms（144 GB） |

较低的 $P/\text{Link}$ 表示互联相对于本地算力更加充足。$C/B$ 是理想扫描整个内存的时间，并不是一次访存延迟。

### 3.4 稀疏算力如何计算

<div align="center">
  <img src="/blog/gpu-compute-and-communication/08-sparsity.svg" alt="2:4 结构化稀疏" width="65%">
</div>

NVIDIA 支持特定的 2:4 结构化稀疏矩阵运算。满足布局要求时，每四个元素只需保留两个非零值及位置元数据。原始 Dense 工作量 $2MNK$ 对应约一半非零乘累加；若硬件在相同时间内完成两倍等价 Dense 工作量，则有效 Sparse FLOPS 可达到 Dense 的两倍。

H100 BF16 的 1979 TFLOPS 和 B300 BF16 的 4500 TFLOPS 都是稀疏口径；对应 Dense 算力为 989.5 和 2250 TFLOPS。MoE 的稀疏激活、随机参数稀疏和 Delta 稀疏并不自动满足 2:4 约束，不能直接套用此加速倍数。

例如对已经稀疏化的向量 $[0,2,0,4]$ 与 $[5,6,7,8]$ 做点积，结果为 $2\times6+4\times8=44$。按照稠密形式需要四次乘累加，稀疏形式只需要两次非零乘累加，若硬件能以相同时间处理两倍等价稠密工作量，标称有效算力便翻倍。注意稀疏化会改变原始权重与计算结果，必须考虑精度影响；元数据、带宽和其他算子也会限制端到端加速。

### 3.5 为什么 FP8、FP4 越来越重要

<div align="center">
  <img src="/blog/gpu-compute-and-communication/09-precision.svg" alt="浮点格式" width="65%">
</div>

| 精度 | 原始每参数字节数 | 30B 参数权重大小 |
| :--- | ---: | ---: |
| FP32 | 4 | 120 GB |
| BF16 | 2 | 60 GB |
| FP8 | 1 | 30 GB |
| FP4 | 0.5 | 15 GB |

低精度减少数据搬运 $D$，也可以通过硬件支持提高 $P$。对于 Memory Bound 和 Compute Bound 任务均有潜在收益。但低精度格式需要处理动态范围、量化误差、Scale、累加精度；FP4 的实际存储量还包含元数据。FP8 E4M3/E5M2、MXFP4、NVFP4、HiF8 不可简单视为数值格式等价。训练也常保留更高精度的累加和优化器状态。

例如 4096×4096 方阵 GEMM，假定输入输出使用相同位宽且只传输一次，数学工作量保持 137.44 GFLOPs：

| 精度 | 理想数据量 | 理想算术强度（FLOPs/B） |
|---|---:|---:|
| FP32 | 192 MiB | 682.7 |
| BF16 | 96 MiB | 1365.3 |
| FP8 | 48 MiB | 2730.7 |
| FP4 | 24 MiB | 5461.3 |

低精度既会提高任务算术强度 $I=F/D$，也可能提高硬件峰值 $P$，所以必须重新计算两者而非直接套用 BF16 Roofline。实际低精度 GEMM 常采用 FP32 累加、BF16 输出，并需要 Scale；Weight-only 量化也不一定调用 FP4 Tensor Core。这些数据是理想对照，不代表实际存储格式或吞吐。

## 4. LLM 计算任务分析

### 4.1 Prompt 进入模型后的流程

<div align="center">
  <img src="/blog/gpu-compute-and-communication/10-prefill-decode-animated.svg" alt="Prefill 与 Decode" width="100%">
</div>

Prefill 的所有输入 Token 已知，可以在每层并行计算，建立 KV Cache，并预测第一个输出 Token。普通自回归 Decode 每步只能为单条序列处理一个新 Token，后续输入依赖前一步输出。

<div align="center">
  <img src="/blog/gpu-compute-and-communication/11-transformer.svg" alt="Transformer Layer" width="70%">
</div>

| 算子 | 计算形式 | 典型资源 |
| :--- | :--- | :--- |
| QKV / Output Projection | GEMM 或 GEMV | Tensor Core / HBM |
| Attention | 矩阵乘法、Softmax | Tensor Core / HBM / Reduction |
| FFN | GEMM / GEMV、Activation | Tensor Core / HBM |
| RMSNorm、Residual | Reduction、逐元素 | CUDA Core / HBM |

### 4.2 Prefill 与 Decode 的量化分析

对一个隐藏维度为 $d$ 的方形 Linear Layer，输入为 $M$ 个 Token：

$$Y=XW,\qquad F=2Md^2,\qquad D=2(d^2+2Md),\qquad I=\frac{Md}{d+2M}$$

取 $d=4096$，BF16：

| 指标 | Prefill ($M=1024$) | 单请求 Decode ($M=1$) |
| :--- | ---: | ---: |
| 权重 | 32 MiB | 32 MiB |
| 理想总数据量 | 48 MiB | 32.016 MiB |
| FLOPs | 34.36 GFLOPs | 33.55 MFLOPs |
| 算术强度 $I$ | 682.67 | 1.00 |

计算量相差 1024 倍，但理想数据量只相差 1.5 倍。这是 Prefill 通常偏 Compute Bound、小 Batch Decode 通常偏 Memory Bound 的核心原因。

| 设备 | Prefill 计算 ($\mu\text{s}$) | Prefill 访存 ($\mu\text{s}$) | Decode 计算 ($\mu\text{s}$) | Decode 访存 ($\mu\text{s}$) |
| :--- | ---: | ---: | ---: | ---: |
| H100 | 34.72 | 15.02 | 0.034 | 10.02 |
| B300 | 15.27 | 6.54 | 0.015 | 4.36 |
| 950DT | 70.70 | 12.58 | 0.069 | 8.39 |

所有时间仅为单个 Linear Layer 的理论估算（按 $1\text{ MiB}=2^{20}\text{ B}$、$1\text{ TB/s}=10^{12}\text{ B/s}$ 换算），不是实测，不含 KV、Launch、通信和效率损失。

Continuous Batching 可将多个请求的 Decode Token 合并为 GEMM，提高权重复用率。令 $R=P/B$，则理论转折点：

$$M^*=\frac{Rd}{d-2R},\qquad d>2R$$

对应 H100、B300、950DT 的最小整数 Batch 分别为 346、341、130。这不是整个 LLM 的临界 Batch。

#### 从 Tiling 理解 Prefill 与 Decode

<div align="center">
  <img src="/blog/gpu-compute-and-communication/24-prefill-tiles.svg" alt="Prefill 与 Decode 的 Tile 覆盖" width="80%">
</div>

固定 $N=K=4096$，输出 Tile 为 128×128，Prefill（$M=1024$）有 256 CTA，H100 首轮可覆盖全部 SM；单请求 Decode（$M=1$）仅有 32 CTA，覆盖上限 24.2%，每个 Tile 只有一行有效输出。因此差异不仅是权重复用，也包括 SM 任务覆盖和 Tile 内有效计算比例。

真实 Decode 会采用更小的 M Tile、专用 GEMV、Split-K 等策略。Split-K 将 K 维度分为 $S_K$ 份，多个 CTA 计算同一输出 Tile 的部分和，最后归约：

$$C_{ij}=\sum_{s=1}^{S_K}C_{ij}^{(s)}$$

<div align="center">
  <img src="/blog/gpu-compute-and-communication/25-split-k.svg" alt="Split-K" width="70%">
</div>

| Split-K Factor | CTA 数 | H100 SM 覆盖上限 |
|---:|---:|---:|
| 1 | 32 | 24.2% |
| 2 | 64 | 48.5% |
| 4 | 128 | 97.0% |
| 8 | 256 | 100% |

Split-K 增加并行任务，但引入部分结果的存储、归约和同步。它本质上以额外数据移动和计算换取并行度，不能保证越大越好。

### 4.3 Attention 和 KV Cache

$$O=\mathrm{Softmax}\left(\frac{QK^\top}{\sqrt{d_h}}\right)V$$

Prefill 对 $N$ 个 Query 进行因果注意力计算，复杂度约 $O(N^2 d)$；Decode 单步对一个新 Query 访问 $N$ 个历史位置，复杂度约 $O(Nd)$。KV Cache 避免重新计算历史 K/V，但仍需读取它们。

KV Cache 理想容量：

$$D_{\text{KV}}=2BLNH_{\text{KV}}d_h s$$

$B$ 是 Batch，$L$ 为层数，$N$ 为上下文长度，$H_{\text{KV}}$ 为 KV Head 数，$d_h$ 为 Head Dimension，$s$ 为每元素字节数。48 层、4 KV Head、128 Head Dimension、BF16 的例子：

| 上下文 | 单请求 | 32 请求 |
| ---: | ---: | ---: |
| 1024 | 96 MiB | 3 GiB |
| 4096 | 384 MiB | 12 GiB |
| 8192 | 768 MiB | 24 GiB |
| 32768 | 3 GiB | 96 GiB |

权重量化减少权重读取，GQA、MLA、KV Cache Quantization 等可减少 KV 数据量，FlashAttention 通过片上复用减少 Attention I/O。

对于标准多头注意力中的单个 Query Head，Decode 需要计算 QK 点积和加权 V 两部分，忽略 Softmax 等额外操作，约为 $4Nd_h$ FLOPs；BF16 的 K/V 读取约为 $4Nd_h$ Bytes，算术强度约为 1 FLOP/Byte。GQA 允许多个 Query Head 共享 K/V，若 Kernel 充分复用数据，则可以提高这一强度。长上下文、高并发时 KV 读取可能超过权重读取成为主要瓶颈。

### 4.4 Forward 与 Backward

<div align="center">
  <img src="/blog/gpu-compute-and-communication/12-training.svg" alt="训练前向与反向传播" width="70%">
</div>

训练时 Prompt 与 Response 通常都已知，因此 Teacher Forcing 可以并行处理 Token。Forward 类似 Prefill，但需要保存部分 Activation 供 Backward 使用。Activation Checkpointing 用重计算换取容量。

对于 Linear Layer $Y=XW$，设 $G=\partial\mathcal{L}/\partial Y$：

$$dX=GW^\top,\qquad dW=X^\top G$$

| 阶段 | 理想计算量（方形 Linear） |
| :--- | ---: |
| Forward | $2Md^2$ |
| Backward $dX$ | $2Md^2$ |
| Backward $dW$ | $2Md^2$ |
| 合计 | $6Md^2$ |

Dense 全参数训练常用近似 $F\approx 6P_{\text{model}}T$，其中 $P_{\text{model}}$ 是参与主要矩阵计算的参数量，$T$ 是训练 Token 总量。不含额外 Attention、重计算、Optimizer 和通信。大型 GEMM 通常偏 Compute Bound，分布式 Backward 还可能受梯度同步限制。

仍取 $M=1024,d=4096$，每次 GEMM 为 34.36 GFLOPs，前向与两个反向 GEMM 合计 103.08 GFLOPs。用第三章 BF16 峰值估算：

| 设备 | Forward（μs） | Backward（μs） | 合计（μs） |
|---|---:|---:|---:|
| H100 | 34.72 | 69.45 | 104.17 |
| B300 | 15.27 | 30.54 | 45.81 |
| 950DT | 70.70 | 141.40 | 212.10 |

这只是计算时间下界；激活读写、梯度累积、重计算和设备通信都可能增加实际耗时。对于 DP，梯度同步通常发生在 Backward 期间，能否与计算重叠取决于梯度就绪顺序、通信算法和带宽。

### 4.5 Optimizer

<div align="center">
  <img src="/blog/gpu-compute-and-communication/13-optimizer.svg" alt="AdamW 数据流" width="65%">
</div>

AdamW 的更新主要是逐元素运算：

$$m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t$$

$$v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2$$

$$W_{t+1}=(1-\eta\lambda)W_t-\eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$$

一种典型混合精度实现的静态状态：BF16 权重 2B、BF16 梯度 2B、FP32 Master Weight 4B、FP32 一阶矩和二阶矩各 4B，共 16B/参数。30B 参数需约 480 GB，不含 Activation。

融合更新每参数理想读取 14B（梯度、Master Weight、$m$、$v$），写入 14B（Master Weight、$m$、$v$、BF16 权重）。假设约 30 次基础运算，则 $I\approx 1.07$ FLOPs/Byte，远低于三款设备的 FP32 通用 Roofline 临界点。Optimizer 通常偏 Memory Bandwidth Bound，也受到容量限制；特殊函数和额外 Pass 会改变实际性能。

进一步估算 30B 参数的全量 AdamW 更新：每参数 28 Bytes，总数据搬运为 840 GB。假设 8 卡均匀分片，每卡 105 GB 读写流量；每卡静态训练状态为 60 GB，能否实际运行还取决于 Activation 与其他缓冲区。

| 设备 | 理想单卡 HBM 搬运时间 |
|---|---:|
| H100 | 31.34 ms |
| B300 | 13.64 ms |
| 950DT | 26.25 ms |

<div align="center">
  <img src="/blog/gpu-compute-and-communication/26-optimizer-bandwidth.svg" alt="Optimizer 理论访存时间" width="70%">
</div>

这里使用十进制 GB 和 TB/s。注意 105 GB 是一次更新的累计读写流量，不是需要同时存放的显存容量。

### 4.6 MoE 的计算与通信

<div align="center">
  <img src="/blog/gpu-compute-and-communication/14-moe.svg" alt="MoE 执行" width="80%">
</div>

若 $E$ 个 Expert，每 Token 激活 $K$ 个 Expert，共 $M$ 个 Token，均匀路由时每 Expert 平均处理 $M_e=MK/E$。128 Expert、Top-8 时 $M_e=M/16$：全局 32、128、1024、4096 Token 分别对应平均 2、8、64、256 Token/Expert。

因此全局 Batch 大并不保证局部 GEMM 大。Expert Parallelism 还会引入 Dispatch 和 Combine 的 All-to-All。若远程路由比例 $r$、Activation 维度 $d$、元素字节数 $s$，前向全局通信有效载荷约为 $2MKdsr$；估计关键路径应使用最拥挤设备的通信量与有效带宽，而非直接用全局量除以单卡带宽。

另一个重要指标是同一批 Token 会访问多少个不同 Expert。假设每个 Token 独立、均匀地选择 K 个不同 Expert，任意一个 Expert 没被某 Token 选择的概率为 $1-K/E$，因此：

$$\mathbb E[E_{\mathrm{active}}]=E\left[1-\left(1-\frac KE\right)^M\right]$$

| Token 数 | 访问 Expert 数期望（128 Expert / Top-8） |
|---:|---:|
| 1 | 8.00 |
| 4 | 29.12 |
| 8 | 51.62 |
| 16 | 82.42 |
| 32 | 111.77 |
| 64 | 125.94 |
| 128 | 127.97 |

<div align="center">
  <img src="/blog/gpu-compute-and-communication/27-moe-experts.svg" alt="MoE Expert 覆盖" width="70%">
</div>

64 个 Token 已可能覆盖几乎所有 Expert，因此 Active Parameters 描述每 Token 的计算量，却不能直接代表整批任务需要读取的不同权重规模。实际路由可能高度相关或不均匀，以上仅为均匀独立模型。

### 4.7 RL 后训练

<div align="center">
  <img src="/blog/gpu-compute-and-communication/15-rl.svg" alt="RL 后训练流程" width="70%">
</div>

| 阶段 | 典型瓶颈 |
| :--- | :--- |
| Rollout Prefill | Compute，MoE 时可能兼有 Bandwidth |
| Rollout Decode | HBM Bandwidth / Latency |
| Reward Model / Reference Logprob | Forward，通常 Compute |
| RLVR Verification | CPU / 外部验证器，依实现而定 |
| Advantage | Reduction / Bandwidth / Latency |
| Policy Forward | Compute / Activation Capacity |
| Policy Backward | Compute / Interconnect |
| Optimizer | Bandwidth / Capacity |
| Weight Sync | Interconnect |

RL 后训练是多种资源需求不同的任务组合，为训推共置提供资源互补的可能性，但仍会竞争 SM、HBM、Cache 和显存容量。

### 4.8 总结

| 任务 | 优先优化方向 |
| :--- | :--- |
| Prefill | 低精度 GEMM、FlashAttention |
| Decode | Quantization、Continuous Batching、KV 优化 |
| Forward | Mixed Precision、Activation Checkpointing |
| Backward | GEMM 效率、通信计算重叠 |
| Optimizer | Fused Optimizer、ZeRO、Offload |
| MoE | Grouped GEMM、Expert Parallelism、Load Balancing |
| Weight Sync | 减少权重传输、增量更新 |

最终需要关注的是计算量、数据移动量、并行度、数据复用与关键路径。瓶颈必须结合具体任务形状和 Profiling 判断。

---

## 附录 A. CUDA Graph

CPU 通常通过 CUDA Runtime 异步提交 Kernel。当 GPU 执行小型 Kernel 的速度快于 CPU 提交速度时，GPU 队列可能出现空隙。CUDA Graph 将一组 GPU 操作和依赖关系预先组织并实例化，之后通过 Graph Replay 减少重复提交开销。

<div align="center">
  <img src="/blog/gpu-compute-and-communication/16-cuda-graph-animated.svg" alt="CUDA Graph" width="90%">
</div>

普通提交成本可粗略写为 $n\alpha_{\text{launch}}$，Graph 提交更接近一次 Graph Launch，但内部执行仍有调度成本，CPU 提交和 GPU 执行也可以重叠。Graph 不会直接提高峰值算力或 HBM 带宽，也不会自动减少 Kernel 数量。动态形状、地址稳定性和可捕获操作需要专门处理。

| 技术 | 核心作用 |
| :--- | :--- |
| CUDA Graph | 减少 Host 提交与调度开销 |
| Kernel Fusion | 减少 Kernel 数量及中间数据搬运 |
| Tiling | 提高片上数据复用 |
| Quantization | 减少数据量并利用低精度算力 |
| Async Copy | 重叠数据移动与计算 |

### 为什么 Decode 特别需要 CUDA Graph？

普通 Kernel Launch 由 CPU 异步提交，并不要求等待上一个 Kernel 完成。若 GPU 消费执行队列的速度比 Host 提交更快，就会出现空隙。Prefill 的大型 GEMM 可以用较长的执行时间隐藏提交开销，而 Decode 中大量短 Kernel 更容易暴露此类开销。

| 示例 Kernel | 执行时间 | 假设 Host 提交时间 | 提交/执行比例 |
|---|---:|---:|---:|
| 大型 GEMM | 100 μs | 3 μs | 3% |
| 小型 GEMM | 10 μs | 3 μs | 30% |
| 逐元素算子 | 2 μs | 3 μs | 150% |

数值为教学示例，不是实测，也不能直接将每次提交时间与 GPU 时间相加。CUDA Graph 将可捕获操作及依赖关系预先组织、实例化，之后 Replay；输入可以在稳定缓冲区中更新，动态形状通常通过分桶、padding 或多个 Graph 等方式适配。Graph 不改变数学工作量，Kernel Fusion 则可能同时减少中间结果读写和 Kernel 数量。

## 附录 B. 性能分析与参考资料

Nsight Compute 可用于观察 Tensor Core 活动、DRAM Throughput、L2 Hit Rate、Occupancy；Nsight Systems 可观察 Kernel Launch Gap、NCCL 和 CPU/GPU 时间线；DCGM 可辅助监控设备资源。昇腾可使用 CANN `msprof`。单项指标不能独立证明瓶颈，应结合执行时间和算子形状。

### 参考资料

1. [NVIDIA H100 官方规格](https://www.nvidia.com/en-us/data-center/h100/) — H100 SXM，带星号矩阵规格为稀疏口径。
2. [NVIDIA Blackwell Ultra Datasheet](https://resources.nvidia.com/en-us-gpu-resources/blackwell-ultra-datasheet?xs=443990) — HGX B300 单设备，FP4 分别给出 sparse/dense。
3. [昇腾 950 NPU 架构白皮书](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf) — 表 3-1，950DT 完整规格的 Cube、Vector 与互联。
4. [GPU Performance Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/)
5. [Matrix Multiplication Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/)
6. [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
7. [Roofline Model](https://doi.org/10.1145/1498765.1498785)
8. [Red-Blue Pebble Game](https://doi.org/10.1145/800076.802486)
9. [FlashAttention](https://arxiv.org/abs/2205.14135)
10. [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
11. [NVIDIA Hopper Architecture](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) — H100 SXM 132 SM。


12. [NVIDIA Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) — SM 资源与 occupancy。
13. [Luo et al., Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis](https://arxiv.org/html/2501.12084v1) — Table II、III、V，H800 PCIe 实验。
14. [NVIDIA GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/) — 内存注册、PCIe 拓扑与限制。

后续理论方向：Hockney α–β、Work–Span、Hierarchical Roofline、I/O Complexity、Blocking/Tiling、Pipeline、Queueing。
