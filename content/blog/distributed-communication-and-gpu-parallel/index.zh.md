---
title: "分布式通信与 GPU 并行计算"
date: 2026-12-10
description: "从分布式通信基础到 LLM 并行策略的系统讲解"
tags:
  - Distributed Systems
  - GPU Parallel
  - LLM
image:
  preview_only: true
---

在深入了解目前主流的大模型并行技术（TP、DP、PP、EP 等）之前，我们不妨从 Infra 领域的基础学科——并行计算与高性能计算出发，先理解分布式通信，再进一步探讨 GPU 并行，以获得更加系统、深入的理解。

否则，当我们接触 All-to-All、AllReduce 等通信概念时，容易因缺乏相关背景而感到困惑。

## 0. 集合通信

与我们在计算机网络中所学的、以 `Send` / `Receive` 为基础的 **点对点通信（Point-to-Point Communication）** 不同，**集合通信（Collective Communication）** 是一类面向多处理器协同计算，用于完成全局数据交换或归约计算的通信操作，隶属于并行计算与高性能计算的学科体系。

![集合通信的学科脉络](集合通信-学科脉络.svg)

该领域的经典标准为 **MPI（Message Passing Interface，消息传递接口）**。广为人知的 `Open MPI` 是该标准的开源实现，而 NVIDIA 的 `NCCL` 集合通信库则针对 GPU 及其互连网络进行了优化，其通信原语与 `MPI` 具有相似的语义。

以下是常见的 MPI 通信原语，以及它们在大模型并行计算中的典型应用。

| 通信原语 | MPI 接口 | 含义 | 涉及的并行策略 |
| :--- | :--- | :--- | :--- |
| Broadcast | `MPI_Bcast` | 将一个节点的数据广播至所有节点 | DP、TP |
| Gather | `MPI_Gather` | 将各节点的数据收集至指定节点 | 辅助操作 |
| Scatter | `MPI_Scatter` | 将数据分片并分发至各节点 | 辅助操作 |
| Reduce | `MPI_Reduce` | 对各节点的数据进行归约，结果保留在指定节点 | 辅助操作 |
| **AllReduce** | `MPI_Allreduce` | 全局归约，每个节点均获得完整结果 | DP、TP |
| **AllGather** | `MPI_Allgather` | 全局收集，每个节点均获得完整数据 | TP、CP、FSDP |
| **All-to-All** | `MPI_Alltoall` | 各节点向不同节点交换不同的数据分片 | EP、CP |
| **ReduceScatter** | `MPI_Reduce_scatter` | 全局归约，并将结果分片至各节点 | DP、TP、FSDP |
| Barrier | `MPI_Barrier` | 等待所有节点到达同步点 | 通用同步操作 |
| Send / Receive | `MPI_Send` / `MPI_Recv` | 两个节点之间的点对点数据传输 | PP、CP |

其中，`Send` / `Receive` 属于点对点通信，其余为集合通信。

值得注意的是，`MPI` 仅定义通信行为，并不限制其具体实现方式。在不同规模的并行计算及硬件互连条件下，可以选择不同的通信算法，以优化集合通信的性能。

![不同集合通信算法的逻辑拓扑](网络拓扑.svg)

接下来，我们将针对主流大模型并行策略中涉及的四种核心集合通信原语进行进一步分析。

## 0.1 集合通信的线性代数抽象

为了方便理解这四种通信原语在矩阵计算中发挥的作用，我们采用统一的线性代数视角：将 $N$ 张 GPU 上持有的数据抽象为一个矩阵的 $N$ 行（第 $i$ 行对应 GPU $i$ 的数据），矩阵中的元素可以代表标量，也可以代表形状一致的数据块。

记全 1 列向量为 $\mathbf{1}$，全 1 矩阵为 $J=\mathbf{1}\mathbf{1}^\top$。以下归约操作均以求和（SUM）为例。

| 通信原语 | 线性代数公式（行 = GPU） | 形状变化 | 数学性质 | 典型并行场景 |
| :--- | :--- | :--- | :--- | :--- |
| **`AllGather`** | $v \mapsto \mathbf{1}v^\top$ | $N \times 1 \to N \times N$ | 数据复制与扩张，无损 | FSDP / ZeRO-3、TP+SP、CP |
| **`ReduceScatter`** | $X \mapsto X^\top\mathbf{1}$ | $N \times N \to N \times 1$ | 按列求和，结果分片 | ZeRO-2/3、FSDP、TP+SP |
| **`AllReduce`** | $X \mapsto JX$ | $N \times N \to N \times N$ | 归约与复制，不可逆 | DDP、TP（行切分） |
| **`All-to-All`** | $X \mapsto X^\top$ | $N \times N \to N \times N$ | 转置算子，保秩、自逆 | MoE（EP）、Ulysses、3D FFT |

在张量并行（TP）的分布式矩阵乘法 $Y=XW$ 中，两种权重切分方式会自然对应到上述原语：

- **列切分权重（Column-Parallel）**：

  $$X\begin{bmatrix}W_0&W_1\end{bmatrix}=\begin{bmatrix}XW_0&XW_1\end{bmatrix}$$

  各 GPU 独立计算部分输出，若需要拼成完整输出，则使用 **`AllGather`**。

- **行切分权重（Row-Parallel）**：

  $$\begin{bmatrix}X_0&X_1\end{bmatrix}\begin{bmatrix}W_0\\W_1\end{bmatrix}=X_0W_0+X_1W_1$$

  各 GPU 独立计算部分和，汇总完整结果需要 **`AllReduce`**；若后续计算采用序列切分，则可以使用 **`ReduceScatter`**。

---

### 0.1.1 AllGather

![AllGather 动画示意](allgather.svg)

```text
通信前：                  通信后：
卡0: [A]                 卡0: [A, B, C, D]
卡1: [B]      ═══▶      卡1: [A, B, C, D]
卡2: [C]                 卡2: [A, B, C, D]
卡3: [D]                 卡3: [A, B, C, D]
```

- **线性代数视角（数据汇总与扩张）**：

  通信前每张卡持有一块数据，合起来是一个列向量 $v$；通信后通过外积 $\mathbf{1}v^\top$ 将完整数据复制到每一行。

  $$v=\begin{bmatrix}A\\B\\C\\D\end{bmatrix}\xrightarrow{\text{AllGather}}\mathbf{1}v^\top=\begin{bmatrix}A&B&C&D\\A&B&C&D\\A&B&C&D\\A&B&C&D\end{bmatrix}$$

  在标量矩阵的抽象下，结果矩阵的秩至多为 1，但原始数据没有丢失，任意一行都包含完整数据。

- **科学计算应用场景**
  - **N 体问题（天体物理 / 分子动力学）**：比如模拟银河系中 100 万颗恒星，每台机器只负责计算其中 1/4 恒星的运动，但在直接计算万有引力时，每颗恒星都需要考虑系统内其他恒星的位置，因此可以通过 `AllGather` 收集完整的坐标信息。
  - **分布式矩阵乘法**：当各节点持有不同的矩阵分片，而后续计算需要完整矩阵时，可以通过 `AllGather` 汇总数据。

- **LLM 并行策略应用**
  - **FSDP / ZeRO-3**：平时每张卡只存 $1/N$ 的模型参数；计算某一层时，临时通过 `AllGather` 拼出该层完整权重，计算结束后可重新释放其他参数分片。
  - **TP + SP（序列并行）**：LayerNorm 等算子按序列各自处理一段数据，进入 Attention / MLP 的张量并行矩阵乘法之前，通过 `AllGather` 拼回完整的序列数据。

---

### 0.1.2 ReduceScatter

![ReduceScatter 动画示意](reducescatter.svg)

```text
通信前（局部计算结果）：         通信后（归约求和 + 分片）：
卡0: [A0, A1, A2, A3]          卡0: [A0+B0+C0+D0]
卡1: [B0, B1, B2, B3]   ═══▶  卡1: [A1+B1+C1+D1]
卡2: [C0, C1, C2, C3]          卡2: [A2+B2+C2+D2]
卡3: [D0, D1, D2, D3]          卡3: [A3+B3+C3+D3]
```

- **线性代数视角（按列求和与分片）**：

  对矩阵 $X$ 的每一列分别求和，记 $\Sigma_j=A_j+B_j+C_j+D_j$，再将第 $j$ 列的归约结果分配给 GPU $j$，使数据布局从 $4\times4$ 变为 $4\times1$。

  $$X=\begin{bmatrix}A_0&A_1&A_2&A_3\\B_0&B_1&B_2&B_3\\C_0&C_1&C_2&C_3\\D_0&D_1&D_2&D_3\end{bmatrix}\xrightarrow{\text{ReduceScatter}}X^\top\mathbf{1}=\begin{bmatrix}\Sigma_0\\\Sigma_1\\\Sigma_2\\\Sigma_3\end{bmatrix}$$

- **科学计算应用场景**
  - **分布式矩阵-向量乘法**：各节点计算出了对全局结果的部分贡献，需要将这些贡献求和。但每台机器后续只需要负责其中一段结果，因此可以通过 `ReduceScatter` 直接完成归约与分片。

- **LLM 并行策略应用**
  - **ZeRO-2 / ZeRO-3 / FSDP**：各卡计算局部梯度，但优化器状态是分片存储的，每张卡只负责更新 $1/N$ 的参数。通过 `ReduceScatter` 对梯度求和并分片，每张卡只保留自己需要更新的梯度。
  - **TP + SP（序列并行）**：TP 行切分矩阵乘法完成后，需要把各卡的部分和加起来，但紧接着的 LayerNorm 可以按序列独立计算，因此可以直接使用 `ReduceScatter`，同时完成求和与序列切分。

---

### 0.1.3 AllReduce

![AllReduce 动画示意](allreduce.svg)

```text
通信前（局部计算结果）：         通信后（完整归约结果）：
卡0: [A0, A1, A2, A3]          卡0: [Σ0, Σ1, Σ2, Σ3]
卡1: [B0, B1, B2, B3]   ═══▶  卡1: [Σ0, Σ1, Σ2, Σ3]
卡2: [C0, C1, C2, C3]          卡2: [Σ0, Σ1, Σ2, Σ3]
卡3: [D0, D1, D2, D3]          卡3: [Σ0, Σ1, Σ2, Σ3]

其中 Σj = Aj + Bj + Cj + Dj
```

- **线性代数视角（全局归约与复制）**：

  左乘全 1 矩阵 $J=\mathbf{1}\mathbf{1}^\top$，相当于对每一列求和，并将结果复制到每一行。

  $$X=\begin{bmatrix}A_0&A_1&A_2&A_3\\B_0&B_1&B_2&B_3\\C_0&C_1&C_2&C_3\\D_0&D_1&D_2&D_3\end{bmatrix}\xrightarrow{\text{AllReduce}}JX=\begin{bmatrix}\Sigma_0&\Sigma_1&\Sigma_2&\Sigma_3\\\Sigma_0&\Sigma_1&\Sigma_2&\Sigma_3\\\Sigma_0&\Sigma_1&\Sigma_2&\Sigma_3\\\Sigma_0&\Sigma_1&\Sigma_2&\Sigma_3\end{bmatrix}$$

  若在求和的基础上再除以 GPU 数量 $N$，则 $\frac{1}{N}J$ 是一个正交投影矩阵，满足：

  $$\left(\frac{1}{N}J\right)^2=\frac{1}{N}J$$

  这可以理解为将各 GPU 不同的数据映射到一个拥有相同数据的共识状态。

- **AllReduce 的数学分解**：

  从前面两种通信原语的定义中，可以很自然地推导出 AllReduce 与 ReduceScatter、AllGather 之间的关系：

  $$\underbrace{JX}_{\text{AllReduce}}=\underbrace{\mathbf{1}}_{\text{复制}}\underbrace{(\mathbf{1}^\top X)}_{\text{归约}}=\mathbf{1}(X^\top\mathbf{1})^\top$$

  即：

  $$\boxed{\text{AllReduce}=\text{AllGather}\circ\text{ReduceScatter}}$$

  先通过 `ReduceScatter` 完成归约并分片，再通过 `AllGather` 将各分片汇总到所有 GPU，即可实现 AllReduce。

- **AllReduce 的底层实现**：

  动图中间的 `Σ` 是一个逻辑抽象。实际集群通常不会把所有数据都发给某一台中心服务器求和，而是由各张 GPU 共同完成通信与归约。

  - **Ring AllReduce**：将 $N$ 张 GPU 逻辑上首尾相连，数据切成 $N$ 份，各 GPU 在传输过程中完成局部累加。

    以第 0 块数据（`A0, B0, C0, D0`）为例：

    ```text
        ┌──────────┐        发 A0        ┌──────────┐
        │  GPU 0   │ ─────────────────▶ │  GPU 1   │
        └──────────┘                     └──────────┘
             ▲                                │
             │                                │ 发 A0+b0
             │                                ▼
        ┌──────────┐    发 A0+b0+C0      ┌──────────┐
        │  GPU 3   │ ◀───────────────── │  GPU 2   │
        └──────────┘                     └──────────┘

        GPU 3 最终得到 Σ0 = A0+b0+C0+D0
    ```

    - **阶段 ①（`ReduceScatter`）**：$N$ 个数据块同时在环上错开传输、逐步累加，经过 $N-1$ 轮通信，每张 GPU 获得一个完整的归约结果分片。
    - **阶段 ②（`AllGather`）**：各 GPU 将自己持有的结果分片沿环继续传输，经过 $N-1$ 轮通信，每张 GPU 获得完整结果。

    这种方式避免了集中式归约形成的通信热点，在大数据量传输时具有较高的带宽利用率。

  - **Tree AllReduce**：通过树形结构，由各 GPU 逐级向上归约，再逐级向下广播。

    ```text
          ① 上行归约（Reduce）         ② 下行广播（Broadcast）

                GPU 0                        GPU 0
               ↗     ↖                      ↙     ↘
           GPU 1     GPU 2              GPU 1     GPU 2
           ↗  ↖      ↗  ↖               ↙  ↘      ↙  ↘
         GPU3 GPU4 GPU5 GPU6           GPU3 GPU4 GPU5 GPU6
    ```

    相较于 Ring，Tree 可以减少通信轮数，通常适用于对通信延迟较为敏感的场景。NCCL 中也采用了双二叉树（Double Binary Tree）等优化方案。

- **LLM 并行策略应用**
  - **DP（数据并行）**：对各 GPU 独立计算的梯度进行全局归约，使各 GPU 使用相同的梯度更新模型。
  - **TP（张量并行）**：对行切分矩阵乘法产生的局部计算结果进行求和，使各 GPU 获得完整输出。

---

### 0.1.4 All-to-All

![All-to-All 动画示意](alltoall.svg)

```text
通信前（按行/发送方切分）：       通信后（按列/接收方切分）：
卡0: [A0, A1, A2, A3]          卡0: [A0, B0, C0, D0]
卡1: [B0, B1, B2, B3]   ═══▶  卡1: [A1, B1, C1, D1]
卡2: [C0, C1, C2, C3]          卡2: [A2, B2, C2, D2]
卡3: [D0, D1, D2, D3]          卡3: [A3, B3, C3, D3]
```

- **线性代数视角（网络矩阵转置）**：

  从分布式数据布局来看，`All-to-All` 可以被抽象为一次通过网络完成的 **矩阵转置（Distributed Matrix Transpose）**——通信前每张 GPU 持有矩阵的一行，通信后每张 GPU 持有原矩阵的一列。

  $$X=\begin{bmatrix}A_0&A_1&A_2&A_3\\B_0&B_1&B_2&B_3\\C_0&C_1&C_2&C_3\\D_0&D_1&D_2&D_3\end{bmatrix}\xrightarrow{\text{All-to-All}}X^\top=\begin{bmatrix}A_0&B_0&C_0&D_0\\A_1&B_1&C_1&D_1\\A_2&B_2&C_2&D_2\\A_3&B_3&C_3&D_3\end{bmatrix}$$

  这里的转置发生在 GPU 之间的数据块分布层面，而不是数据块内部。

  对于上述规则矩阵，转置算子是保秩、无损且自逆的：

  $$(X^\top)^\top=X$$

  因此，我们可以通过第一次 `All-to-All` 切换数据的分布维度，完成局部计算后，再通过逆向的 `All-to-All` 恢复原有的数据布局。

- **科学计算 / 大数据应用场景**
  - **3D 快速傅里叶变换（3D FFT）**：在气象模拟、湍流仿真、量子化学等领域中，3D FFT 需要依次沿 $X$、$Y$、$Z$ 三个轴进行 1D FFT。如果数据原本沿 $Z$ 轴切分给不同节点，算完 $X$、$Y$ 轴后，各节点并不持有完整的 $Z$ 轴数据，因此可以通过 `All-to-All` 进行全局转置，切换数据的分布维度。
  - **分布式排序（Sample Sort）与大数据 Shuffle**：Spark / Hadoop MapReduce 中的 Shuffle 阶段，会按 Key 将数据重新分发给对应的计算节点，其数据重分布逻辑与 `All-to-All` 类似。

- **LLM 并行策略应用**
  - **EP（专家并行）**：将原本按 Batch / Token 来源分布的数据，重新组织为按 Expert 所在设备分布的数据（Dispatch），计算完成后再通过逆向通信返回源设备（Combine）。由于各 Expert 接收的 Token 数量可能不同，实际通信通常是不等长的数据交换。
  - **CP（上下文并行，如 DeepSpeed-Ulysses）**：与 3D FFT 的应用场景类似，数据原本按序列长度 $S$ 切分，通过 `All-to-All` 将切分维度从序列 $S$ 转换为注意力头 $H$，使各 GPU 独立计算部分注意力头对应的完整序列 Attention，计算结束后再转换回原有布局。

---

## 1. LLM 并行策略

基于上述集合通信的基础，我们可以进一步分析目前 LLM 中主流的并行策略 `TP`、`DP`、`EP`、`PP`。

### 1.1 主流并行策略与典型应用场景

在大规模模型训练或部署中，通常需要根据模型架构与硬件互连条件，将多种并行策略组合使用。

| 并行方式 | 切分对象 | 依赖的通信原语 | 通信特征 | 典型硬件层级 | 典型应用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TP（张量并行）** | 单层内部权重矩阵 | `AllReduce`（+SP 使用 `RS` / `AG`） | 高频通信，位于每层计算的关键路径 | 单机内 NVLink / NVSwitch | Dense / MoE LLM 训练、低延迟推理 |
| **EP（专家并行）** | MoE 层的不同 Expert | `All-to-All`（Dispatch + Combine） | 每层 MoE 需要分发和回收 Token | 机内 NVLink 或跨机高速网络 | MoE LLM 训练与高并发推理 |
| **DP（数据并行）** | 输入数据 Batch | `AllReduce`（FSDP 使用 `AG` / `RS`） | 梯度通信量较大，可与反向计算重叠 | 机内或跨机高速网络 | LLM 预训练、SFT、RL |
| **PP（流水线并行）** | Transformer 堆叠层数 | P2P `Send` / `Recv` | 主要在 Stage 边界传递激活与梯度 | 机内或跨机网络 | 大规模 LLM 训练与推理 |

其中，`AG` 指 AllGather，`RS` 指 ReduceScatter。

---

### 1.2 Transformer Block 数据流与 FFN 架构

对于主流 Transformer 模型，Transformer Block 是我们分析并行策略的基本单元，其内部的数据流向如下：

![Transformer Block 数据流动示意图](transformer_flow.svg)

从上图中，我们可以从四种不同的切分维度来理解四种并行策略：

1. 切 **Batch（$B$）** → **DP**
2. 切 **单层内部权重矩阵（Q/K/V/O 与 FFN）** → **TP**
3. 切 **堆叠层数（$L$）** → **PP**
4. 切 **MoE 专家数量（$E$）** → **EP**

此外，还可以沿序列长度 $S$ 进行 CP 或 SP，并通过 FSDP 对模型参数、梯度和优化器状态进行分片。

可以看到，这些并行策略作用于不同的计算或数据维度，因此可以在满足切分条件的情况下组合使用，以获得更好的性能与显存利用率。

#### FFN 模块的三种典型架构：Dense、MoE 与 Shared Expert + MoE

Transformer Block 中，在 Attention 模块之后的前馈神经网络（`FFN`，Feed-Forward Network）部分，现代大模型主要采用以下几种架构：

![Dense vs. 标准 MoE vs. Shared Expert + MoE 对比流动图](dense_moe_shared_moe.svg)

- **Dense FFN（如 Llama / Qwen-Dense）**：所有 Token 都经过同一个 FFN，参与计算的是该 FFN 的全部参数。结构简单，但随着 FFN 参数量增加，单 Token 的计算量也随之增长。

- **标准 MoE（如 Mixtral）**：由 Router 为每个 Token 选择 Top-K 个专家进行计算。通过增加专家数量，可以在扩大模型总参数量的同时，保持相对较低的单 Token 激活参数量与计算量。

- **Shared Expert + MoE（如 DeepSeek-V3 / Qwen3.5-MoE）**：将专家分为两条计算通路——**Shared Expert（共享专家，始终参与计算）** 用于学习通用知识，**Routed Experts（路由专家，稀疏激活）** 用于学习差异化知识，最后将两路计算结果相加。

  工程上，Shared Expert 可以在各设备上复制部署，也可以采用 TP，而 Routed Experts 可以采用 EP（`All-to-All`）。由于两条计算通路具有一定独立性，还可以利用 Shared Expert 的计算掩盖 Routed Experts 的部分通信开销。

---

### 1.3 DP（Data Parallelism，数据并行）—— 切 Batch

> **典型应用场景：LLM 预训练 / 后训练（SFT、RL）**

#### 1. 基础形态：纯 DP（PyTorch DDP）

每张 GPU 保存完整模型（权重 + 梯度 + 优化器状态），只将训练数据 Batch 切分到各卡。

前向各自独立计算 Loss，反向通过 **`AllReduce`** 同步梯度，各 GPU 使用相同的平均梯度更新模型参数。

```text
       GPU 0（完整模型）                GPU 1（完整模型）
      [ Batch 前半批数据 ]             [ Batch 后半批数据 ]
                │                                │
                ▼                                ▼
           前向传播                          前向传播
                │                                │
             Loss 0                           Loss 1
                │                                │
                ▼                                ▼
           反向传播                          反向传播
                │                                │
           局部梯度 g0                      局部梯度 g1
                └──────────┐       ┌─────────────┘
                           ▼       ▼
                 ╔═════════════════════════╗
                 ║ AllReduce（梯度求平均） ║
                 ╚══════════╤══════╤═══════╝
                ┌───────────┘      └────────────┐
                ▼                                ▼
         更新本地模型参数                  更新本地模型参数
```

DDP 中，各 GPU 的前向计算通常不需要交换中间激活，主要通信发生在反向传播的梯度同步过程中。

#### 2. 现代 DP 方案：FSDP / ZeRO-3

纯 DDP 每张卡都需要保存一份完整的模型及优化器状态，显存开销会随着模型规模迅速增长。

**FSDP（Fully Sharded Data Parallel）/ DeepSpeed ZeRO-3** 则进一步对模型参数、梯度和优化器状态进行分片，平时每张 GPU 只保存其中的 $1/N$，在计算时按需恢复完整参数。

```text
   GPU 0：[W0, Opt0] (1/2)       GPU 1：[W1, Opt1] (1/2)
                │                              │
                └──────────┐        ┌──────────┘
                           ▼        ▼
              ╔═══════════════════════════════╗
              ║ ① 前向 AllGather：恢复完整 W ║
              ╚════════════╤═══════╤══════════╝
                ┌──────────┘       └───────────┐
                ▼                              ▼
         使用完整 W 计算前向             使用完整 W 计算前向
                │                              │
                ▼                              ▼
           重新分片参数                    重新分片参数
                │                              │
                ▼                              ▼
         反向前 AllGather                反向前 AllGather
                │                              │
                ▼                              ▼
       局部梯度 [g0, g1]              局部梯度 [g0', g1']
                └──────────┐        ┌──────────┘
                           ▼        ▼
              ╔═══════════════════════════════╗
              ║ ② ReduceScatter：梯度归约分片║
              ╚════════════╤═══════╤══════════╝
                ┌──────────┘       └───────────┐
                ▼                              ▼
         使用 Σg0 更新 W0               使用 Σg1 更新 W1
```

FSDP 将原本集中于梯度同步的通信，转换为计算前的参数 AllGather 与反向传播时的梯度 ReduceScatter，以额外的通信换取更低的模型状态显存占用。

**ZeRO 的三级分片：**

- **ZeRO-1**：仅对优化器状态进行分片。
- **ZeRO-2**：对优化器状态与梯度进行分片。
- **ZeRO-3 / FSDP 全分片**：对优化器状态、梯度和模型参数进行分片，前向与反向按需通过 `AllGather` 恢复参数，反向通过 `ReduceScatter` 同步并分片梯度。

在理想情况下，ZeRO-3 / FSDP 可以将每张 GPU 的常驻模型状态显存降低至原来的 $1/N$，但仍需要为临时恢复的参数、激活等数据保留显存空间。

---

### 1.4 TP（Tensor Parallelism，张量并行）—— 切层内矩阵

> **典型应用场景：大参数 LLM 预训练与低延迟推理**

Megatron-LM 将 Transformer 内相邻的两个线性层设计为 **先列切（Column-Parallel），后行切（Row-Parallel）**，使整个 MLP（或 Attention）前向只需要在出口进行一次 `AllReduce`。

下面以 MLP 层为例：

$$Y=\operatorname{GeLU}(XW_1)W_2$$

将第一个权重矩阵按列切分，第二个权重矩阵按行切分：

$$W_1=\begin{bmatrix}W_{1,0}&W_{1,1}\end{bmatrix},\qquad W_2=\begin{bmatrix}W_{2,0}\\W_{2,1}\end{bmatrix}$$

则原始矩阵乘法可以表示为：

$$Y=\operatorname{GeLU}(XW_{1,0})W_{2,0}+\operatorname{GeLU}(XW_{1,1})W_{2,1}$$

两部分计算可以分别交由不同 GPU 完成，最后通过 `AllReduce` 求和。

```text
                 输入 X（两张卡都有完整 X）
               ┌────────────┴────────────┐
               ▼                         ▼
       GPU 0（W1 左半列）         GPU 1（W1 右半列）

       Z0 = X · W1,0              Z1 = X · W1,1
       GeLU(Z0)                   GeLU(Z1)
               │                         │
               ▼                         ▼
       GPU 0（W2 上半行）         GPU 1（W2 下半行）

       Y0 = GeLU(Z0) · W2,0       Y1 = GeLU(Z1) · W2,1
               │                         │
               └──────────┐    ┌─────────┘
                          ▼    ▼
                ╔════════════════════════╗
                ║ AllReduce：Y = Y0 + Y1 ║
                ╚════════════╤═══════════╝
               ┌─────────────┴────────────┐
               ▼                          ▼
         GPU 0 获得完整 Y           GPU 1 获得完整 Y
```

- **Attention 层采用类似的切分方式**：`Q/K/V` 投影按列切分，各 GPU 负责部分注意力头的计算，`Output` 投影按行切分，并在出口进行一次 `AllReduce`。
- **工程要点**：标准 Megatron TP 中，每个 Transformer Block 的前向通常需要两次 `AllReduce`，分别位于 Attention 和 MLP 的出口，反向传播也需要相应的梯度通信。配合 SP，可以将部分通信转换为 `ReduceScatter` 与 `AllGather`，减少激活显存的冗余。

由于 TP 的通信频繁，且位于模型计算的关键路径上，因此通常优先部署在具有 NVLink / NVSwitch 等高速互连的设备之间。

在推理过程中，TP 可以通过多卡分担矩阵计算与权重读取，降低单请求延迟，并在适当的注意力头切分条件下分摊 KV Cache。

---

### 1.5 PP（Pipeline Parallelism，流水线并行）—— 按层纵切

> **典型应用场景：超大规模 LLM 跨机训练**

当单个设备或设备组无法容纳完整模型时，可以按 Transformer 层数纵向切分为多个 Stage。

PP 本身不需要集合通信，主要通过相邻 Stage 之间的点对点 `Send` / `Recv` 传递激活与梯度。

```text
GPU 0（第 1~20 层）──▶ GPU 1（第 21~40 层）──▶ GPU 2（第 41~60 层）
                   Activation              Activation

GPU 0（第 1~20 层）◀── GPU 1（第 21~40 层）◀── GPU 2（第 41~60 层）
                   Gradient                Gradient
```

在预训练中，同时存在前向（`F`）与反向（`B`），通常将一个大 Batch 拆分为多个 Micro-batch，依次送入流水线，以减少 GPU 空闲等待形成的 **气泡（Bubble）**。

![PP 流水线气泡动态示意](pp_bubble.svg)

- **工程演进**：从 GPipe 到 1F1B、Interleaved 1F1B，以及 DualPipe 等调度方案，通过调整前向与反向计算的执行顺序，改善流水线利用率、激活显存占用以及计算与通信的重叠。
- **推理场景**：推理只有前向传播，单个请求仍需依次经过所有 Stage。因此，PP 通常不以降低单请求延迟为主要目标，而是用于扩展模型容量，并通过多请求流水线提升整体吞吐。

---

### 1.6 EP（Expert Parallelism，专家并行）—— 切 Expert

> **典型应用场景：大规模 MoE LLM 预训练与高并发推理**

EP 切分的是 MoE 层中的 Expert，而不是 Attention 部分。Attention 可以独立采用 DP、TP 等并行策略。

下面以两张 GPU、四个 Expert 为例，Attention 部分采用 DP，进入 MoE 层后通过两次 `All-to-All` 完成 Token 的分发与回收。

```text
    GPU 0（Expert 0, 1）                GPU 1（Expert 2, 3）
 ┌─────────────────────────┐         ┌─────────────────────────┐
 │ Batch 0 计算 Attention  │         │ Batch 1 计算 Attention  │
 └────────────┬────────────┘         └────────────┬────────────┘
              ▼                                   ▼
 ┌─────────────────────────┐         ┌─────────────────────────┐
 │ Router 门控打分（Top-K）│         │ Router 门控打分（Top-K）│
 │ 确定 Token 的目标 Expert│         │ 确定 Token 的目标 Expert│
 └────────────┬────────────┘         └────────────┬────────────┘
              └──────────────┐       ┌────────────┘
                             ▼       ▼
                ╔═════════════════════════════╗
                ║ 第 1 次 All-to-All          ║
                ║ Dispatch：将 Token 发往专家 ║
                ╚════════════╤═══════╤════════╝
              ┌──────────────┘       └────────────┐
              ▼                                   ▼
 ┌─────────────────────────┐         ┌─────────────────────────┐
 │ 计算本地 Expert 0, 1    │         │ 计算本地 Expert 2, 3    │
 │ 处理来自各 GPU 的 Token │         │ 处理来自各 GPU 的 Token │
 └────────────┬────────────┘         └────────────┬────────────┘
              └──────────────┐       ┌────────────┘
                             ▼       ▼
                ╔═════════════════════════════╗
                ║ 第 2 次 All-to-All          ║
                ║ Combine：返回 Expert 结果   ║
                ╚════════════╤═══════╤════════╝
              ┌──────────────┘       └────────────┐
              ▼                                   ▼
       按门控权重加和                       按门控权重加和
              │                                   │
              ▼                                   ▼
       残差连接、下一层                     残差连接、下一层
```

- **与线性代数的关系**：Dispatch 将原本按 Batch / Token 来源分布的数据，转换为按 Expert 所在设备分布的数据；Combine 则通过逆向通信恢复原有的 Token 布局，并按门控权重对多个 Expert 的计算结果进行加权求和。

  其中的网络数据交换可以抽象为分布式块矩阵转置，但整个 MoE 计算还包含 Token 路由、复制、Expert 计算及加权归约。

- **工程要点**：训练时，反向传播还需要相应的两次数据交换，主要瓶颈包括 Expert 路由负载不均、跨机通信以及计算与通信之间的调度。

  高并发推理中，可以采用 **大 EP + DP Attention** 的方式，让更多 Token 参与 Expert 的批量计算，并通过 EPLB（Expert Parallelism Load Balancing）等机制，对热点 Expert 进行冗余部署或重新分布，以改善各 GPU 的负载均衡。

---

## 2. 总结

从上述四种并行策略可以看到，大模型并行计算的基本思路是将原本在单个设备上完成的计算，沿不同维度进行切分，由各 GPU 独立完成局部计算，再通过集合通信或点对点通信完成必要的数据交换。

| 并行策略 | 切分维度 | 核心通信行为 |
| :--- | :--- | :--- |
| DP | Batch | 梯度归约 |
| TP | Tensor | 局部计算结果的归约与汇总 |
| PP | Layer | 相邻 Stage 之间的激活与梯度传输 |
| EP | Expert | Token 的重新分布与回收 |
| CP / SP | Sequence | 序列数据的交换与重分布 |
| FSDP | Model State | 参数汇总与梯度归约分片 |

因此，我们也可以将大模型并行计算的基本过程概括为：

$$\boxed{\text{Tensor Partition}\rightarrow\text{Local Computation}\rightarrow\text{Communication}}$$

即 **张量切分 → 局部计算 → 通信**。
