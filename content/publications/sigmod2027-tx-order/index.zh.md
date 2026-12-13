---
title: "Transaction Order Under Attack: Benchmarking MEV in DAG-based BFT Consensus Protocols"

# Authors
authors:
  - Iliya Mirzaei
  - Zichun Cai
  - Chenyuan Wu
  - Mohammad Javad Amiri

date: '2026-12-10T00:00:00Z'

# Schedule page publish date (NOT publication's date).
publishDate: '2026-12-10T00:00:00Z'

publication_types: ['paper-conference']

publication:
  name: "Proceedings of the ACM on Management of Data (PACMMOD / SIGMOD 2027)"
  short_name: "Proc. ACM Manag. Data (SIGMOD 2027)"
  volume: 4
  issue: 6
  pages: "Article 383 (pp. 1–27)"
  publisher: "Association for Computing Machinery (ACM)"

hugoblox:
  ids:
    doi: 10.1145/3856378

peer_reviewed: true
open_access: false

abstract: >-
  分布式数据管理系统采用状态机复制（SMR）实现容错，使协议在出现故障时仍能保持安全性与活性。然而，SMR 并不能防御最大可提取价值（MEV）攻击——即恶意提议者通过操纵交易顺序来牟利。这类攻击在近年来被工业界广泛采用、允许多个节点并发提议的基于 DAG 的共识协议中尤为突出。尽管其 MEV 攻击面显著扩大，学界此前仍缺乏对此类脆弱性的系统性研究。本文填补了这一空白，对七种主流基于 DAG 的共识协议（Narwhal-Tusk、Bullshark、Mysticeti、MEVSUI、AlephBFT、Mahi-Mahi 与 Autobahn）中的交易顺序操纵问题进行了实验性基准研究。我们考察了三类 MEV 攻击家族（抢跑 frontrunning、尾随 backrunning 与三明治攻击 sandwiching），并通过三种面向 DAG 的攻击策略（fissure、speculative 与 sluggish）加以实例化。我们的评测涵盖多种可扩展性、地理分布、攻防参数及协议特定调优研究。实验结果揭示了多项洞见：部分协议表现出持续性弱点，而另一些协议则呈现出选择性攻击面。研究结论表明，MEV 风险暴露并非单纯由采用 DAG 结构所致，而是取决于各协议在区块构建、依赖传播、领导者选举与全序确定方面的架构设计选择。

summary: 本文在 PACMMOD（SIGMOD 2027）上发表，对七种主流基于 DAG 的 BFT 共识协议中的 MEV 交易排序攻击进行了系统基准测试研究。

tags:
  - MEV
  - DAG
  - BFT
  - 共识协议
  - 基准测试
  - 区块链

featured: true

links:
  - type: pdf
    url: https://dl.acm.org/doi/epdf/10.1145/3856378
  - type: link
    name: ACM DL
    url: https://dl.acm.org/doi/10.1145/3856378

image:
  caption: ''
  focal_point: ''
  preview_only: false

projects: []
slides: ""
---

本文对七种主流基于 DAG 的 BFT 共识协议——**Narwhal-Tusk**、**Bullshark**、**Mysticeti**、**MEVSUI**、**AlephBFT**、**Mahi-Mahi** 与 **Autobahn**——中的交易顺序操纵（MEV）进行了全面系统的实验基准研究，通过三种面向 DAG 的攻击策略（**fissure**、**speculative**、**sluggish**）评估了 **frontrunning**、**backrunning** 与 **sandwiching** 三类 MEV 攻击。

论文发表于 *Proceedings of the ACM on Management of Data*（第 4 卷第 6 期，Article No. 383，第 1–27 页，2026 年 12 月；SIGMOD 2027）。DOI：[10.1145/3856378](https://doi.org/10.1145/3856378)。

---

> [!NOTE]
> 点击上方 _引用（Cite）_ 按钮即可导出 BibTeX 引用信息到您的文献管理软件中。
