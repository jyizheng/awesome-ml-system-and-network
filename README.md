# ML Theory, System, and Network

A curated list of papers, textbooks, libraries, frameworks, and tools for ML theory, ML systems, GPU networking, collective communication, inference, multi-agent systems, and distributed training fabrics.

## Contents

- [Papers & Technical Reports](#papers--technical-reports)
  - [Collective Communication](#collective-communication)
  - [Collective Synthesis & Scheduling](#collective-synthesis--scheduling)
  - [Expert Parallelism & MoE Communication](#expert-parallelism--moe-communication)
  - [Large-Scale Systems & Training Networks](#large-scale-systems--training-networks)
  - [End-to-End LLM Training](#end-to-end-llm-training)
  - [Inference & KV Cache Scheduling](#inference--kv-cache-scheduling)
  - [Multi-Agent Systems](#multi-agent-systems)
  - [GPU Architecture & Numerical Modeling](#gpu-architecture--numerical-modeling)
  - [Simulation & Testing](#simulation--testing)
- [Open-Source Communication Libraries](#open-source-communication-libraries)
- [Open-Source Frameworks & Post-Training Systems](#open-source-frameworks--post-training-systems)
- [Benchmarking & Simulation Tools](#benchmarking--simulation-tools)
- [Handbooks & Guides](#handbooks--guides)
  - [Foundations Textbooks](#foundations-textbooks)

## Papers & Technical Reports

### Collective Communication

- **[Moodist: GPU Collectives as CPU-Driven Compiled Plans](https://arxiv.org/abs/2612.45769)** ([Code](https://github.com/facebookresearch/moodist)) — Vegard Mella, Thu Ngoc Le, Jacob Kahn (FAIR at Meta Superintelligence Labs, Columbia University; Dec 29, 2026). Introduces moodist, a collective communications library using zero-copy CPU-driven orchestration, rail-aligned hierarchical collectives, compiled plans with on-the-fly kernel generation, and a lightweight coroutine runtime. On GB300, it achieves 1.44–1.98× geometric-mean speedups over NCCL's fastest mode per configuration (up to 4.98×) and transfers a 671B-parameter model in 0.5 s (32× faster than PyTorch DTensor).

### Collective Synthesis & Scheduling

- **[TACCL: Guiding Collective Algorithm Synthesis using Communication Sketches](https://www.usenix.org/conference/nsdi23/presentation/shah)** ([Code](https://github.com/microsoft/taccl)) — Aashaka Shah, Vijay Chidambaram, Meghan Cowan, Saeed Maleki, Madan Musuvathi, Todd Mytkowicz, Jacob Nelson, Olli Saarikivi, Rachee Singh (UT Austin, VMware Research, Microsoft Research, Cornell; NSDI 2023). Guides a MILP-based synthesizer with communication sketches to generate topology-aware collective algorithms for multi-node GPU clusters, outperforming NCCL by up to 6.7× on DGX-2 and NDv2 and accelerating end-to-end Transformer-XL and BERT training by 11%–2.3×.
- **[Synthesizing Optimal Collective Algorithms](https://dl.acm.org/doi/10.1145/3437801.3441620)** (SCCL) — Zixian Cai, Zhengyang Liu, Saeed Maleki, Madan Musuvathi, Todd Mytkowicz, Jacob Nelson, Olli Saarikivi (ANU, University of Utah, Microsoft Research; PPoPP 2021). Formulates collective communication algorithm design as an SMT synthesis problem and lowers synthesized schedules to NVIDIA and AMD GPU backends, competing with hand-optimized collective libraries.
- **[Blink: Fast and Generic Collectives for Distributed ML](https://arxiv.org/abs/1910.04940)** — Guanhua Wang, Shivaram Venkataraman, Amar Phanishayee, Jorgen Thelin, Nikhil Devanur, Ion Stoica (MLSys 2020). Dynamically generates spanning-tree-based collective communication schedules tailored to heterogeneous GPU link topologies, achieving up to 8× faster model synchronization than NCCL and reducing end-to-end image classification training time by up to 40%.

### Expert Parallelism & MoE Communication

- **[Balancing and Beyond: Communication-Centric Optimizations in Expert Parallelism](https://doi.org/10.1145/3789240.3829201)** (EPIC) — Jiamin Cao*, Qingxu Li*, Yaozhong Liu*, Jiaqi Gao, Yan Zhang, Shangfeng Shi, Zian Chen, Yizhi Wang, Jun Zhang, Kunling He, Ennan Zhai, Jianbo Dong, Binzhang Fu, Dennis Cai (Alibaba Cloud China; ACM SIGCOMM 2026, August 17–21, 2026, Denver, CO, USA). Presents EPIC, an experience-driven MoE Expert Parallelism (EP) inference system deployed across O(10K) GPUs (including Qwen3-Coder and DeepSeek-R1). Mitigates expert workload imbalance via performance-aware expert migration and runtime expert activation, and optimizes communication with topology-adaptive transport kernels and fine-grained compute–communication overlap, reducing communication time by up to 40% and per-token latency by up to 21%.

### Large-Scale Systems & Training Networks

- **[MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs](https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng)** — Ziheng Jiang, Haibin Lin, Yinmin Zhong, et al. (ByteDance, Peking University; NSDI 2024). Reports production design and operational experience for training LLMs past 10,000 GPUs, covering custom network topology, ECMP hash-conflict mitigation, congestion control, retransmit timeout tuning, in-depth observability, and automated fault recovery.

### End-to-End LLM Training

- **[Rootstock-1B: Training a 1B Language Model from Scratch on One Consumer GPU](https://arxiv.org/abs/2612.45579)** — Chad A. Capps (arXiv, Dec 28, 2026). Trains a 1.084B-parameter English and Python model on a single RTX 3090 over ~6 months (2,689 GPU-hours / ~1,548 kWh total): pretraining a 681M model on 39.8B tokens, growing in depth to 1.084B for 6.8B more tokens, followed by SFT and GRPO RL with verifiable rewards (base and chat models Apache-2.0). Outscores token-matched Pythia-1B and OLMo-1B checkpoints on 8 of 10 base tasks and documents failed RL runs openly.

### Inference & KV Cache Scheduling

- **[Thrashing in the KV Cache: Load Control for Multi-Agent LLM Serving](https://arxiv.org/abs/2612.45137)** (Cardea) — Reza Sajjadinasab, Xiteng Yao, Martin Herbordt (arXiv, Dec 28, 2026). External concurrency admission control for multi-agent LLM inference on unmodified vLLM based on KV cache capacity and each task's KV footprint to prevent preemption/recomputation thrashing. Under bursty arrivals with 2 GiB KV cache vs FCFS, Cardea cuts preemptions by 97%, reduces time inside vLLM per in-flight task by up to 39%, and raises the share of tasks meeting all latency targets by an average of 20.5 percentage points (code not yet released).
- **[MZF-KV: The Geometry Behind 3.15x Faster 64K Prefill and 33–95% Smaller KV Sidecars](https://medium.com/@andrei.babikov/mzf-kv-the-geometry-behind-3-15x-faster-64k-prefill-and-33-95-smaller-kv-sidecars-be1833d78fe1)** ([Qwegn](https://github.com/qwegnai/qwegn)) — Andrei Babikov (`@bangkokru`, Dec 30, 2026). Introduces Multipole-Zonotope-Field KV (MZF-KV), combining spherical Polar-LM4 coordinates, bipolar ZonoCone-8 envelopes, and page-256 FMSA-2 multipole expansions inside Qwegn v0.58.0 (Swift 6.2 & Metal 4). Cuts KV sidecars by 33–95% and accelerates 64K prefill up to 3.15× across sparse-attention model families profiled on Apple M5 Max.

### Multi-Agent Systems

- **[Studying Swarm Architectures](https://www.letta.com/blog/studying-swarm-architectures/)** ([Letta Code](https://github.com/letta-ai/letta-code) · [CN Analysis](https://x.com/gmine_real/status/2138231320316936214)) — Letta (Dec 29, 2026). Compares three multi-agent orchestration architectures—Message Board (SwarmChat), Metaharness (DeepSeek SuperAgent), and Dynamic Workflows (Letta Code)—across Claude Opus 5.5, GPT-6.3 Astra, and Gemini 4 Neon on 6-hour vLLM decoding optimization (8× B300) and FrontierMemory v1.2 offline memory distillation. Direct peer-to-peer coordination (Message Board) achieved the highest mean vLLM speedups across all three models (up to +42.3% with Opus 5.5 vs +32.8% for Dynamic Workflows and +12.6% for Metaharness), while Dynamic Workflows cut optimization cost by ~40–50% vs Message Board.

### GPU Architecture & Numerical Modeling

- **[Accurate Models of NVIDIA Tensor Cores](https://doi.org/10.1145/3830409)** ([arXiv](https://arxiv.org/abs/2512.07004)) — Faizan A. Khattak, Mantas Mikaitis (University of Leeds; *ACM Trans. Arch. Code Optim.* Vol. 23, No. 3, Article 105, Sep 2026). Bit-accurate software models emulating low- and mixed-precision matrix multipliers in NVIDIA Tensor Cores (including V100, A100, H100, and B200) for numerical accuracy verification and multi-word emulation.

### Simulation & Testing

- **[SMCCL: Multi-Rank NCCL on a Single GPU](https://arxiv.org/abs/2612.43155)** — Subrata Goswami (arXiv, Dec 27, 2026). Runs NCCL's algorithms, primitives, and protocols unmodified on a single GPU by assigning each rank a set of SMs, replacing init/topology/transport/launch with a host shim, and connecting ranks via buffers in GPU global memory. Supports three execution modes—cooperative kernel, green context per rank, and one process per rank under CUDA MPS—implementing `ncclCommSplit` and unmodified `nccl-tests`.

## Open-Source Communication Libraries

- **[NCCL](https://github.com/NVIDIA/nccl)** — NVIDIA Collective Communications Library providing optimized multi-GPU and multi-node collective primitives for NVIDIA GPUs.
- **[NVSHMEM](https://github.com/NVIDIA/nvshmem)** — NVIDIA's OpenSHMEM-based parallel programming interface for GPU-initiated one-sided communication, atomics, synchronization, and collectives over symmetric memory.
- **[RCCL](https://github.com/ROCm/rccl)** ([Docs](https://rocm.docs.amd.com/projects/rccl)) — AMD ROCm Communication Collectives Library optimized for multi-GPU and multi-node AMD GPU collectives over PCIe and xGMI (note: the standalone `ROCm/rccl` repo was archived in Dec 2026 and moved into `ROCm/rocm-systems`).
- **[DeepEP](https://github.com/deepseek-ai/DeepEP)** — DeepSeek's communication library for MoE expert parallelism (EP), providing high-throughput and low-latency all-to-all dispatch/combine kernels (including FP8 dispatch) and runtime JIT-compiled communication kernels.
- **[MSCCL++](https://github.com/microsoft/mscclpp)** — Microsoft's GPU-driven communication stack exposing device-initiated, one-sided, zero-copy primitives across CUDA, HIP, C++, and Python, unified channels over NVLink/xGMI and IB/RoCE, and a drop-in NCCL/RCCL shim.
- **[UCX](https://github.com/openucx/ucx)** — Unified Communication X framework providing low-level, hardware-offloaded communication primitives over InfiniBand, RoCE, TCP, shared memory, CUDA, and ROCm.
- **[UCC](https://github.com/openucx/ucc)** — Unified Collective Communication API and library built with UCX for scalable HPC, AI/ML, and I/O collectives across transports including UCX/UCP, SHARP, CUDA, NCCL, and RCCL.

## Open-Source Frameworks & Post-Training Systems

- **[SkyRL](https://github.com/NovaSky-AI/SkyRL)** ([Docs](https://docs.skyrl.ai/docs)) — UC Berkeley Sky Computing Lab's modular full-stack RL library for LLMs (Apache-2.0), optimized for multi-turn, long-horizon agentic RL. Unifies `skyrl-train`, `skyrl-tx` (Tinker API backend), `skyrl-agent`, and `skyrl-gym`, with native async RL, MoE training/serving support, multi-LoRA training, and Harbor integration.

## Benchmarking & Simulation Tools

- **[nccl-tests](https://github.com/NVIDIA/nccl-tests)** — Official NVIDIA test and microbenchmark suite for validating correctness and measuring bandwidth/latency of NCCL collective operations.
- **[ASTRA-sim](https://github.com/astra-sim/astra-sim)** — Open-source end-to-end distributed ML system simulator (ASTRA-sim 2.0) supporting plug-and-play network, compute, and memory backends with MLCommons Chakra execution traces.

## Handbooks & Guides

- **[pretraining-handbook](https://github.com/hmason/pretraining-handbook)** — Hilary Mason (`hmason`). *Training an LLM from scratch: a pre-training handbook* covering chapters 0–27, executable labs, and agent-ready workflows across three hardware tiers (single RTX 3090, 512 GB Mac Studio M5 Ultra, and rented NVIDIA clusters): data and corpus engineering, tokenization, architecture, scaling laws, throughput and memory, debugging, optimization and numerical stability, distributed training, post-training, evaluation, serving, and release (note: AI-generated with human curation; no license file currently listed).
- **[DistML: Distributed ML Systems](https://uccl-project.github.io/distml/)** ([UCCL](https://github.com/uccl-project/uccl) · [Site Repo](https://github.com/uccl-project/uccl-project.github.io)) — Yang Zhou and the UCCL community (EN/中文; launched Nov 2026, updated Dec 31, 2026). Hands-on, code-first course organized into 5 parts and 23 chapters covering GPU Communication (NVLink, RDMA, IBGDA, topology, congestion), Collective Communication (primitives, algorithms, NCCL, DeepEP over IBGDA, and fault tolerance including NCCL grow/shrink APIs), and ML Parallelism (DP, TP, EP, CP, PP, and vocab parallelism), with upcoming 2027 chapters on Kernel Fusion and Accelerator Interconnects (TPU, Trainium, MTIA & MAIA).

### Foundations Textbooks

- [Mathematics for Machine Learning](https://mml-book.com) — Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong.
- [Understanding Machine Learning: From Theory to Algorithms](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/) — Shai Shalev-Shwartz, Shai Ben-David.
- [An Introduction to Statistical Learning](https://www.statlearning.com) — Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) — Trevor Hastie, Robert Tibshirani, Jerome Friedman.
- [Deep Learning](https://www.deeplearningbook.org) — Ian Goodfellow, Yoshua Bengio, Aaron Courville.
- [Probabilistic Machine Learning](https://probml.github.io/pml-book/) — Kevin P. Murphy.
- [Pattern Recognition and Machine Learning](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/) — Christopher M. Bishop.
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/) — Simon J. D. Prince.
- [Foundations of Machine Learning](https://cs.nyu.edu/~mohri/mlbook/) — Mehryar Mohri, Afshin Rostamizadeh, Ameet Talwalkar.
- [Machine Learning](https://www.cs.cmu.edu/~tom/mlbook.html) — Tom M. Mitchell.
