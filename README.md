# Awesome GPU Network

A curated list of papers, libraries, and resources on GPU networking, collective communication, and distributed training fabrics.

## Papers

### Collective Communication

- **[Moodist: GPU Collectives as CPU-Driven Compiled Plans](https://arxiv.org/abs/2612.45769)** ([Code](https://github.com/facebookresearch/moodist)) — Vegard Mella, Thu Ngoc Le, Jacob Kahn (FAIR at Meta Superintelligence Labs, Columbia University; Dec 29, 2026). Introduces moodist, a collective communications library using zero-copy CPU-driven orchestration, rail-aligned hierarchical collectives, compiled plans with on-the-fly kernel generation, and a lightweight coroutine runtime. On GB300, it achieves 1.44–1.98× geometric-mean speedups over NCCL's fastest mode per configuration (up to 4.98×) and transfers a 671B-parameter model in 0.5 s (32× faster than PyTorch DTensor).

### Expert Parallelism & MoE Communication

- **[Balancing and Beyond: Communication-Centric Optimizations in Expert Parallelism](https://doi.org/10.1145/3789240.3829201)** (EPIC) — Jiamin Cao*, Qingxu Li*, Yaozhong Liu*, Jiaqi Gao, Yan Zhang, Shangfeng Shi, Zian Chen, Yizhi Wang, Jun Zhang, Kunling He, Ennan Zhai, Jianbo Dong, Binzhang Fu, Dennis Cai (Alibaba Cloud China; ACM SIGCOMM 2026, August 17–21, 2026, Denver, CO, USA). Presents EPIC, an experience-driven MoE Expert Parallelism (EP) inference system deployed across O(10K) GPUs (including Qwen3-Coder and DeepSeek-R1). Mitigates expert workload imbalance via performance-aware expert migration and runtime expert activation, and optimizes communication with topology-adaptive transport kernels and fine-grained compute–communication overlap, reducing communication time by up to 40% and per-token latency by up to 21%.

### Simulation & Testing

- **[SMCCL: Multi-Rank NCCL on a Single GPU](https://arxiv.org/abs/2612.43155)** — Subrata Goswami (arXiv, Dec 27, 2026). Runs NCCL's algorithms, primitives, and protocols unmodified on a single GPU by assigning each rank a set of SMs, replacing init/topology/transport/launch with a host shim, and connecting ranks via buffers in GPU global memory. Supports three execution modes—cooperative kernel, green context per rank, and one process per rank under CUDA MPS—implementing `ncclCommSplit` and unmodified `nccl-tests`.
