# Awesome GPU Network

A curated list of papers, libraries, and resources on GPU networking, collective communication, and distributed training fabrics.

## Papers

### Collective Communication

- **[Moodist: GPU Collectives as CPU-Driven Compiled Plans](https://arxiv.org/abs/2612.45769)** ([Code](https://github.com/facebookresearch/moodist)) — Vegard Mella, Thu Ngoc Le, Jacob Kahn (FAIR at Meta Superintelligence Labs, Columbia University; Dec 29, 2026). Introduces moodist, a collective communications library using zero-copy CPU-driven orchestration, rail-aligned hierarchical collectives, compiled plans with on-the-fly kernel generation, and a lightweight coroutine runtime. On GB300, it achieves 1.44–1.98× geometric-mean speedups over NCCL's fastest mode per configuration (up to 4.98×) and transfers a 671B-parameter model in 0.5 s (32× faster than PyTorch DTensor).
