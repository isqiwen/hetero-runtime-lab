# `src/kernels/` — Operator Library & Kernel Optimization Lab

Planned for **Milestone 2 (Sprint 2)**.

## Operator Roadmap

| Operator | Optimization Progression | Primary Bottleneck |
|---|---|---|
| **GEMM** | Naive -> `i-k-j` -> L1/L2 Tiling -> Register Packing + AVX2/FMA (CPU); Shared-Mem Tiling -> Vectorized `float4` -> Register Micro-Tile -> Double Buffering -> WMMA/Tensor Core (CUDA) | Compute-Bound (Prefill) / Memory-Bound (Decode) |
| **Quantized GEMM** | `W8A8` INT8 GEMM (per-channel scale) & `W4A16` / `W8A16` group-wise fused dequant + MatMul | HBM Bandwidth (LLM Decode) |
| **RMSNorm** | Naive 2-pass -> Single-pass Warp/SIMD reduction -> Fused `Residual + RMSNorm` | Memory-Bound |
| **RoPE** | Precomputed cos/sin table -> In-place vectorized rotary embedding | Memory-Bound |
| **SwiGLU** | Separate `SiLU` + `Mul` -> Fused single-pass kernel | Memory-Bound |
| **Attention** | Naive `QK^T -> Softmax -> PV` -> **FlashAttention** (online softmax tiled in SRAM/SharedMem, $O(N)$ HBM) | Memory-Bound / SRAM-Constrained |
| **Layout Repack** | `RowMajor` <-> `ColMajor` <-> `FractalNZ` (`16x16` block tiling) | Memory Coalescing / Bank Conflict |
