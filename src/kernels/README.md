# `src/kernels/` — 核心算子库与多级性能优化

规划里程碑：**M2（算子与量化）**。

## 算子规划

| 算子 | 优化演进路线 | 主要瓶颈 |
|---|---|---|
| **GEMM** | CPU：Naive -> `i-k-j` -> L1/L2 分块 -> Panel Packing + AVX2/FMA<br>CUDA：16×16 SharedMem -> `float4` 向量化 -> 寄存器微块 -> 双缓冲 -> WMMA | Compute-Bound（Prefill） / Memory-Bound（Decode） |
| **量化 GEMM** | `W8A8` INT8（Per-Channel Scale + INT32 累加）；`W4A16` / `W8A16` 分组片上融合反量化 | HBM 读取带宽（LLM Decode） |
| **RMSNorm** | 两遍扫描 -> 单遍 Warp/SIMD 归约 -> 融合 `Residual + RMSNorm` | Memory-Bound |
| **RoPE** | 预计算 `cos`/`sin` 查找表 -> 原地向量化旋转 | Memory-Bound |
| **SwiGLU** | 独立 `SiLU` + `Mul` -> 单遍融合 Kernel | Memory-Bound |
| **Attention** | 标准 `QK^T -> Softmax -> PV` -> FlashAttention（片上 Online Softmax，$O(N)$ HBM 读写） | 显存带宽与片上 SRAM 容量 |
| **Layout Repack** | `RowMajor` <-> `ColMajor` <-> `FractalNZ`（`16x16` 子块） | 合并访存与 Bank 冲突 |
