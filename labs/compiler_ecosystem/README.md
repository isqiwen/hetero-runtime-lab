# `labs/compiler_ecosystem/` — AI 编译器生态独立实验区

规划里程碑：**M5+（与主 C++ 构建解耦，按需独立开展）**。

## 实验方向

- **`mlir/`**：使用 MLIR `linalg` Dialect 描述 `MatMul + Bias + ReLU`，实践 `linalg-tile`、`linalg-fuse`、Bufferization 及向 `affine`/`scf`/`llvm` 的渐进 Lowering，并与手写算子对比性能。
- **`triton/`**：基于 Triton 编写融合 `RMSNorm`、`Softmax`、`GEMM` 与 `FlashAttention`，对比生成的 PTX 与手写 CUDA 实现的占用率及带宽表现。
- **`llvm_passes/`**：基于本机 `llvm-19-dev` 编写轻量级 LLVM Pass 插件，实验 IR 分析、循环展开与指令调度基础机制。
