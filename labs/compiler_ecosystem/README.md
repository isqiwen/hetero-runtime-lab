# `labs/compiler_ecosystem/` — Bonus AI Compiler & Codegen Sandbox

Decoupled from the core C++ runtime build so you can explore compiler toolchains incrementally without blocking core C++ iteration.

## Planned Experiments

- **`mlir/`**:
  - Express MatMul + Bias + ReLU in MLIR `linalg` dialect.
  - Apply `linalg-tile`, `linalg-fuse`, bufferization, and lowering to `affine`/`scf`/`llvm` via `mlir-opt`.
  - Compare compiler-scheduled loop tiling against hand-written `src/kernels/` GEMM.
- **`triton/`**:
  - Write fused `RMSNorm`, `Softmax`, `GEMM`, and `FlashAttention` in Triton (running on local RTX 4060 Ti).
  - Inspect generated PTX / SASS and compare shared-memory bank conflicts & occupancy against hand-written CUDA in `src/backends/cuda/`.
- **`llvm_passes/`**:
  - Minimal LLVM 19 pass plugin (local `llvm-19-dev` already installed) exploring IR analysis, loop unrolling, and instruction scheduling fundamentals.
