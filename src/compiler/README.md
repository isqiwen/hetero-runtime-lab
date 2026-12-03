# `src/compiler/` — Graph Optimization & Lowering Passes

Planned for **Milestone 3 (Sprint 3–4)**.

## Pass Pipeline (`PassManager`)

1. **`ShapeLayoutInferPass`**: Propagates shapes, strides, and target hardware layouts (`RowMajor` <-> `FractalNZ`).
2. **`DceAndConstFoldPass`**: Removes dead nodes and folds compile-time constant weight transforms (e.g. transpose/repack/quantize).
3. **`OperatorFusionPass`**:
   - `MatMul + Bias + Act` -> `FusedLinearAct`
   - `Add + RMSNorm` -> `FusedResidualRmsNorm`
   - `GateProj + UpProj + SiLU + Mul` -> `FusedSwiGLU`
4. **`SramTilingPass` (Operator Splitting)**:
   - Splits oversized `GEMM` / `Attention` nodes into SRAM-fitting tiles targeting `SimNPU` scratchpad budget.
5. **`LayoutOptimizePass`**:
   - Inserts minimal `LayoutConvert` ops at boundary edges and eliminates redundant back-to-back layout conversions.
6. **`PtqQuantizePass`**:
   - Supports `W8A8` (per-channel weight + dynamic/static per-token activation) and `W4A16`/`W8A16` (weight-only group quantization for LLM Decode bandwidth reduction).
7. **`CommandLoweringPass`**:
   - Lowers optimized Graph IR + Static Memory Plan into a linear `std::vector<CommandPacket>` (DMA Load / Cube / Vector / Fence / DMA Store) ready for `SimNPU` or `CUDA` execution.
