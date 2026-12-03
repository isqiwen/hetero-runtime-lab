# `src/compiler/` — 计算图优化与指令 Lowering

规划里程碑：**M3（图 IR 与编译优化）**。

## Pass 管线设计（`PassManager`）

1. **`ShapeLayoutInferPass`**：完成张量形状、步长与目标设备数据布局（`RowMajor` 与 `FractalNZ`）推导。
2. **`DceAndConstFoldPass`**：消除死代码并在编译期折叠常量权重变换（转置、重排与离线量化）。
3. **`OperatorFusionPass`**：
   - `MatMul + Bias + Act` -> `FusedLinearAct`
   - `Add + RMSNorm` -> `FusedResidualRmsNorm`
   - `GateProj + UpProj + SiLU + Mul` -> `FusedSwiGLU`
4. **`SramTilingPass`（算子拆分）**：按 `SimNPU` 片上 SRAM 容量约束，将大尺寸 GEMM / Attention 拆分为可装载分块子图。
5. **`LayoutOptimizePass`**：全局传播最优布局，在必要边界插入 `LayoutConvert` 并消除相邻冗余逆变换。
6. **`PtqQuantizePass`**：支持 `W8A8`（Per-Channel 权重 + 激活量化）及 `W4A16` / `W8A16`（分组仅权重量化）。
7. **`CommandLoweringPass`**：结合 `StaticMemoryPlanner` 结果将优化后计算图降级为线性 `std::vector<CommandPacket>` 指令流。
