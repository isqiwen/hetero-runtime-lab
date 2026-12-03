# 10. 计算图 IR、优化 Pass 与 AI 编译器生态

核心目标：掌握计算图级优化的核心变换（融合、拆分、布局传播、量化与指令 Lowering），明确主流 AI 编译工具链各层级的职责边界。

---

## 1. 从计算图到硬件指令流的编译管线

```mermaid
flowchart LR
    G0["`原始 Graph IR
    （SSA DAG 表示）`"]
    P1["`Pass 1：推导与化简
    Shape/Layout 推导、常量折叠、DCE`"]
    P2["`Pass 2：算子融合
    减少 HBM 访存与 Launch 次数`"]
    P3["`Pass 3：算子拆分
    适配片上 SRAM 容量约束`"]
    P4["`Pass 4：布局与量化
    消除冗余转换、W8A8/W4A16 改写`"]
    P5["`Pass 5：静态规划与 Lowering
    分配内存偏移、生成 CommandPacket`"]

    G0 --> P1 --> P2 --> P3 --> P4 --> P5
```

---

## 2. 四类典型图优化 Pass

### 2.1 算子融合（Operator Fusion）

```mermaid
flowchart LR
    subgraph Before["融合前：3 次算子发射，2 次中间张量 HBM 读写"]
        B1["Add"] -- "写回/重读 HBM" --> B2["RMSNorm"] -- "写回/重读 HBM" --> B3["Quantize"]
    end
    subgraph After["融合后：1 次发射，中间数据保留于寄存器或片上 SRAM"]
        A1["Fused_Add_RMSNorm_Quant"]
    end
```

- 融合边界需受代价模型约束：过度融合可能导致寄存器溢出（Register Spill）、GPU 占用率下降或 NPU 双缓冲因 SRAM 不足退化为单缓冲。

### 2.2 算子拆分（SRAM Tiling / Splitting）

```mermaid
flowchart LR
    Big["`大尺寸 GEMM（4096×4096）
    超出 2MB 片上 SRAM 容量`"] --> T1["Tile(0,0) DMA + Cube"]
    Big --> T2["Tile(0,1) DMA + Cube"]
    Big --> T3["后续分块流水调度"]
```

### 2.3 布局传播与冗余消除（Layout Cancellation）

```mermaid
flowchart LR
    subgraph Before["局部独立决策：引入 2 次多余数据重排"]
        L1["GEMM1 (NZ)"] --> L2["NZ -> ND"] --> L3["ReLU (ND)"] --> L4["ND -> NZ"] --> L5["GEMM2 (NZ)"]
    end
    subgraph After["全局布局传播：逐元素算子支持 NZ 布局，冗余转换自动抵消"]
        R1["GEMM1 (NZ)"] --> R2["ReLU (NZ)"] --> R3["GEMM2 (NZ)"]
    end
```

### 2.4 图级量化改写（PTQ Lowering）

- 编译期离线完成常量权重对称/分组量化与 `FractalNZ` 布局重排。
- 图优化阶段根据目标阶段自动改写：`FP16 Linear` 降级为 `W4A16 FusedDequantGemm`（Decode）或 `Q -> W8A8 Gemm -> DQ`（Prefill）。

---

## 3. 主流 AI 编译器工具链分层定位

```mermaid
flowchart TD
    L_TOP["`高层计算图表示与优化（Graph Level）：图融合、布局优化、静态内存规划
    代表框架：XLA (HLO) / TVM (Relay, Relax) / MLIR (TOSA, StableHLO)`"]
    L_MID["`中层张量与循环调度（Tensor & Loop Level）：分块 Tiling、向量化、双缓冲
    代表框架：MLIR (Linalg, Affine, SCF) / TVM (TensorIR) / Triton`"]
    L_LOW["`底层目标代码生成（Codegen Level）：指令选择、寄存器分配、指令调度
    代表框架：LLVM IR -> PTX / x86 / 自研 NPU 目标指令集`"]

    L_TOP --> L_MID --> L_LOW
```

| 工具 | 核心定位 | 与 Runtime 开发的协作界面 |
|---|---|---|
| **XLA** | TensorFlow / JAX 生态整图编译器（基于 HLO） | 理解静态 Buffer Assignment 与整图融合策略 |
| **TVM** | 端到端张量编译框架（Relax 图层 + TensorIR 调度层） | 理解循环变换原语（Split / Reorder / Bind / CacheRead） |
| **MLIR** | 多级中间表示基础设施，支持自定义 Dialect 渐进 Lowering | 自研芯片工具链常用底座，负责从高层图逐步降级至硬件指令 |
| **Triton** | 面向 Block/Tile 粒度的 Python GPU Kernel 编程语言 | 快速原型化融合算子，自动管理 SharedMem 与合并访存 |
| **LLVM** | 通用编译器后端框架 | 执行指令选择、指令调度、寄存器分配并生成底层目标码 |

---

## 4. 仓库代码映射

- Milestone 3 图 IR 与 PassManager 规划：[src/ir/README.md](../../src/ir/README.md)、[src/compiler/README.md](../../src/compiler/README.md)
- 编译器生态独立实验区：[labs/compiler_ecosystem/README.md](../../labs/compiler_ecosystem/README.md)
