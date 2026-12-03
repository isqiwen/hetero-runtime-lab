# L5 计算图 IR、优化 Pass 与 AI 编译器生态

> 一句话主旨：**编译器在“运行前”把算子拼好、切好、排好内存，让 Runtime 在“运行时”只管高速执行。**

---

## 1. 从模型到硬件指令流的编译流水线

```mermaid
flowchart LR
    G0["原始 Graph IR\n(SSA DAG)"]
    P1["Pass 1: 推导与清理\nShape/Layout + 常量折叠 + DCE"]
    P2["Pass 2: 算子融合\n省 HBM + 省 Launch"]
    P3["Pass 3: 算子拆分\n适配片上 SRAM 容量"]
    P4["Pass 4: 布局 & 量化\n消多余 Repack + W8A8/W4A16"]
    P5["Pass 5: 静态规划 & Lowering\n分配偏移 + 生成 CommandPacket"]

    G0 --> P1 --> P2 --> P3 --> P4 --> P5
```

---

## 2. 四大核心图优化 Pass 图解

### 2.1 算子融合（Operator Fusion）—— 砍掉中间 HBM 读写

```mermaid
flowchart LR
    subgraph Before["融合前：3 次 Launch，中间结果写回 HBM 2 次"]
        B1["Add"] -- "写/读 HBM" --> B2["RMSNorm"] -- "写/读 HBM" --> B3["Quantize"]
    end
    subgraph After["融合后：1 次 Launch，全程在寄存器/SRAM 完成"]
        A1["Fused_Add_RMSNorm_Quant"]
    end
```

> **负优化警惕**：融合过度会导致寄存器/SRAM 爆掉（Register Spill 或双缓冲退化），需要代价模型（Cost Model）卡上限。

### 2.2 算子拆分（Tiling / Splitting）—— 塞进片上 SRAM

```mermaid
flowchart LR
    Big["大 GEMM (4096×4096)\n装不进 2MB SRAM"] --> T1["Tile(0,0) DMA+Cube"]
    Big --> T2["Tile(0,1) DMA+Cube"]
    Big --> T3["... 流水线调度 ..."]
```

### 2.3 布局传播与消除（Layout Cancellation）

```mermaid
flowchart LR
    subgraph Before["局部各自转换：白白多搬 2 次数据"]
        L1["GEMM1 (NZ)"] --> L2["NZ -> ND"] --> L3["ReLU (ND)"] --> L4["ND -> NZ"] --> L5["GEMM2 (NZ)"]
    end
    subgraph After["布局传播后：ReLU 逐元素支持 NZ，中间转换直接抵消！"]
        R1["GEMM1 (NZ)"] --> R2["ReLU (NZ)"] --> R3["GEMM2 (NZ)"]
    end
```

### 2.4 图级量化改写（PTQ Lowering）

- 离线阶段：常量权重提前量化 + `FractalNZ` 离线重排（**零运行期开销**）。
- 图改写阶段：`FP16 Linear` -> `W4A16 FusedDequantGemm`（Decode）或 `Q -> W8A8 Gemm -> DQ`（Prefill）。

---

## 3. 面试加分项：LLVM / MLIR / TVM / XLA / Triton 分别管哪一段？

很多人搞混这些名字，看下面一张层次图立刻清晰：

```mermaid
flowchart TD
    L_TOP["高层计算图优化 (Graph Level)：融合 / 布局 / 静态内存 / 跨算子调度\n代表：XLA (HLO) / TVM Relay & Relax / MLIR (TOSA, StableHLO)"]
    L_MID["中层张量循环与分块 (Tensor & Loop Level)：Tiling / 向量化 / 双缓冲\n代表：MLIR (Linalg, Affine, SCF) / TVM TensorIR / Triton (Tile 级 DSL)"]
    L_LOW["底层指令与寄存器代码生成 (Codegen Level)：指令调度 / 寄存器分配 / 机器码\n代表：LLVM IR -> PTX / x86 / 自研 NPU ISA"]

    L_TOP --> L_MID --> L_LOW
```

| 工具 | 一句话定位 | 与 Runtime 工程师的关系 |
|---|---|---|
| **XLA** | TensorFlow / JAX 生态的整图编译器（HLO） | 理解整图融合与 Buffer Assignment 思想 |
| **TVM** | 经典端到端 AI 编译器（Relay/Relax + TensorIR 自动调优） | 学习 Schedule（Split/Reorder/Bind/CacheRead）思想 |
| **MLIR** | **现代 AI 芯片编译器的通用乐高底座**（多级 Dialect 渐进 Lowering） | 自研芯片团队最常用，用来把高层图逐级降到自研 NPU 指令 |
| **Triton** | 面向 Block/Tile 级的 Python GPU 算子编程语言 | 快速写融合算子原型（RMSNorm/FlashAttn），自动管 SharedMem/合并访存 |
| **LLVM** | 底层编译后端（指令选择、寄存器分配、指令调度） | 最终吐出目标芯片机器码或 PTX 的底层引擎 |

---

## 4. 本仓库对应位置

- Graph IR 与 PassManager 蓝图：[src/ir/README.md](../../src/ir/README.md)、[src/compiler/README.md](../../src/compiler/README.md)（Milestone 3 实现）
- 加分项实验区：[labs/compiler_ecosystem/README.md](../../labs/compiler_ecosystem/README.md)（本机已自带 `llvm-19-dev`）
