# ADR-0001：采用分层 HAL 与三互补后端架构（CPU / CUDA / SimNPU）

- **状态**：已采纳（Accepted）
- **日期**：2026-12-02

## 背景

在构建异构计算 Runtime 实验平台时，单一后端难以完整覆盖 AI 芯片底层软件的关键问题：

- 仅实现 **CPU 后端**，无法体现异构内存拷贝（H2D/D2H）、异步执行流、片上共享内存及设备带宽墙等真实特征。
- 仅实现 **CUDA 后端**，容易局限于 GPU 的隐式硬件 Cache 编程模型，难以覆盖自研 AI 加速器特有的显式片上 SRAM 管理、独立 DMA 引擎、RingBuffer 指令接口及流片前软硬件协同仿真需求。
- 直接依赖重型深度学习框架，则会掩盖内存池、静态内存规划、指令下发等核心底层机制。

## 决策

1. 核心库 `hrl_core` 保持**零外部依赖的 C++20 实现**，通过统一硬件抽象层（`IDevice`、`Buffer`、`Tensor`、`CommandPacket`、`ExecutionStats`）隔离设备差异。
2. 在同一 HAL 下并行维护**三类互补后端**：
   - **`CpuDevice`**：常驻可用的确定性 FP32 参考实现，作为跨后端数值一致性校验基准。
   - **`SimNpuDevice`**：功能与解析周期混合仿真器，建模 HBM 与片上 SRAM 分块、256B DMA 对齐、DMA/Cube 双缓冲调度及指令队列日志。
   - **`CudaDevice`**（通过 `HRL_ENABLE_CUDA=ON` 可选开启）：真实 GPU 执行后端，用于实机 Kernel 优化与异步执行验证。
3. 在 v0.1 阶段即内建观测与校验基础设施（`ChromeTraceWriter` 与 `GoldenVerifier`），确保后续每个算子与图优化 Pass 均可自动完成精度比对与时间线分析。

## 影响与权衡

- **收益**：上层算子、图优化 Pass 与推理负载一次编写即可在 CPU 参考后端、虚拟 NPU 与真实 CUDA GPU 上统一运行与对比验证。
- **权衡**：`SimNpuDevice` v0.1 采用解析周期模型而非周期精确的 RTL 仿真，以换取快速的交互式迭代与多层级模型验证能力，同时仍能准确反映 Roofline 瓶颈、SRAM 容量约束与 DMA/计算重叠规律。
