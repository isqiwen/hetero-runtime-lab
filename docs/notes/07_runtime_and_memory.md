# 07. Runtime 架构、指令调度与内存管理

核心目标：理解异构 Runtime 在软件栈中的职责边界、Host 与芯片的异步指令队列交互机制，以及动态内存池与静态内存规划的设计原理。

---

## 1. Runtime 在软件栈中的位置

```mermaid
flowchart TD
    M["AI 框架与模型定义（PyTorch / ONNX / Tiny-LLM）"]
    C["AI 编译器（图优化 / 算子融合 / 静态内存规划 / 代码生成）"]
    R["Runtime 层：设备管理、内存池、Stream/Event 同步、命令队列与算子分发"]
    D["内核驱动 Driver（ioctl / 内存映射 / RingBuffer Doorbell / 中断处理）"]
    H["算力芯片硬件（PCIe DMA / 片上 DMA / Cube / Vector / Sync）"]

    M --> C --> R --> D --> H
```

---

## 2. Host 与设备的异步指令交互（RingBuffer + Doorbell + Fence）

为避免 Host CPU 与硬件计算单元相互串行等待，Runtime 通常采用基于共享环形缓冲区（RingBuffer）的异步生产者-消费者模型：

```mermaid
sequenceDiagram
    participant Host as Host Runtime (CPU)
    participant RB as Command RingBuffer (共享队列)
    participant DMA as 芯片片上 DMA 引擎
    participant Cube as 芯片 Cube 矩阵引擎

    Host->>RB: 1. 写入指令序列 [DMA_LOAD, FENCE_SIG(1), GEMM, FENCE_WAIT(1)]
    Host->>RB: 2. 写 Doorbell 寄存器（更新队尾指针 Tail）
    Note over Host: Host 立即返回并继续准备后续任务
    RB->>DMA: 3. 硬件取指：从 HBM 搬运输入分块至 SRAM
    DMA->>Cube: 4. 搬运完成并触发 Fence(1) 信号
    RB->>Cube: 5. Cube 收到 Fence(1) 后立即启动矩阵计算
    Cube-->>Host: 6. 执行完成，更新完成状态或触发中断
```

**核心调度原语**：
- **Stream（执行流）**：逻辑上的有序命令队列。同一 Stream 内按提交顺序执行；不同 Stream 之间可硬件并发（如 H2D 与计算重叠）。
- **Event / Fence（同步栅栏）**：跨引擎或跨 Stream 的显式依赖原语。缺失同步会导致数据竞争，粒度过粗则会引入流水线气泡（Bubble）。
- **Command Buffer / Graph Replay**：将静态执行序列预先录制为命令缓冲，运行期单次触发 Doorbell，显著降低小算子的 Host 发射延迟。

---

## 3. 异构设备内存管理：缓存分配器与静态规划

原生 `cudaMalloc` 或驱动 `ioctl` 显存分配涉及内核态切换与全局锁，延迟通常在数十至数百微秒且易产生外部碎片。Runtime 通常结合以下两种机制：

| 策略 | 适用场景 | 核心实现 | 主要收益 |
|---|---|---|---|
| **缓存分配器（Caching Allocator）** | 动态 Shape、多请求并发推理服务 | 按 Size-Class 分桶缓存空闲块，支持块切分（Split）、相邻合并（Coalesce）及 256B 对齐 | 分配延迟降至亚微秒级，减少驱动调用 |
| **静态内存规划（Static Memory Planner）** | 固定计算图中间张量、片上 SRAM 空间 | 编译期分析张量生命周期区间，按偏移错峰复用同一块连续 Arena | 运行期零动态分配，峰值内存降低 40%–70% |

### 3.1 缓存分配器的关键机制：异步延迟释放（Deferred Free）

```mermaid
sequenceDiagram
    participant Host as Host 线程
    participant Pool as Caching Allocator
    participant Dev as 异步设备 Stream

    Host->>Dev: 提交 Kernel A（读取 Buffer X）
    Host->>Pool: Host 侧作用域结束，归还 Buffer X
    Note over Pool: 此时 Device 可能尚未执行完 Kernel A
    Pool->>Pool: 将 Buffer X 挂入延迟回收队列并绑定 Event(A)
    Dev-->>Pool: Kernel A 执行完毕，Event(A) 就绪
    Pool->>Pool: 将 Buffer X 正式放回空闲池供后续算子复用
```

### 3.2 静态内存规划原理（Liveness 生命周期区间复用）

假设计算图按拓扑序依次执行 `Op1 -> Op2 -> Op3 -> Op4`，各中间张量生命周期如下：

```text
内存偏移地址 (Offset)
  ^
  |  +-----------+                 +-----------+
  |  |  T2 (2MB) |                 |  T5 (2MB) |   <-- 复用 T2 的内存区间
  |  +-----------+                 +-----------+
  |  +---------------------+  +----------------+
  |  |      T1 (4MB)       |  |    T4 (3MB)    |   <-- 复用 T1 的内存区间
  |  +---------------------+  +----------------+
  |       +-----------+
  |       |  T3 (2MB) |
  |       +-----------+
  +-------+-----------+-------+----+-----------+---> 算子拓扑时间步
         Op1         Op2     Op3  Op4         Op5

  独立分配总需求：4 + 2 + 2 + 3 + 2 = 13 MB
  静态规划峰值：仅需 8 MB（节省 38% 空间，且运行期零动态分配）
```

---

## 4. 仓库代码映射

- 统一设备抽象与指令包定义：[device.hpp](../../include/hrl/hal/device.hpp)
- SimNPU 指令队列与周期仿真：[sim_npu_device.cpp](../../src/backends/sim_npu/sim_npu_device.cpp)
- Milestone 1 规划文档：[src/runtime/README.md](../../src/runtime/README.md)
