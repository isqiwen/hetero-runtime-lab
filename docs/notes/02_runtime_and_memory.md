# L2 Runtime 核心骨架：调度、指令接口与内存管理

> 一句话主旨：**Runtime 是“大管家”——管内存不碎片、管指令不停顿、管多引擎不打架。**

---

## 1. Runtime 在整套 AI 芯片软件栈中的位置

```mermaid
flowchart TD
    M["AI 框架 / 模型 (PyTorch / ONNX / Tiny-LLM)"]
    C["AI 编译器 (图优化 / 算子融合 / 静态内存规划 / 代码生成)"]
    R["Runtime 层 (本岗位核心)：设备管理 + 内存池 + Stream/Event + 命令队列 + 算子分发"]
    D["内核驱动 Driver (ioctl / 内存映射 / RingBuffer 门铃 / 中断)"]
    H["算力芯片硬件 (PCIe DMA / 片上 DMA / Cube / Vector / Sync)"]

    M --> C --> R --> D --> H
```

---

## 2. Host 与芯片是怎么“对话”的？（RingBuffer + Doorbell + Fence）

Runtime 不会每条算子都等芯片算完再发下一条（那样 CPU 和芯片互相干等），而是采用 **异步生产者-消费者模型**：

```mermaid
sequenceDiagram
    participant Host as Host Runtime (CPU)
    participant RB as Command RingBuffer (共享队列)
    participant DMA as 芯片 DMA 引擎
    participant Cube as 芯片 Cube 计算引擎

    Host->>RB: 1. 写入指令包 [DMA_LOAD, FENCE_SIG(1), GEMM, FENCE_WAIT(1)]
    Host->>RB: 2. 敲门铃 Doorbell (更新写指针 Tail)
    Note over Host: Host 立即返回，继续提交后续算子！
    RB->>DMA: 3. 硬件取指：搬运 Tile A/B 到 SRAM
    DMA->>Cube: 4. 搬完触发 Fence(1) 信号
    RB->>Cube: 5. Cube 收到 Fence(1)，立即开始矩阵乘
    Cube-->>Host: 6. 全部完成，更新完成标记 / 触发中断
```

**核心概念速记**：
- **Stream（流）**：逻辑上的指令顺序队列。同一 Stream 内按序执行；不同 Stream 可并发（如 Stream 0 做 H2D，Stream 1 做计算）。
- **Event / Fence（栅栏）**：跨引擎/跨 Stream 的“举手暗号”。少了它会产生 **数据竞争（还没搬完就开算）**；多了它会产生 **流水线气泡（Bubble）**。
- **Command Buffer / Graph Replay**：把一串指令提前录好，每次 Decode 只敲一次 Doorbell，把 Host 发射开销压到最低。

---

## 3. 为什么不能每次都调用 `malloc` / `cudaMalloc`？

直接向系统/驱动申请显存涉及 **内核态切换 + 全局锁 + 页表操作**，耗时长且易碎片化。Runtime 通常采用两套互补方案：

| 机制 | 适用场景 | 核心做法 | 收益 |
|---|---|---|---|
| **Caching Allocator（动态内存池）** | 动态 Shape、变长请求、推理服务 | 按 Size-Class 分桶缓存释放的块；支持 Split 切分与 Coalesce 合并；强制 256B 对齐 | 分配从 ~100us 降到 <1us |
| **Static Memory Planner（静态规划）** | 固定计算图中间激活值、**NPU 片上 SRAM** | 编译期分析每个 Tensor 的生命周期，错峰复用同一片偏移地址 | 运行期 **零分配**，峰值显存/SRAM 降 40%~70% |

### 3.1 动态内存池最隐蔽的坑：异步延迟释放（Deferred Free）

```mermaid
sequenceDiagram
    participant Host as Host 线程
    participant Pool as Caching Allocator
    participant Dev as 异步设备 Stream

    Host->>Dev: Launch Kernel A (读取 Buffer X)
    Host->>Pool: Host 侧代码结束，请求释放 Buffer X
    Note over Pool: 危险！此时 Device 还没算完 Kernel A！
    Pool->>Pool: 正确做法：挂入待回收队列 + 绑定 Event(A)
    Dev-->>Pool: Kernel A 完成，Event(A) 就绪
    Pool->>Pool: 此时才允许把 Buffer X 复用给 Kernel B
```

### 3.2 静态内存规划图解（Liveness + 偏移复用）

假设计算图依次执行 `Op1 -> Op2 -> Op3 -> Op4`，各中间 Tensor 生命周期如下：

```text
内存地址偏移 (Offset)
  ^
  |  +-----------+                 +-----------+
  |  |  T2 (2MB) |                 |  T5 (2MB) |   <-- 复用 T2 的空间！
  |  +-----------+                 +-----------+
  |  +---------------------+  +----------------+
  |  |      T1 (4MB)       |  |    T4 (3MB)    |   <-- 复用 T1 的空间！
  |  +---------------------+  +----------------+
  |       +-----------+
  |       |  T3 (2MB) |
  |       +-----------+
  +-------+-----------+-------+----+-----------+---> 执行时间步 (Op 拓扑序)
         Op1         Op2     Op3  Op4         Op5

  不复用总需求：4 + 2 + 2 + 3 + 2 = 13 MB
  静态规划峰值：仅需 8 MB（省 38% 空间，零运行期 malloc！）
```

---

## 4. 本仓库对应位置

- 指令包与设备抽象：[device.hpp](../../include/hrl/hal/device.hpp)
- SimNPU 指令队列模拟：[sim_npu_device.cpp](../../src/backends/sim_npu/sim_npu_device.cpp)
- 下一步实战（Milestone 1）：在 [src/runtime/README.md](../../src/runtime/README.md) 中实现 `CachingAllocator`、`StaticMemoryPlanner` 和 `StreamScheduler`。
