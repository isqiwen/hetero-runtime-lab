# 系统架构图解 (`architecture.md`)

> 设计核心：**用最干净的零依赖 C++20 骨架，串起“模型 -> 图优化 -> Runtime 调度 -> 异构硬件 -> 协同排错”全链路。**

---

## 1. 全栈分层与数据流

```mermaid
flowchart TD
    M["模型输入：Tiny-LLM / JSON Graph / CLI"]
    IR["1. Graph IR：张量描述 + 拓扑校验"]
    PASS["2. PassManager：融合 / SRAM 拆分 / 布局消除 / PTQ 量化"]
    MEM["3. StaticMemoryPlanner：生命周期分析 -> HBM/SRAM 偏移复用"]
    CMD["4. CommandLowering：生成硬件 CommandPacket 指令流"]
    RT["5. Runtime Executor：内存池 + 多 Stream/Fence + Paged KV"]

    subgraph HAL["统一硬件抽象层 IDevice"]
        CPU["CPU Golden\n精度真值参考"]
        CUDA["CUDA Backend\nRTX 4060 Ti 实机"]
        NPU["SimNPU Backend\n虚拟自研 NPU 仿真"]
    end

    OBS["观测闭环：GoldenVerifier (Cosine/SNR) + Perfetto Tracer + Roofline"]

    M --> IR --> PASS --> MEM --> CMD --> RT --> HAL
    HAL --> OBS
```

---

## 2. 核心对象关系（`Tensor` / `Buffer` / `IDevice`）

```mermaid
classDiagram
    class Buffer {
        +void* data
        +size_t size_bytes
        +size_t alignment
        +DeviceType device
        +MemorySpace space
    }
    class Tensor {
        +shared_ptr~Buffer~ buffer
        +Shape shape
        +Strides strides
        +DType dtype
        +Layout layout
        +View(new_shape) Tensor
    }
    class IDevice {
        <<interface>>
        +Allocate(bytes, align, space)
        +CopyH2D(dst, src, bytes)
        +CopyD2H(dst, src, bytes)
        +Gemm(a, b, c, stats)
        +CommandLog()
    }
    Tensor --> Buffer : 零拷贝共享
    IDevice ..> Buffer : 分配与释放
    IDevice ..> Tensor : 执行算子
```

---

## 3. SimNPU 虚拟自研芯片内部模型

```mermaid
flowchart LR
    Host["Host Runtime\n提交 CommandPacket"] --> RB["RingBuffer\n指令队列 + Doorbell"]
    RB --> PCIE["PCIe DMA\n(~25 GB/s)"]
    RB --> DMA["片上 DMA\n(512 GB/s, 256B对齐)"]
    RB --> CUBE["Cube 矩阵核\n(16T FP32 / 64T FP16)"]
    RB --> VEC["Vector 向量核\n(Norm / RoPE / Act)"]
    RB --> SYNC["Sync 单元\n(Fence Signal/Wait)"]

    PCIE <--> HBM["片外 HBM"]
    DMA <--> HBM
    DMA <--> SRAM["片上 SRAM (2MB)\nPing / Pong 双缓冲"]
    SRAM <--> CUBE
    SRAM <--> VEC
    SYNC -. 跨引擎同步 .-> DMA
    SYNC -. 跨引擎同步 .-> CUBE
```

---

## 4. 三层软硬件协同验证闭环

| 验证层级 | 工具 / 模块 | 解决什么问题 |
|---|---|---|
| **1. 算子级真值校验** | `GoldenVerifier` (`src/debug/verifier.cpp`) | 检查 `max_abs`、`Cosine`、`SNR`、`worst_index` |
| **2. 指令流快照回放** | `IDevice::CommandLog()` (`CommandPacket`) | 复现单算子硬件下发参数（Shape、Tile、字节数、周期） |
| **3. 流水线与 Roofline** | `ChromeTraceWriter` + `inspect_trace.py` + `plot_roofline.py` | 区分 Host Launch 开销、DMA/Cube 气泡、算力/带宽瓶颈 |
