# 系统架构说明

本项目采用零外部依赖的 C++20 核心架构，围绕“计算图表示 -> 编译优化 -> 运行时内存与调度 -> 异构设备执行 -> 协同观测验证”组织各模块边界。

---

## 1. 分层数据流

```mermaid
flowchart TD
    M["模型与负载：Tiny-LLM / JSON Graph / CLI"]
    IR["1. Graph IR：张量描述、拓扑排序与合法性校验"]
    PASS["2. PassManager：算子融合 / SRAM 拆分 / 布局优化 / 量化改写"]
    MEM["3. StaticMemoryPlanner：生命周期分析与静态内存偏移复用"]
    CMD["4. CommandLowering：生成硬件 CommandPacket 指令序列"]
    RT["5. Runtime Executor：缓存分配器 / 多 Stream 与 Fence / Paged KV Cache"]

    subgraph HAL["统一硬件抽象层 IDevice"]
        CPU["`CPU 后端
        FP32 参考基准`"]
        CUDA["`CUDA 后端
        GPU 实机执行`"]
        NPU["`SimNPU 后端
        虚拟 NPU 功能与周期仿真`"]
    end

    OBS["观测与验证：GoldenVerifier (Cosine/SNR) + Perfetto Tracer + Roofline"]

    M --> IR --> PASS --> MEM --> CMD --> RT --> HAL
    HAL --> OBS
```

---

## 2. 核心类型与接口边界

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
    Tensor --> Buffer : 共享内存引用
    IDevice ..> Buffer : 设备内存管理
    IDevice ..> Tensor : 算子执行
```

- `Buffer`：采用 RAII 管理底层内存并绑定设备专属释放器，记录容量、对齐粒度、设备类型及存储空间（`Host` / `DeviceHBM` / `DeviceSRAM`）。
- `Tensor`：持有 `std::shared_ptr<Buffer>` 与视图元数据（`Shape`、`Strides`、`DType`、`Layout`、`byte_offset`），支持零拷贝 `View()` 操作。

---

## 3. SimNPU 虚拟加速器模型

```mermaid
flowchart LR
    Host["`Host Runtime
    提交 CommandPacket`"] --> RB["`RingBuffer
    命令队列与 Doorbell`"]
    RB --> PCIE["`PCIe DMA
    (~25 GB/s)`"]
    RB --> DMA["`片上 DMA
    (512 GB/s, 256B 对齐)`"]
    RB --> CUBE["`Cube 矩阵单元
    (16T FP32 / 64T FP16)`"]
    RB --> VEC["`Vector 向量单元
    (Norm / RoPE / Act)`"]
    RB --> SYNC["`Sync 同步单元
    (Fence Signal/Wait)`"]

    PCIE <--> HBM["片外 HBM"]
    DMA <--> HBM
    DMA <--> SRAM["`片上 SRAM (2MB)
    Ping / Pong 双缓冲`"]
    SRAM <--> CUBE
    SRAM <--> VEC
    SYNC -. 跨引擎同步 .-> DMA
    SYNC -. 跨引擎同步 .-> CUBE
```

---

## 4. 三层协同验证机制

| 验证层级 | 对应组件 | 验证目标 |
|---|---|---|
| **算子数值一致性** | `GoldenVerifier`（`src/debug/verifier.cpp`） | 检查 `max_abs`、`max_rel`、`Cosine Similarity`、`SNR (dB)` 与最大误差索引 |
| **硬件指令快照** | `IDevice::CommandLog()`（`CommandPacket`） | 记录下发引擎、分块维度、搬运字节数与仿真周期，辅助问题复现 |
| **时间线与瓶颈分析** | `ChromeTraceWriter`、`inspect_trace.py`、`plot_roofline.py` | 定位 Host 发射开销、DMA/Cube 流水气泡及算力/带宽瓶颈 |
