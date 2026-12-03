# 01. 现代 C++ 系统编程基础

核心目标：精确控制内存布局与对齐、对象生命周期及多线程无锁同步，避免 Runtime 热路径上的隐藏开销与内存错误。

---

## 1. 内存对齐与伪共享（Alignment & False Sharing）

CPU 以 **64 字节（1 条 Cache Line）** 为缓存一致性粒度，NPU DMA 通常要求 **256 字节** 对齐。未对齐会导致额外访存事务或触发硬件异常。

```text
【字段按任意顺序排列：填充字节较多】             【按对齐要求由大到小排列：布局紧凑】
struct Bad  { char a; double b; char c; };      struct Good { double b; char a; char c; };
[a][xxxxxxx padding 7B][bbbbbbbb][c][xxxxxxx]   [bbbbbbbb][a][c][xxxxxx]
总计 24 字节                                     总计 16 字节

【伪共享（False Sharing）】
同一条 64B Cache Line:  [ 线程 1 修改 head | 线程 2 修改 tail | ...... ]
现象：两个核心反复争夺同一缓存行所有权，导致缓存行持续失效（Cache Line Bouncing）。
解法：使用 alignas(64) 将高频并发写的字段（如 RingBuffer 的 head/tail）隔离至不同缓存行。
```

---

## 2. RAII、移动语义与智能指针选型

Runtime 管理异构设备内存时，依赖 RAII（资源获取即初始化）确保异常路径与正常路径均可确定性释放资源。

```mermaid
flowchart LR
    U["`unique_ptr
    独占所有权 | 零额外开销
    适用：IDevice 等单一所有权对象`"]
    S["`shared_ptr
    共享引用计数 | 原子计数开销
    适用：Tensor 零拷贝共享 Buffer`"]
    V["`裸指针 / span
    非拥有观察视图 | 零开销
    适用：热路径算子计算接口`"]
```

| 机制 | 核心原则 | 工程注意事项 |
|---|---|---|
| **RAII** | 将资源释放逻辑绑定至对象析构函数 | 本仓库 `Buffer` 析构时自动调用设备释放器（如 `std::free` / `cudaFree`） |
| **移动语义（Move）** | 转移底层资源指针并将源对象置空，避免深拷贝 | 移动构造与移动赋值应标记 `noexcept`，保证容器扩容时优先走移动路径 |
| **热路径引用计数控制** | 避免在高频循环中按值拷贝 `std::shared_ptr` | 热路径统一传递 `const Tensor&` 或原始数据指针 |

---

## 3. 并发与无锁 RingBuffer 内存序（Memory Order）

Host 写入指令包、设备或工作线程读取指令包，是典型的单生产者单消费者（SPSC）无锁队列场景：

```mermaid
sequenceDiagram
    participant P as 生产者 (Host 写入线程)
    participant M as RingBuffer 共享缓冲区
    participant C as 消费者 (Worker / 设备)

    P->>M: 1. 写入 CommandPacket 数据内容
    P->>M: 2. tail.store(next, memory_order_release)
    Note over P,M: release 屏障保证：步骤 1 不会被重排至步骤 2 之后
    C->>M: 3. tail.load(memory_order_acquire)
    Note over M,C: acquire 屏障保证：步骤 4 不会被重排至步骤 3 之前
    C->>M: 4. 读取完整的 CommandPacket 内容
```

| 内存序 | 同步开销 | 典型用途 |
|---|---|---|
| `memory_order_relaxed` | 最低 | 仅保证原子性，不约束指令重排（如独立统计计数器） |
| `acquire` / `release` | 中 | 生产者-消费者队列与状态标志位同步 |
| `memory_order_seq_cst` | 最高 | 全局顺序一致，默认选项，适用于正确性优先的非热路径 |

---

## 4. C++ 内存与并发检错工具

| 工具 | 检测目标 | 常用方式 |
|---|---|---|
| **ASan（`-fsanitize=address`）** | 堆/栈越界访问、释放后使用（UAF）、内存泄漏 | 执行 `make asan` 运行全量测试 |
| **UBSan（`-fsanitize=undefined`）** | 有符号整数溢出、空指针解引用、未对齐访存 | 已集成在 `asan` 构建预设中 |
| **TSan（`-fsanitize=thread`）** | 多线程数据竞争（Data Race） | 调试多线程内存池与调度器时开启 |
| **`gdb` / Core Dump** | 崩溃调用栈还原与寄存器状态检查 | `gdb ./bin` 后使用 `bt`、`frame`、`p` 定位现场 |

---

## 5. 代码对照与实验验证

- RAII、移动语义与零拷贝 `Buffer`：[tensor.hpp](../../include/hrl/core/tensor.hpp)、[tensor.cpp](../../src/core/tensor.cpp)
- 256B 对齐分配实现：[sim_npu_device.cpp](../../src/backends/sim_npu/sim_npu_device.cpp)
- 伪共享实机对比实验：运行 `make foundations` 查看 `Exp 1` 指标
