# L0-A 筑基：现代 C++ 底层内功（Runtime 必备）

> 一句话主旨：**写 Runtime 的 C++ 不是炫技语法，而是精准掌控“内存怎么排、对象何时死、多线程怎么零锁交互”。**

---

## 1. 内存对齐与伪共享（Alignment & False Sharing）

CPU 按 **64 字节（1 条 Cache Line）** 搬数据，NPU DMA 按 **256 字节** 搬数据。没对齐 = 多搬一次或直接报错。

```text
【结构体字段乱排：浪费空间】                   【按对齐从大到小排：紧凑！】
struct Bad  { char a; double b; char c; };    struct Good { double b; char a; char c; };
[a][xxxxxxx padding 7B][bbbbbbbb][c][xxxxxxx]  [bbbbbbbb][a][c][xxxxxx]
总计 24 字节！                                 总计 16 字节！

【多线程伪共享 False Sharing（高频性能杀手！）】
同一条 64B Cache Line:  [ 线程1修改 head | 线程2修改 tail | ...... ]
后果：两个核反复抢夺同一行 Cache 所有权，缓存疯狂失效！
解法：alignas(64) 把 RingBuffer 的 head 和 tail 隔开到不同 Cache Line！
```

---

## 2. RAII、移动语义与智能指针选型

Runtime 管理显存/NPU 内存最怕 **内存泄漏** 和 **重复释放**，核心全靠 RAII（构造拿资源，析构必释放）：

```mermaid
flowchart LR
    U["unique_ptr\n独占所有权 | 零额外开销\n适用：IDevice 设备对象"]
    S["shared_ptr\n共享引用计数 | 原子加减开销\n适用：Tensor 零拷贝共享 Buffer"]
    V["裸指针 / span\n只观察不拥有 | 零开销\n适用：热路径 Kernel 传参"]
```

| 机制 | 一句话直觉 | 避坑提醒 |
|---|---|---|
| **RAII** | 资源绑在对象寿命上，异常返回也不会漏释放 | 本仓库 `Buffer` 析构时自动调用设备专属 `deleter`（如 `cudaFree`） |
| **Move 移动语义** | 偷走指针并把旧对象置空，避免整块深拷贝 | 写移动构造/赋值一定要加 `noexcept`，否则 `std::vector` 扩容不敢用 Move |
| **热路径禁 `shared_ptr` 拷贝** | 每次拷贝都会触发 CPU 原子锁指令（慢） | 热循环内传 `const Tensor&` 或 `float*` 裸指针 |

---

## 3. 并发与无锁 RingBuffer 的内存序（Memory Order）

Host 往 RingBuffer 写指令包、硬件/消费者线程读指令包，是 Runtime 最经典的 **单生产者单消费者（SPSC）无锁队列**：

```mermaid
sequenceDiagram
    participant P as 生产者 (Host 写指令)
    participant M as RingBuffer 共享内存
    participant C as 消费者 (Worker/硬件)

    P->>M: 1. 普通写入 CommandPacket 数据
    P->>M: 2. tail.store(next, memory_order_release)
    Note over P,M: release 保证：1 绝不会被重排到 2 之后！
    C->>M: 3. tail.load(memory_order_acquire)
    Note over M,C: acquire 保证：4 绝不会被重排到 3 之前！
    C->>M: 4. 安全读取完整 CommandPacket
```

| 内存序 | 开销 | 一句话用法 |
|---|---|---|
| `relaxed` | 最低 | 仅保证原子性不保顺序（如单纯性能计数器 `cmd_count++`） |
| `acquire` / `release` | 中 | **无锁队列/标志位黄金搭档**：写数据后 `release`，读标志后 `acquire` |
| `seq_cst` | 最高 | 默认全局强一致，最不容易出错，不确定时先用它 |

---

## 4. C++ 底层调试与性能定位工具箱

| 工具 | 抓什么问题 | 怎么用 |
|---|---|---|
| **ASan (`-fsanitize=address`)** | 堆/栈越界、释放后使用（UAF）、内存泄漏 | 本仓库直接跑 `cmake --preset asan && ctest --preset asan` |
| **UBSan (`-fsanitize=undefined`)** | 整数溢出、空指针解引用、未对齐访问 | 已内置在 `asan` 预设中 |
| **TSan (`-fsanitize=thread`)** | 多线程 Data Race 数据竞争 | 测多线程 Allocator / Stream 调度时开启 |
| **`gdb` / `core dump`** | 段错误定位调用栈与寄存器现场 | `gdb ./bin` -> `bt`（看栈）、`p var`（打印变量） |

---

## 5. 对照本仓库代码（立刻看真代码）

- RAII + Move 语义 + 零拷贝共享 `Buffer`：[tensor.hpp](../../include/hrl/core/tensor.hpp)、[tensor.cpp](../../src/core/tensor.cpp)
- 256B DMA 对齐分配 `posix_memalign`：[sim_npu_device.cpp](../../src/backends/sim_npu/sim_npu_device.cpp)
- ASan + UBSan 预设配置：[CMakePresets.json](../../CMakePresets.json)
