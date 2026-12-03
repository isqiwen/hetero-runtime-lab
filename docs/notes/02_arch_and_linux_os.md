# 02. 计算机体系结构与 Linux 系统基础

核心目标：理解缓存局部性、虚拟内存页管理以及用户态与内核态通信机制，建立底层性能分析与驱动交互的工程直觉。

---

## 1. CPU Cache 与局部性原理

CPU 访问主存时以 **64 字节（16 个 FP32）** 为单位加载整个缓存行（Cache Line）。数据访问顺序直接决定缓存命中率：

```text
矩阵 B（行主序存储）:  [B00, B01, B02, ... B0F | B10, B11, ...]
                       └──── 1 条 Cache Line ────┘

【i-j-k 顺序】内层按列访问 B[p][j]，相邻迭代地址跨度为整行长度，缓存未命中率高。
【i-k-j 顺序】内层按行顺序访问 B[p][j] 与 C[i][j]，充分利用单条 Cache Line 数据。
```

| 局部性类型 | 定义 | 在 Runtime 与算子中的体现 |
|---|---|---|
| **空间局部性** | 访问某地址后，近期大概率访问其相邻地址 | `i-k-j` 循环重排、GPU 合并访存、NPU `FractalNZ` 块布局 |
| **时间局部性** | 近期访问过的数据很快会被再次使用 | GEMM 分块（Tiling），将数据载入片上存储后多次复用 |

---

## 2. 虚拟内存与锁页内存（Pinned Memory）

在异构系统中，设备 PCIe DMA 只能基于固定的物理页地址执行直接内存访问。操作系统默认的 `malloc` 分配的是可分页内存（Pageable Memory），物理页可能被换出或迁移，因此驱动在 H2D/D2H 时必须经过一次中转拷贝：

```mermaid
flowchart LR
    subgraph Slow["可分页内存 (malloc)：引入一次额外的 CPU 中转拷贝"]
        A1["用户态 Pageable 内存"] -- "CPU 拷贝至中转页" --> A2["`驱动固定中转缓冲区
        Staging Buffer`"] -- "PCIe DMA 传输" --> A3["设备 HBM"]
    end
    subgraph Fast["锁页内存 (mlock / cudaMallocHost)：DMA 直接异步传输"]
        B1["`锁定物理页的 Host 内存
        (禁止操作系统换出)`"] -- "PCIe DMA 直达（可与计算重叠）" --> B2["设备 HBM"]
    end
```

- **工程权衡**：锁页内存会减少操作系统可调度物理内存，过量申请可能引起系统整体性能下降，因此 Runtime 通常维护受限容量的 Pinned Memory Pool。

---

## 3. 用户态 Runtime 与内核驱动交互机制

系统调用（`syscall` / `ioctl`）存在用户态与内核态上下文切换开销。高性能 Runtime 通常将控制面与数据面分离：

```mermaid
flowchart TD
    APP["用户态 Runtime (C++)"]
    IOCTL["`低频控制面：ioctl() 系统调用
    用途：上下文初始化、大块显存映射、创建命令队列`"]
    MMAP["`高频数据面：mmap() 内存映射
    将硬件 RingBuffer 与 Doorbell 寄存器映射至用户态`"]
    HW["算力芯片硬件"]

    APP -- "初始化阶段调用" --> IOCTL --> HW
    APP -- "算子提交直接写内存 (纳秒级)" --> MMAP --> HW
```

### 同步等待机制：中断（Interrupt）与轮询（Polling）

| 机制 | 唤醒延迟 | CPU 占用 | 适用场景 |
|---|---|---|---|
| **硬件中断** | 较高（数微秒至十余微秒，涉及线程调度） | 低（等待期间线程休眠） | 长耗时计算任务或多租户共享环境 |
| **用户态轮询（Polling）** | 极低（百纳秒级） | 持续占用单个 CPU 核心 | 对端到端延迟极度敏感的 Decode 阶段 |

---

## 4. Linux 底层性能剖析常用命令

| 命令 | 观测内容 |
|---|---|
| `lscpu` / `numactl --hardware` | CPU 拓扑、SIMD 指令集支持、NUMA 节点分布（避免跨 NUMA 访存与跨节点 PCIe 传输） |
| `perf stat ./bin` | 统计 IPC、Cache Miss 率、分支预测失败率等硬件事件 |
| `perf top` / `perf record` | 采样定位 CPU 热点函数与 Host 调度开销 |
| `nvidia-smi dmon -s pucm` | 监控 GPU 计算利用率、显存带宽利用率、功耗与温度 |
| `top -H -p <pid>` | 观察进程内各线程负载分布，辅助排查锁争用与忙等核 |

---

## 5. 代码对照与实验验证

- `i-k-j` 空间局部性参考实现：[cpu_device.cpp](../../src/backends/cpu/cpu_device.cpp)
- PCIe 传输与片上 DMA 独立周期建模：[sim_npu_device.cpp](../../src/backends/sim_npu/sim_npu_device.cpp)
- `i-j-k` 与 `i-k-j` 实机对比：运行 `make foundations` 查看 `Exp 2` 指标
