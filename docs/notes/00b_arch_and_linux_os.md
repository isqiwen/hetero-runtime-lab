# L0-B 筑基：计算机体系结构与 Linux 系统底层

> 一句话主旨：**不懂 Cache、虚拟内存和用户态/内核态切换，就看不懂为什么 Runtime 要做内存池、锁页内存和 RingBuffer。**

---

## 1. CPU Cache 与局部性（为什么换个循环顺序快 5 倍？）

CPU 每次从内存取数据，不是只拿 4 字节，而是顺手把相邻的 **64 字节（16 个 float）** 一起搬进 L1 Cache：

```text
矩阵 B (按行存储):  [B00, B01, B02, ... B0F | B10, B11, ...]
                     └──── 1 条 Cache Line ────┘

【慢：i-j-k 顺序】内层按列读 B[p][j] -> 每步跳过一整行 -> 次次 Cache Miss！
【快：i-k-j 顺序】内层按行读 B[p][j] -> 连续吃完整条 Cache Line -> 空间局部性拉满！
```

| 局部性类型 | 含义 | Runtime / 算子里的体现 |
|---|---|---|
| **空间局部性** | 读了 `a[i]`，马上要读 `a[i+1]` | `i-k-j` 循环、GPU 合并访存、NPU `FractalNZ` 连续块 |
| **时间局部性** | 刚读过的块，马上还会反复用 | GEMM **Tiling 分块**（搬一次 Tile 反复算多次） |

---

## 2. 虚拟内存、页表与 Pinned Memory（锁页内存）

这是 **异构计算 H2D/D2H 拷贝** 最高频的基础面试题！

**问题**：为什么普通 `malloc()` 出来的内存，不能直接让 GPU/NPU 的 PCIe DMA 搬运？
因为普通内存是 **可换出/虚拟页分散的（Pageable）**，DMA 只认固定的物理地址，所以驱动被迫多拷贝一次！

```mermaid
flowchart LR
    subgraph Slow["普通 Pageable 内存 (malloc)：多走 1 次 CPU 拷贝！"]
        A1["用户态 Pageable 内存"] -- "CPU 被迫先拷一份" --> A2["驱动固定中转页\nStaging Buffer"] -- "PCIe DMA 搬运" --> A3["设备 HBM"]
    end
    subgraph Fast["锁页 Pinned 内存 (mlock / cudaMallocHost)：零中转直达！"]
        B1["锁死物理页的 Host 内存\n(不会被 OS 换出)"] -- "PCIe DMA 异步直达!\n且可与计算重叠" --> B2["设备 HBM"]
    end
```

- **代价**：锁页内存不能被 OS 交换到磁盘，申请太多会挤占系统物理内存，因此 Runtime 要用 **Pinned Memory Pool** 严格控制上限。

---

## 3. 用户态 Runtime 如何与内核驱动 / 芯片硬件通信？

每次系统调用（`syscall` / `ioctl`）都要切入内核态，耗时微秒级。高频下发算子必须 **绕开内核态**：

```mermaid
flowchart TD
    APP["用户态 Runtime (C++)"]
    IOCTL["低频控制面：ioctl() 系统调用\n用途：建上下文、申请大块显存、映射 RingBuffer"]
    MMAP["高频数据面：mmap() 内存映射\n把硬件 RingBuffer + Doorbell 寄存器直接映射到用户态地址空间！"]
    HW["算力芯片硬件"]

    APP -- "初始化时调用" --> IOCTL --> HW
    APP -- "每次发算子直接写内存 (纳秒级!)" --> MMAP --> HW
```

### 等待芯片完成：中断（Interrupt）vs 轮询（Polling）

| 方式 | 延迟 | CPU 占用 | 适用场景 |
|---|---|---|---|
| **硬件中断** | 较高（几~十几 us，需唤醒线程） | 低（等待时休眠） | 长耗时 Prefill / 多任务共享机器 |
| **用户态轮询 (Busy-Wait)** | **极低（百纳秒级）** | 占满 1 个 CPU 核 | 极致低延迟 **Decode** 推理 |

---

## 4. Linux 底层性能排错 5 条常用命令

| 命令 | 查什么 |
|---|---|
| `lscpu` / `numactl --hardware` | CPU 核心数、AVX2/FMA 指令集、NUMA 节点（跨 NUMA 访存和 PCIe 跨节点会掉带宽！） |
| `perf stat ./bin` | 硬件计数器：IPC、Cache Miss 率、分支预测失败率 |
| `perf top` / `perf record` | 实时抓 CPU 热点函数（定位 Host 调度瓶颈） |
| `nvidia-smi dmon -s pucm` | 实时看 GPU 利用率、显存带宽利用率、功耗与温度 |
| `top -H -p <pid>` | 看进程内每个线程的 CPU 占用，识别锁争用或忙等核 |

---

## 5. 对照本仓库代码

- 看 `i-k-j` 空间局部性实现：[cpu_device.cpp](../../src/backends/cpu/cpu_device.cpp)
- 看 PCIe H2D/D2H 与片上 DMA 分离建模：[sim_npu_device.cpp](../../src/backends/sim_npu/sim_npu_device.cpp)
