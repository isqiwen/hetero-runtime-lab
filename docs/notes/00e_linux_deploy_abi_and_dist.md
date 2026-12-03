# L0-E 筑基：Linux 动态库部署、C ABI 边界与多卡并行基础

> 一句话主旨：**写得跑是一回事，交付给外部框架/不同编译器能稳定链接部署、能扩展到多卡，才是工程级 Runtime。**

---

## 1. Linux 编译链接与 `.a` / `.so` 部署排错

```mermaid
flowchart LR
    SRC["源码 (.cpp)"] -- "预处理 + 编译" --> OBJ["目标文件 (.o)"]
    OBJ -- "ar 打包" --> A["静态库 (.a)\n代码直接塞进可执行文件\n体积大、无运行时缺库风险"]
    OBJ -- "ld -shared" --> SO["动态库 (.so)\n运行时由 ld.so 动态加载\n热更新友好、但怕版本冲突!"]
```

### Linux 部署现场高频排错 4 条命令

| 现场报错 | 排查命令 | 常见根因与解法 |
|---|---|---|
| `error while loading shared libraries: libxxx.so: cannot open` | `ldd ./hrl_cli` | 找不到 `.so` -> 配 `RPATH` (`-Wl,-rpath,$ORIGIN`) 或 `LD_LIBRARY_PATH` |
| `undefined reference to ...` / 链接找不到符号 | `nm -D -C libhrl.so \| grep Gemm` | 库顺序错了、缺 `-l` 依赖、或 `extern "C"` 与 C++ 修饰名不匹配 |
| 不同机器跑直接 `SIGSEGV` / `GLIBC_2.38 not found` | `readelf -d` / `strings lib.so \| grep GLIBC_` | 编译机 glibc 版本高于部署机 -> 在低版本容器/工具链构建发布包 |
| 两个依赖库里塞了不同版本同名符号导致静默踩坑 | `nm -D` + `-fvisibility=hidden` | **默认隐藏内部符号**，只显式导出公共 API（`__attribute__((visibility("default")))`） |

---

## 2. 为什么芯片 Runtime SDK 对外必须用 `extern "C"`？（C ABI 铁律）

看看 NVIDIA `libcudart.so`、昇腾 `libascendcl.so`、ONNX Runtime C API——**内部全用现代 C++ 写，对外一律暴露纯 C 接口！**

```mermaid
flowchart LR
    subgraph Bad["直接暴露 C++ 类/STL 跨 .so 边界 (高危!)"]
        B1["调用方 GCC 11 + libstdc++"] -- "std::string 内存布局不同\nName Mangling 不同\n异常跨 .so 崩溃!" --> B2["芯片 SDK GCC 14 .so"]
    end
    subgraph Good["工业标准：内部 C++20 + 边界 C ABI (稳定 10 年!)"]
        G1["C++ / Python ctypes / Rust / Go"] -- "extern C + 不透明句柄 hrl_device_t*\n+ 整型错误码 hrl_status_t" --> G2["libhrl_runtime.so\n(内部自由用 C++20)"]
    end
```

**Runtime API 设计 3 条铁律**：
1. **不透明指针（Opaque Handle）**：对外只给 `typedef struct hrl_device* hrl_device_t;`，内部字段随便改也不破坏 ABI。
2. **错误码代替跨边界异常**：C++ 异常绝不能穿过 `extern "C"` 边界，统一返回 `Status` / 错误码。
3. **谁分配谁释放**：SDK 创建的对象必须由 SDK 提供 `hrl_destroy_xxx()` 释放，防止两端堆管理器不一致崩溃。

---

## 3. 多卡分布式推理基础（1 张图分清 DP / TP / PP）

单卡放不下 70B 大模型或吞吐不够时，怎么把模型拆到多张 GPU / NPU 上？

```mermaid
flowchart TD
    subgraph DP["DP 数据并行 (每卡存完整模型)"]
        D1["卡0: 完整模型 <- 请求1"]
        D2["卡1: 完整模型 <- 请求2"]
    end
    subgraph TP["TP 张量并行 (单层权重按列/行切分)"]
        T1["卡0: 算左半权重"] <-- "每层 2 次 AllReduce!\n要求高带宽 NVLink/HCCS" --> T2["卡1: 算右半权重"]
    end
    subgraph PP["PP 流水线并行 (按层切分)"]
        P1["卡0: Layer 0~15"] -- "传激活值 (通信小)\n但有流水线 Bubble" --> P2["卡1: Layer 16~31"]
    end
```

| 并行策略 | 切什么 | 通信开销 | 核心收益 | 典型场景 |
|---|---|---|---|---|
| **DP (数据并行)** | 切请求 / Batch | 几乎为 0 | 线性提 **总吞吐** | 单卡能装下模型 |
| **TP (张量并行)** | 切单层 GEMM 权重 | **高（每层 2 次 AllReduce）** | **降低单请求延迟** + 拆显存 | 机内高速互联（NVLink / 芯片高速 SerDes） |
| **PP (流水线并行)** | 切网络层数 | 低（点对点传激活） | 跨机扩显存 | 跨机器部署超大模型 |

> **Runtime 视角的核心优化**：把 `AllReduce` 通信拆成小块（Chunked），放进独立通信 Stream 与下一块 GEMM **计算通信重叠（Compute-Comm Overlap）**，原理与片上 DMA/Cube 双缓冲完全同源！

---

## 4. 动手运行全部 L0 基础微实验

```bash
# 一键在本地 14700K + RTX 4060 Ti 实测：伪共享 / Cache局部性 / 浮点陷阱 / CUDA合并访存与Bank冲突
make foundations
```
