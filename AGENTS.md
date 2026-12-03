# AGENTS.md — Repository Engineering & Agent Guidelines

本文件定义 `hetero-runtime-lab` 的工程约束、构建测试约定及文档规范，供协作者与编码 Agent 统一遵循。

---

## 1. 项目定位与架构边界

- **核心定位**：面向异构算力芯片（CPU / GPU / 虚拟 NPU）的轻量级 C++20 AI Runtime、算子优化与工具链实验平台。
- **核心目录职责**：
  - `include/hrl/`：公共 C++20 头文件边界（`core/`、`hal/`、`profiler/`、`debug/` 及后续 `runtime/`、`ir/`、`compiler/`、`kernels/`）。
  - `src/`：核心实现与三类后端（`backends/cpu/`、`backends/sim_npu/`、`backends/cuda/`）。
  - `workloads/`：命令行程序（`cli/`）与端到端推理负载（`tiny_llm/`）。
  - `benchmarks/`：性能与基础硬件微基准（`bench_gemm`、`bench_foundations`）。
  - `tests/`：零外部依赖的单元测试与跨后端一致性集成测试（CTest）。
  - `tools/`：Python 离线分析与绘图脚本（`inspect_trace.py`、`plot_roofline.py`）。
  - `outputs/`：唯一允许写入运行产物的根目录（按 `traces/`、`benchmarks/`、`plots/`、`dumps/{commands,tensors}/`、`ir/` 分类归档）。
  - `labs/`：与主 C++ 构建解耦的编译器生态实验区（MLIR / Triton / LLVM）。
  - `docs/`：系统架构、路线图、知识体系导图与 01–11 专题技术笔记。

---

## 2. 依赖策略

- **核心库零第三方 C++ 依赖**：`hrl_core` 仅使用 C++20 标准库与系统可选组件（`OpenMP`、`CUDA Toolkit`），**禁止引入 Conan / vcpkg 等重型包管理器**。
- 测试框架继续使用轻量的 [tests/test_framework.hpp](tests/test_framework.hpp)。
- 仅在 M3（如 JSON 序列化）或 M4+ 确有需要时，再评估是否以单头文件或可选 CMake `FetchContent` 引入单个轻量依赖。

---

## 3. 构建、测试与环境约定

- **构建系统**：CMake >= 3.24 + Ninja + [CMakePresets.json](CMakePresets.json)，优先使用 [Makefile](Makefile) 快捷命令：
  - `make test`（默认 `PRESET=cuda-release`；无 GPU 使用 `make PRESET=release test`）
  - `make asan`（ASan + UBSan 内存与未定义行为检查）
  - `make foundations`（基础硬件微基准）
  - `make demo` / `make bench` / `make clean-outputs`
- **CUDA 工具链说明**：在 glibc >= 2.41（如 Debian 13）搭配 CUDA 12.4 环境下，`nvcc` 的 `cudafe++` 与系统 `mathcalls.h` 存在已知冲突。`cuda-release` 预设默认使用 Clang 19 原生编译 CUDA（`CMAKE_CUDA_COMPILER=clang++`），`cuda-nvcc-release` 供兼容 `nvcc` 的发行版使用。

---

## 4. C++ 编码与设计规范

- **标准与告警**：严格遵循 C++20，保持 `-Wall -Wextra -Wpedantic -Wconversion` 下零告警；格式遵循 [.clang-format](.clang-format)。
- **资源与错误处理**：
  - 设备内存一律采用 RAII（`Buffer` + 设备专属释放器）管理，移动操作标记 `noexcept`。
  - HAL 与 Runtime 公共接口返回 `hrl::Status` 错误码，不将 C++ 异常作为常规控制流或跨边界接口。
- **硬件语义显式化**：显式区分 `MemorySpace`（`Host` / `DeviceHBM` / `DeviceSRAM`）、`Layout`（含 `FractalNZ`）及对齐要求（如 64B Cache Line / 256B DMA）。
- **跨后端一致性**：任何新算子或图优化 Pass 必须通过 `GoldenVerifier` 与 `CpuDevice` 参考实现进行数值校验，并补充 CTest 用例。

---

## 5. 输出产物卫生（严格执行）

- **禁止向仓库根目录写入任何运行产物**（`.trace.json`、`.csv`、`.png`、`.bin`、`.ir` 等）。
- 所有 C++ 可执行程序与 Python 脚本的默认输出路径必须指向 `outputs/` 对应子目录，并自动创建缺失的父目录：
  - Trace -> `outputs/traces/`
  - Benchmark 数据 -> `outputs/benchmarks/`
  - 图表 -> `outputs/plots/`
  - 协同调试转储 -> `outputs/dumps/commands/` 与 `outputs/dumps/tensors/`
  - IR / 内存规划导出 -> `outputs/ir/`
- 验证任务结束后，如无明确保留需求，执行 `make clean-outputs` 清理临时产物。

---

## 6. 技术文档规范

- **风格要求**：保持客观、克制、准确的中文工程文档风格，**简洁易懂、多用图表少用大段文字**；禁止宣传体、简历/应试口吻及口语化/网络化表达。
- **Mermaid 规范**：
  - 仅使用通用受支持图类型（`flowchart`、`sequenceDiagram`、`classDiagram`、`stateDiagram-v2`）。
  - 含括号、冒号、斜杠等特殊字符的节点文本必须使用双引号包裹；多行节点统一使用 Mermaid 官方 Markdown String（``"`行1\n行2`"``，即双引号内嵌套反引号并直接真实换行），**禁止使用转义 `\n` 或 HTML 标签**（如 `<br>`、`<b>`）。
- **链接规范**：仓库内 Markdown 相互引用统一使用相对路径，并保证无失效链接。

---

## 7. 任务提交前自检清单

1. `make test` 与 `make asan` 全部通过且无新增编译告警。
2. 如改动 CUDA 后端，确认 `cuda-release` 预设编译与测试通过；同时确认 `PRESET=release`（无 CUDA）仍可独立通过。
3. 如改动文档，校验所有相对链接有效且 Mermaid 代码块不含 HTML 标签。
4. 确认仓库根目录无临时输出文件，`git status` 干净整洁。

---

## 8. Git 提交约定

- **自动本地提交**：每次完成一个完整任务并通过第 7 节自检清单后，自动执行本地 `git commit`（按任务拆分清晰粒度，不把未验证的半成品混入提交）。
- **提交信息格式**：遵循 Conventional Commits 规范（如 `feat:`、`fix:`、`refactor:`、`perf:`、`docs:`、`test:`、`chore:`），保持简明准确。
- **禁止自动推送**：除非用户明确要求，**不执行 `git push`**，远端推送由用户统一控制。
- **严禁提交运行产物**：提交前确认 `outputs/` 下的临时产物及根目录无意外追踪文件。
