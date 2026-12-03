# `outputs/` — 运行产物目录规范

所有运行生成的性能追踪文件、基准测试数据、可视化图表、协同调试快照及 IR 转储文件统一存放于本目录。目录骨架与本说明纳入 Git 追踪，具体产物默认由 `.gitignore` 忽略。

---

## 目录结构

```mermaid
flowchart LR
    OUT["outputs/"] --> T["`traces/
    Perfetto 时间线 (.trace.json)`"]
    OUT --> B["`benchmarks/
    基准测试原始数据 (.csv / .json)`"]
    OUT --> P["`plots/
    可视化图表 (.png / .svg)`"]
    OUT --> D["`dumps/
    软硬件协同调试转储`"]
    OUT --> I["`ir/
    计算图 IR 与内存规划 (.ir / .dot)`"]
    D --> DT["`dumps/tensors/
    异常算子输入/输出张量快照`"]
    D --> DC["`dumps/commands/
    硬件 CommandPacket 指令流日志`"]
```

| 子目录 | 存放内容 | 推荐命名格式 | 生成入口 |
|---|---|---|---|
| `outputs/traces/` | Perfetto / Chrome Trace 时间线 | `<workload>_<shape>.trace.json` | `hrl_cli --trace ...` |
| `outputs/benchmarks/` | 基准测试原始结果表格 | `<suite>_<backend>.csv` | `bench_gemm` / `bench_foundations` |
| `outputs/plots/` | Roofline、加速比、内存占用图表 | `roofline_<device>.png` | `tools/plot_roofline.py` |
| `outputs/dumps/commands/` | 硬件指令队列反汇编日志 | `<op>_<shape>.cmd.txt` | `hrl_cli --cmd-dump ...` |
| `outputs/dumps/tensors/` | 逐层比对异常张量二进制快照 | `layer<id>_<op>_{ref,actual}.bin` | `GoldenVerifier` / `tiny_llm` |
| `outputs/ir/` | 优化前后计算图 IR 与内存偏移规划 | `<model>_{raw,opt}.ir` | `src/compiler/`（M3） |

---

## 清理方式

```bash
make clean-outputs
```
