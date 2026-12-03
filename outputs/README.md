# `outputs/` — 统一运行产物目录

> 所有运行生成的 Trace、基准数据、可视化图表、调试快照与 IR 导出全部归档于此，**绝不污染仓库根目录**，且运行产物默认被 `.gitignore` 忽略（仅保留本说明与目录骨架）。

---

## 目录结构与查找规范

```mermaid
flowchart LR
    OUT["outputs/"] --> T["traces/\nPerfetto 时间线 (*.trace.json)"]
    OUT --> B["benchmarks/\n性能原始数据 (*.csv, *.json)"]
    OUT --> P["plots/\n可视化图表 (*.png, *.svg)"]
    OUT --> D["dumps/\n软硬件协同调试快照"]
    OUT --> I["ir/\n图 IR 与内存规划导出 (*.ir, *.dot)"]
    D --> DT["dumps/tensors/\n失败算子输入/输出 Tensor"]
    D --> DC["dumps/commands/\n硬件指令流 CommandLog 反汇编"]
```

| 子目录 | 存放内容 | 命名建议 | 对应生成工具 |
|---|---|---|---|
| `outputs/traces/` | Perfetto / Chrome Trace 时间线 | `<workload>_<shape>.trace.json` | `hrl_cli --trace ...` |
| `outputs/benchmarks/` | 性能微基准与对比原始表格 | `<suite>_<backend>.csv` | `bench_gemm --out ...` |
| `outputs/plots/` | Roofline、加速比、内存占用图 | `roofline_<device>.png` | `tools/plot_roofline.py` |
| `outputs/dumps/commands/` | 硬件 `CommandPacket` 指令流转储 | `<op>_<shape>.cmd.txt` | `hrl_cli --cmd-dump ...` |
| `outputs/dumps/tensors/` | 协同调试坏算子 Tensor 快照 | `layer<id>_<op>_{ref,actual}.bin` | `GoldenVerifier` / `tiny_llm` |
| `outputs/ir/` | 优化前后 Graph IR 与内存布局图 | `<model>_{raw,opt}.ir` | `src/compiler/` (M3) |

---

## 一键清理运行产物

```bash
find outputs -type f ! -name 'README.md' ! -name '.gitkeep' -delete
```
