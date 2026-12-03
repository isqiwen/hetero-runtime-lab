# `src/ir/` — 轻量级 SSA 计算图中间表示

规划里程碑：**M3（图 IR 与编译优化）**。

## 设计范围

构建零外部依赖、结构清晰的 SSA 有向无环图（DAG）IR，使图优化与硬件 Lowering 过程保持可观测与可调试：

- `TensorDesc`：描述张量静态/符号维度（如 `seq_len`）、数据类型（`DType`）、数据布局（`Layout`）及存储空间（`MemorySpace`）。
- `Value`：单赋值 SSA 边，记录生产者 `(Node*, output_idx)` 与消费者引用列表。
- `Node`：包含 `OpType`、输入/输出 `Value` 列表及类型化属性（如 `scale`、`zero_point`、`tile_m/n/k`、`fused_act`、`axis`）。
- `Graph`：提供构图接口、拓扑排序、结构合法性校验、文本 IR 打印以及 JSON 序列化/反序列化。
