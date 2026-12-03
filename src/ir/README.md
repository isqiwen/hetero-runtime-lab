# `src/ir/` — Lightweight SSA Graph IR

Planned for **Milestone 3 (Sprint 3)**.

## Design Scope

A minimal, readable SSA DAG IR designed specifically to make graph transformations and hardware lowering transparent without pulling in multi-million-line framework dependencies:

- `TensorDesc`: `shape` (static or symbolic dim like `seq_len`), `dtype`, `layout`, `memory_space`.
- `Value`: single-assignment SSA edge with producer `(Node*, output_idx)` and consumer list.
- `Node`: `OpType`, `inputs`, `outputs`, typed attributes (`scale`, `zero_point`, `tile_m/n/k`, `fused_act`, `axis`).
- `Graph`: builder API, topological sort, structural verifier, pretty-printer (text IR dump), and JSON import/export.
