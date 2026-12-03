# `src/runtime/` — Runtime Memory, Scheduling & Execution Engine

Planned for **Milestone 1 (Sprint 1–2)**.

## Target Components

1. **Caching Device Allocator (`caching_allocator.{hpp,cpp}`)**
   - Size-class free list + block splitting/coalescing + DMA alignment (256B / 512B).
   - Tracks peak allocated bytes, reserved bytes, external fragmentation ratio, and cache hit rate.
2. **Static Memory Planner (`static_memory_planner.{hpp,cpp}`)**
   - Input: Topologically sorted Graph IR + tensor byte sizes + alignment requirements.
   - Algorithm: Tensor liveness analysis (`[first_def, last_use]`) + greedy/best-fit interval offset assignment.
   - Output: Peak SRAM/HBM arena size + static byte offset per intermediate tensor (crucial for NPU SRAM planning).
3. **Stream / Event Scheduler (`stream_scheduler.{hpp,cpp}`)**
   - Multi-stream async execution with fine-grained Event/Fence synchronization.
   - Supports H2D / Compute / D2H pipelining and command-buffer capture & replay to eliminate host dispatch overhead.
4. **Graph Executor (`graph_executor.{hpp,cpp}`)**
   - Binds compiled Executable / Command Stream + memory arena + runtime dynamic inputs (e.g., KV cache positions).
