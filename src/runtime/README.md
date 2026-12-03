# `src/runtime/` — 运行时内存管理与异步调度

规划里程碑：**M1（运行时核心）**。

## 目标组件

1. **缓存设备分配器（`caching_allocator.{hpp,cpp}`）**
   - 基于 Size-Class 的空闲块缓存，支持块切分（Split）、相邻块合并（Coalesce）与 256B/512B 对齐。
   - 支持异步执行流下的延迟回收（Deferred Free），统计峰值占用、碎片率与缓存命中率。
2. **静态内存规划器（`static_memory_planner.{hpp,cpp}`）**
   - 输入：拓扑排序后的计算图 IR、各中间张量字节数与对齐要求。
   - 算法：张量生命周期分析（`[first_def, last_use]`）与区间偏移分配（Greedy / Best-Fit）。
   - 输出：连续 Arena 峰值大小及各中间张量固定偏移，支持片上 SRAM 与 HBM 规划。
3. **异步执行流与事件调度器（`stream_scheduler.{hpp,cpp}`）**
   - 支持多 Stream 并发与细粒度 Event/Fence 同步，实现 H2D / Compute / D2H 流水重叠。
   - 支持命令缓冲录制与回放（Command Buffer Capture & Replay），降低 Host 发射开销。
4. **计算图执行器（`graph_executor.{hpp,cpp}`）**
   - 绑定编译生成的指令流、静态内存 Arena 与运行期动态输入（如 KV Cache 位置参数）。
