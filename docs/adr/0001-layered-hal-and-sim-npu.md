# ADR-0001: Layered HAL with Three Complementary Backends (CPU Reference, CUDA, SimNPU)

- **Status**: Accepted
- **Date**: 2026-12-02

## Context

Building a learning & portfolio repository targeting AI compute chip Runtime roles poses a classic dilemma:
- Writing **CPU-only** code misses real heterogeneous execution semantics (H2D/D2H, async streams, shared memory, hardware bandwidth ceilings).
- Writing **CUDA-only** code ties every abstraction to NVIDIA's implicit-cache GPU model and omits the core realities of self-developed AI chips (explicit on-chip scratchpad SRAM, DMA engines, custom Matrix/Vector pipelines, RingBuffer command interfaces, and pre-silicon co-debug).
- Pulling in massive frameworks (PyTorch/TVM/ORT) hides the exact runtime mechanics we want to master and demonstrate.

## Decision

1. Keep the core library (`hrl_core`) **zero-dependency C++20** with a clean Hardware Abstraction Layer (`IDevice`, `Buffer`, `Tensor`, `CommandPacket`, `ExecutionStats`).
2. Implement **three backends** behind the same HAL:
   - **`CpuDevice`**: Always-available deterministic FP32 golden reference for functional parity checks.
   - **`SimNpuDevice`**: Functional + analytical cycle-approximate Virtual NPU modeling HBM<->SRAM tiling, double-buffered DMA/Cube execution, 256B DMA alignment, and explicit command packet logging.
   - **`CudaDevice`** (optional build flag `HRL_ENABLE_CUDA=ON`): Real NVIDIA GPU backend for real-hardware kernel benchmarking and async stream verification on local RTX 4060 Ti.
3. Build **observability & co-debug** (`ChromeTraceWriter` for Perfetto + `GoldenVerifier`) into the core layer from Day 1 rather than bolting them on later.

## Consequences

- **Positive**: Any operator, graph pass, or LLM workload built on top of `hrl_core` automatically runs on CPU Golden, Virtual NPU, and real CUDA GPU with automated numerical verification and Perfetto timeline generation.
- **Trade-off**: `SimNpuDevice` v0.1 uses an analytical cycle model rather than cycle-accurate RTL simulation, keeping execution fast enough for interactive testing and multi-layer LLM runs while still faithfully exposing Roofline, SRAM capacity, and DMA/Cube overlap dynamics.
