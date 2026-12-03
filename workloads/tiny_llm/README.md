# `workloads/tiny_llm/` — Minimal Llama/Qwen-Style LLM Inference Engine

Planned for **Milestone 4 (Sprint 4)**.

## Architecture (Decoder-Only Transformer)

```text
Token ID -> Embedding
  -> [ x N Layers ]
       ├─ Residual + RMSNorm
       ├─ Q / K / V Linear Projection (+ RoPE on Q, K)
       ├─ KV Cache Update (Contiguous -> Paged KV Cache BlockTable)
       ├─ GQA / MHA Attention (Prefill: Causal FlashAttn | Decode: KV-Scan)
       ├─ O Linear Projection + Residual
       ├─ RMSNorm
       └─ SwiGLU FFN (Gate/Up -> SiLU*Mul -> Down) + Residual
  -> Final RMSNorm -> LM Head -> Argmax / Top-K
```

## Key Experiments

1. **Prefill vs Decode Profiling**: Contrast arithmetic intensity, TTFT (Time-to-First-Token) vs TPOT (Time-Per-Output-Token), and Roofline placement.
2. **FP32 vs FP16 vs W8A16/W4A16 Decode**: Measure weight bandwidth reduction and accuracy drift (`Cosine Similarity`, `SNR`, token-match rate).
3. **Paged KV Cache**: Eliminate KV memory fragmentation across variable-length requests using fixed-size KV blocks + page table indirection.
4. **Cross-Backend Layer-by-Layer Co-Debug**: Compare every intermediate activation of `SimNPU` and `CUDA` against `CPU` golden reference; auto-bisect and dump failing op inputs + command packets.
