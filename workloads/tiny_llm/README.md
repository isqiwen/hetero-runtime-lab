# `workloads/tiny_llm/` — 极简 Decoder-Only LLM 推理引擎

规划里程碑：**M4（推理闭环与协同调试）**。

## 模型结构（Llama / Qwen 风格）

```text
Token ID -> Embedding
  -> [ x N Layers ]
       ├─ Residual + RMSNorm
       ├─ Q / K / V 线性投影（对 Q、K 施加 RoPE）
       ├─ KV Cache 更新（连续分配 -> Paged KV Cache BlockTable）
       ├─ GQA / MHA Attention（Prefill：Causal FlashAttention | Decode：KV 扫描）
       ├─ O 线性投影 + Residual
       ├─ RMSNorm
       └─ SwiGLU FFN（Gate/Up -> SiLU*Mul -> Down）+ Residual
  -> Final RMSNorm -> LM Head -> Argmax / Top-K
```

## 核心验证实验

1. **Prefill 与 Decode 剖析**：定量对比 TTFT、TPOT、算术强度及 Roofline 落点差异。
2. **低比特 Decode 评估**：对比 FP32 / FP16 / W8A16 / W4A16 的有效带宽与精度指标（Cosine Similarity、SNR、Token 一致率）。
3. **Paged KV Cache**：采用定长物理 Block 池与逻辑 Block Table 映射消除变长请求显存碎片。
4. **逐层跨后端协同调试**：将 `SimNPU`、`CUDA` 与 `CPU` 参考实现的逐层激活值自动比对，定位首个发散算子并转储输入张量与 `CommandPacket`。
