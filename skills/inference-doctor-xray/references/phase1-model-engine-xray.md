# Phase 1 — Zero-Assumptions Full Model, Weight & Engine X-Ray

Never trust model-card names (`"30B"`, `"UD-Q4_K_XL"`), HF config folklore, or assumed layer schedules. Inspect the exact on-disk checkpoint, in-VRAM repacked buffers, and a live `4-domain × 512-token (2,048 tok)` forward pass (`prose`, `code`, `pf1k`, `niah`) against a `Q8_0`/`FP16`/`BF16` master.

## 1. Static Checkpoint, Loader & Repack Forensics
- **True Topology Ledger:** Exact parameter count (`27.8548B` vs `"30B"`), layer-type schedule (`sliding_window_pattern` -> exact SWA vs Global NoPE counts), GQA ratio (`nh/nk`), rotary dims (`nrot`), pre-norm vs PeriNorm (`post_attention_norm`, `post_ffw_norm`) epsilons, `qk_norm` spectra, `logit_scale`, and `logit_softcap`.
- **Quantization Homogeneity:** Count exact bytes and tensor types (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F32`) across ALL matrices including `token_embd` and `output.weight`.
- **Engine Repack & Dead-VRAM Audit:** Log on-disk vs repacked VRAM bytes, measure **secondary repack KLD** (e.g., merging 32-elem sub-blocks into 256-elem superblocks), and flag unreferenced VRAM tables (e.g. `109.9 MB` selector tables uploaded when disabled).
- **Adapter & Drafter Layout:** LoRA rank & folded vs unfused runtime ops (`104` rank-1 `lora_b` vectors), exact 0-indexed vs 1-indexed/sentinel tap indices (`dflash.target_layers`), and **shortlist OOV % per domain** (especially random hex needles vs prose/code).

## 2. Dynamic Signal-Flow, Sensitivity & Structural Forensics
- **Per-Matrix Distribution & Stable Rank (`N_layers × 8`):** Weight RMS, `Max/RMS`, Kurtosis, **Stable Rank** ($\|W\|_F^2 / \|W\|_2^2$ -> auto-flag `SVD_INCOMPATIBLE` when high), real-activation output relative error, and LoRA relative output norm.
- **All-Layer Perturbation Map (`L = 0..N-1`):** $\|dA\|/\|x\|$, $\|dF\|/\|x\|$, $\cos(x_{\text{in}}, x_{\text{out}})$, and cumulative quant drift. Partition **Protected Anchors** (ALL Global layers, ALL drafter tap layers, entry/exit anchors) from low-perturbation middle-SWA layers.
- **Gating, Sparsity & Batch-Union Audit:** `attn_gate` mean & `% < 0.10`, `sink0`, `top4`, `effK`, `FFN dead%`, and **Tree-Verify Batch Union Active Superblock `%` at `T = 1, 16, 48`** (kills naive FFN-skip ideas instantly when union is `>99%`!).
- **Tap RMS & Lookahead Mutual-Information Probe:** Measure exact empirical activation RMS at every tap (`r_bar` vs post-norm `L51_norm` RMS!) and single-layer linear lookahead top-1 accuracy BEFORE changing drafter taps.
- **Global KV FP8 Probe:** Measure $K$/$V$ kurtosis and dynamic per-token-head FP8 E4M3 cosine/L2 error before coding FlashAttention FP8 kernels.

## 3. Per-Op GPU Profile (`T = 1, 16, 32, 64, 1024`) & Live Spec Telemetry
- Always log **clean unprofiled wall `ms`** alongside `IE_PROFILE=2` per-op totals (explicitly subtracting profiler event overhead).
- Compute effective `GB/s` and roofline `%` on every op class, including non-GEMM glue (unfused FP32 `gate_up`, `rmsnorm`, rank-1 `lora_b`).
- Capture live `IE_SPEC_TIME=1` at `T=1.0` & deployment `T`: `draft_ms`, `verify_ms`, `sample_ms`, **actual mean drafted nodes/step vs budget `B`**, $\alpha$, and `mtp`.
