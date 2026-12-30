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

## 3. DRAM `bytes/step` Floor, `T_verify(B)` Curve & Per-Op CU-Utilization Sub-Profiler
- **Load-Time Warp-Repack Audit (`repack_overhead_pct`):** `phase1_model_xray.py` compares on-disk active bytes vs pure nominal quantized payload bytes (`GGML_NOMINAL_PAYLOAD_BPW`). Whenever block headers/scales/padding waste **`>= 8.0%`** bandwidth on memory-bound decode, a lossless load-time warp-aligned repack is flagged as a free, universal speedup!
- **Multi-Batch Zero-Overhead DRAM Floor (`verify_dram_floor_ms_by_b`):** Recorded automatically for `B ∈ {1, 2, 4, 8, 16, 32, 48, 64}` (accounting for MoE unique-expert union). Feeds directly into `check-stop`'s **DRAM `ms/step` hard-stop** (`floor_ms / measured_step_ms < 75%` blocks stop unless verified Final Squeeze clears decode!).
- **Mandatory 60-Second `T_verify(B)` Silicon Cost Curve (right after `Phase 2A-2`):** Measure actual clean unprofiled verify `ms` at `B = 1, 2, 4, 8, 16, 32, 48, 64` to pick optimal chain/tree budgets from real silicon latency (often `B=32/48` costs only `+1–2 ms` over `B=16` below `B_ridge`!).
- **Mandatory Per-Op CU-Utilization Decode Sub-Profiler (before prefill micro-tuning):** Log `(op, ms, grid_dim, % CUs active)` alongside clean unprofiled wall `ms` (`IE_PROFILE=2` adds event tax). **Any op using `< 50%` of GPU CUs and costing `> 3%` of step time is an automatic P0 fix** before spending consecutive waves micro-tuning prefill!
- Capture live `IE_SPEC_TIME=1` at `T=1.0` & deployment `T`: `draft_ms`, `verify_ms`, `sample_ms`, **actual mean drafted nodes/step vs budget `B`**, $\alpha$, and `mtp` (plus multi-length fuzz `{1, 7, 9, 33, 1025, 4097}` and `same_branch > 0` / `diverge == 0` prefix-cache tests).
