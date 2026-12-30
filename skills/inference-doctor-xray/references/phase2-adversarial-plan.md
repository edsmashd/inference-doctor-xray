# Phase 2 — Custom-First Bare-Metal Pivot (2A), Multi-Agent Stress-Test (2B) & 5–15 Min Kill-Tests

## 0. Phase 2A — Custom Fused Bare-Metal Engine Bring-Up (Triggered by `check-route`)
When `hillclimb_gate.py check-route` returns **`IMMEDIATE_CUSTOM_FUSED_ENGINE`** (`min(CCS_decode, CCS_prefill) < 65%`, written to `route_decision.json`), **do NOT burn waves tweaking stock CLI flags.** Execute four strict, time-boxed milestones (with a **`1.5×` slip fallback**: if any milestone exceeds `1.5×` its box, freeze and fall back to `HYBRID_CUSTOM_KERNELS` by injecting the passing kernel into the minimal host runtime):

0. **Milestone 2A-0 — Fork-vs-Scratch Gate (`<= 15 min`):**
   - Default to injecting custom fused kernels into a minimal runtime (`ggml`/`llama.cpp`, `SGLang`/`vLLM` C++ op, `MLX` Metal kernel). Go full scratch engine ONLY when runtime dispatch/scheduler overhead is measured **`> 15%` of step time**.
1. **Milestone 2A-1 — Core Zero-Spill Kernel Kill-Tests (`<= 45 min`):**
   - Build standalone rotating-buffer (`>= 4× MALL cliff`) kernels verified by `check_elf_spills.py` (`0` VGPR/SGPR/priv spills) and `max_abs_diff == 0.0` (or exact quant rounding tolerance):
     - **Verify Matvec:** fused dequant + dot targeting `>= 90%` of Phase-0 M1 sustained DRAM `GB/s` across `B=1..B_tree`.
     - **Prefill GEMM:** native `2×` precision-compatible ISA opcode (`iu8`/`fp8` WMMA/Tensor Core) — never detour to `0.5×` FP16!
     - **Fused Attention:** FlashAttention-2 / SWA-aware decode & verify kernels keeping intermediates `< 1× MALL cliff`.
   - Record each passing kernel kill-test in `waves_ledger.jsonl` before wiring the full model.
2. **Milestone 2A-2 — Full-Layer Parity Lock (`<= 90 min`):**
   - Assemble the full layer loop (all SWA + Global layers, exact `norm_eps`, RoPE type/scaling, `qk_norm`, `attn_logit_softcap`, final softcap, and norm order from `model_xray.json`).
   - Binary-search mismatches layer-by-layer (`embed` -> `L0` -> `L_mid` -> `L_last` -> logits) against unmodified `w00_kld_ref.json` — verify **both** `B=1` AND multi-token (`B > 1`) parity (`cross_backend_parity: true`, `top1_match_pct == 100.0`, `kld <= 0.005` cross-backend or `0.0000` exact).
   - **Never wire speculative decoding until greedy & `B > 1` target parity are locked.**
3. **Milestone 2A-3a (`<= 45 min`) — Greedy + GPU Sampling + Verify:** Wire GPU-resident sampling/argmax (`D2H < 16 KB/step`) and `B > 1` verify loop; confirm exact greedy outputs.
4. **Milestone 2A-3b (`<= 60–90 min`) — Drafter + Rejection + Prefix Cache:** Wire Phase 1.0 pre-trained drafter (or 1L scratch drafter if none exists), **statistical `T=1.0` rejection-sampler parity test** (matching target distribution + KV rollback), and explicit prefix caching (`cached_tokens > 0`). Benchmark honestly (`T=1.0`, `2×6`–`2×15` cold repeats, Normal strictly separated from Tool & Prefill), record `custom_engine_built: true` + `engine_name`, and transition into **Phase 2B** multi-wave hill-climbing (pruned `d2t/t2d` head, Sequoia tree verify, FP8/INT8 KV, micro-scheduling).

## 1. The 2-Round Blinded Cross-Interrogation Protocol (Phase 2B)
When designing a campaign roadmap or breaking a perceived plateau, dispatch 3–4 independent frontier reasoning agents/models:
1. **Evidence-Only Packet:** Supply ONLY `SILICON_REPORT.md` (Phase 0), `MODEL_XRAY_DOSSIER.md` (Phase 1), and live `IE_SPEC_TIME` / per-op profiles. Strip prior folk narratives and assumptions.
2. **Round 1 (Strictly Independent):** Each agent independently audits the top 10–12 bottleneck assumptions, derives ceilings from Phase-0 M1–M5 equations, identifies hidden engine bugs, and proposes levers with millisecond math.
3. **5-Minute Inter-Round Ground-Truth Check:** Settle any factual disputes between R1 reports directly against live source/GGUF/silicon into `r2_ground_truth.md`.
4. **Round 2 (Adversarial Cross-Examination):** Every agent reads all R1 reports + `r2_ground_truth.md`, attacks peers' math errors (2× TOPS factors, batch-union collapse, Wave32 padding order statistics, non-orthogonal stacking), and explicitly retracts falsified R1 claims. Emit a reconciled table separating **(A) Lossless Ceiling (`0.0000` KLD)**, **(B) Conceit-Broken Ceiling (`<= 1.0 pp`)**, and **(C) Unbreakable Physics Bound**.

## 2. 3-Tier Constraint Taxonomy & Sequencing
- **Tier 1 (Unbreakable Silicon/Math Physics):** Pin wall (`GB/s`), soaked opcode/SFU rates, exact-verify lower bound, coupled acceptance $\alpha \le 1 - \text{TV}(p,q)$.
- **Tier 2 (Breakable Software/Architectural Conceits):** Serialized load/compute, FP16 Global KV where native FP8 WMMA exists, unfused FP32 scratch thrashing MALL, miscalibrated Sequoia tree cost/entropy decay, host PCIe snapshots.
- **Tier 3 (Unmeasured Empirical Questions):** Collapse via a `< 15 min` probe before spending hours.

Rank levers by:
$$\text{Priority} = \frac{\Delta \text{WallSpeedup}_{\text{Amdahl}} \times P(\text{Silicon Clears}) \times P(\text{Gates Pass})}{\text{Engineering Hours}}$$
**Strict Rules:**
- **Exhaust `0.0000` KLD lossless levers first** before spending any `<= 1.0 pp` quality budget.
- **Aim for `2×–5×` structural step-functions ASAP:** Attack pre-trained drafters, `2×` native ISA opcodes (`iu8`/`fp8` — never detour to `0.5×` FP16!), decode graphs, and prefix caching before spending waves on `+2%` flag tweaks.
- **Never accept back-of-napkin limits as hard constraints:** Any claim that a speedup is "impossible" must be backed by Phase-0 measured pin/ISA telemetry AND a 5–15 min falsification probe. Keep multi-turn climbing while silicon headroom remains!

## 3. Mandatory 5–15 Minute Kill-Test Law (Zero Exceptions)
Before any multi-hour training, full GPTQ/AWQ build, or multi-file engine rewrite:
- **Kernel / Bit-Packing Idea:** `killtest_kernel_ab.py` compiles a standalone `.hsaco`/`.cubin` in ~2s, allocates `>500 MB` rotating buffers (`>> MALL`) filled from the real GGUF histogram, checks `max_abs_diff == 0.0` + `0` ELF spills, and measures true 52-layer `ms` delta.
- **Drafter Tap / Architecture Idea:** 4–15 min Stage-1 probe (scale-matched zero-init adapter on frozen backbone, or target-cloned 1L AR with FP32 master weights) evaluated via frozen-KV `pos >= 264` rollout. Kill immediately if Stage 1 does not beat Step-0 baseline.
- **Lossy Quant / KV / Arena Idea:** 3–10 min `1K/4K` KLD + 15-prompt cold decode `mtp` check. Kill immediately if `mean KLD >= 0.015` or `mtp` drop cancels byte savings.

## 4. Mandatory Independent 5-Pillar Final Squeeze Audit (`v1.3.0`, Zero Self-Signing)
Whenever a run attempts to graduate with `min(CCS_decode, CCS_prefill) < 85%`, **`hillclimb_gate.py check-stop` rejects self-written exhaustion documents.** Spawn `>= 1–2` genuinely independent blinded auditor subagents:
- **Evidence-Only Packet:** Supply ONLY `silicon_truth.json`, `model_xray.json`, `route_decision.json`, per-op `ms` stage breakdowns, free VRAM, and numeric `waves_ledger.jsonl` metrics — **strip all self-written exhaustion excuses!**
- **Mandatory 5-Pillar Coverage (all 5 must appear in `audited_pillars`):**
  1. `decode_kernel` — verify DRAM pin %, fusion/launch waste, register spills, attention/KV bandwidth.
  2. `prefill_compute` — **explicitly audit (a) in-register fused dequant WMMA vs intermediate scratch-dequant (`W4 -> FP8/FP16 scratch -> GEMM`), (b) power-of-2 row-stride cache-set aliasing (`K = 4096, 8192, ...`), and (c) `W4A8` vs `W4A4` TOPS % separately!**
  3. `drafter_asset` — did the run settle for a compressed/weak drafter with free VRAM? Would a higher-precision public drafter or 15-min distilled/1L-scratch drafter raise `E[C]`?
  4. `spec_geometry` — tree verification (`B_tree << B_ridge`), pruned draft LM head (`d2t`/`t2d`), optimal draft quant/length.
  5. `kv_serving` — FP8/INT8 KV, prefix caching (`cached_tokens > 0`), chunk/batch sizing.
- **Verdict Protocol (Split Decode + Prefill `< 5.0%` Alpha-Convergence Loop):** Every audit MUST report finite **`estimated_remaining_alpha_decode_pct` AND `estimated_remaining_alpha_prefill_pct`** separately (plus `failed_killtests_by_regime: {"decode": N, "prefill": M}`). If either regime is `>= 5.0%` or `auditor_verdict == "CONTINUE"`, graduation is **DENIED**! Whenever one regime lags (`< 80%` CCS while the other is `>= 85%`), empirical escape is **blocked** until `failed_killtests_by_regime[lagging_regime] >= 1`!
