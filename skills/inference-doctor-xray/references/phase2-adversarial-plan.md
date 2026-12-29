# Phase 2 — Multi-Agent Hand-in-Glove Stress-Test Planning & 5–15 Min Kill-Tests

## 1. The 2-Round Blinded Cross-Interrogation Protocol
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
