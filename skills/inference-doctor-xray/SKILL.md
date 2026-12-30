---
name: inference-doctor-xray
description: "Inference Doctor w/X-Ray v1.4.0 — Autonomous multi-wave, multi-hour LLM/VLM inference hill-climbing campaign across bare-metal GPU silicon, weights, custom fused engines, quantization, KV compression, and speculative decoding. Enforces Phase 0 bare-metal silicon X-Ray + M5 barrier/WMMA NaN probe, Phase 1 full weight/layer/engine X-Ray (repack overhead + B=1..64 DRAM floor), check-route Custom-First Pivot, DRAM ms/step hard-stop (<75% blocks stop), Option 3 regime-balanced wave quotas (>=4 decode + >=4 prefill out of >=12, excl. infra), OS priority hygiene (gpu_guard check-env/--priority high), hash-chain + wall-clock anti-gaming guards, independent 5-pillar Final Squeeze (<5% decode & prefill alpha, no unwired #1 drafter excuse), dual T=0.0 + T=1.0 cert, and atomic graduation."
---

# Inference Doctor w/X-Ray (`inference-doctor-xray` v1.4.0)

**Autonomous Multi-Wave, Multi-Hour Bare-Metal Optimization Goal:** Push LLM/VLM inference to verified physical silicon limits (`>= 85%` split-regime **Ceiling Capture Score `CCS`** on **both** Decode *and* Prefill, **`>= 75%` physical DRAM `ms/step` efficiency**) through a relentless, regime-balanced multi-wave campaign (**default floor: `>= 12` qualifying waves [`>= 4` decode + `>= 4` prefill, excluding `infra`/smoke] and `>= 2.5` active GPU hours** unless true `>= 85%` dual-regime saturation is verified earlier). **Do NOT stop after a quick 60–90 minute stock-engine flag pass or spam one regime!**

> *Credits:* Interleaved `A/B/A` noise control, Day-1 serving levers, serialized GPU queue/memory watchdog pattern, and clean-build reproducible publishing checks incorporate ideas with credit from **0xSero** ([`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)).

## State-Machine Router (Mandatory Execution Order)

Check workspace state with `scripts/hillclimb_gate.py status --workdir <dir>` and memory/lock safety with `scripts/gpu_guard.py` before acting:

| Condition | Mandatory Phase | Reference to Read First |
|---|---|---|
| `silicon_truth.json` missing or GPU/driver changed | **Phase 0: Bare-Metal Silicon X-Ray** (`M1–M5` post-soak) | `references/phase0-silicon-xray.md` |
| `model_xray.json` missing or checkpoint/quant/drafter changed | **Phase 1: Full Model, Weight & Engine X-Ray** + `w00` Golden Oracle (`w00_kld_ref.json`) | `references/phase1-model-engine-xray.md` |
| Before wave planning, engine choice, or Wave 1 | **Phase 1.0: Public Asset Recon & `check-route` Custom-First Routing Gate** | `references/frontload-levers.md` |
| `check-route` returns `IMMEDIATE_CUSTOM_FUSED_ENGINE` (`min CCS < 65%`) | **Phase 2A: Custom Fused Bare-Metal Engine** (stop stock flag tweaks immediately!) | `references/phase2-adversarial-plan.md` |
| Planning Phase 2B waves, hitting a plateau, or running overnight | **Phase 2B: Blinded Multi-Agent Stress-Test & Kill-Test Hill-Climb** | `references/phase2-adversarial-plan.md` |
| Any candidate wave ready to evaluate or certify | **Phase 3: Wave-0 Anti-Hallucination & Honest Gates** | `references/phase3-honest-gates.md` |
| Executing single-lever AB/ABA loop, stopping, or promoting | **Phase 4: Interleaved `A/B/A` Climb, Floor-Enforced Saturation Stop & Atomic Promotion** | `references/phase4-loop-graduation.md` |
| Before designing ANY kernel, quant, drafter, or arena wave | **Anti-Patterns Pre-Flight Check** (19 concrete traps) | `references/anti-patterns-registry.md` |

---

## Core Laws (Never Violate)

1. **Law 0 — Measure Bare Metal First (`Phase 0`):** Never trust vendor boost TFLOPS, 2× sparse marketing claims, or OS launch-tax folklore. Run a 45–60 s full-TDP thermal soak followed by M1 (cache/MALL cliff & DRAM), M2 (soaked ISA opcode TOPS + `WMMA:VALU` + SFU), M3 (load/compute overlap & occupancy cliffs using $B_{\text{ridge}} = \frac{b \cdot P_{\text{sust}} \cdot 1000}{16 \cdot BW_{\text{sust}}}$), M4 (staged K-loop ablation), and M5 (graph capture, sync, and `D2D` vs `H2D`/`D2H` link probe).
2. **Law 1 — X-Ray Exact Weights, `w00` Oracle & Public Asset Recon (`Phase 1` & `1.0`):** Parse the GGUF/checkpoint directly for true param count, exact SWA vs Global schedule, quant homogeneity, and active bytes. Capture unmodified `w00` golden reference logits (`w00_kld_ref.json`). Check Hugging Face & upstream repos for existing pre-trained drafters (`DFlash-2`, `EAGLE-3`, `MTP`) so any engine design incorporates them from Day 1. **Never detour to a `0.5×` opcode once Phase 0 proves a `2×` native opcode (`iu8`/`fp8`) exists!**
3. **Law 2 — Immediate Custom-First Pivot (`check-route`, Minutes `15–20`):** Run `hillclimb_gate.py check-route` right after Phase 0 + 1 + `w00` + Phase 1.0 drafter check. It computes **tamper-resistant** X-Ray ceilings directly from `silicon_truth.json` + `model_xray.json` (using hardware DRAM verify floor, never bloated stock `step_ms`, and blocking sandbagged ceilings `< 85%` of physics floor):
   - **`min(CCS_decode, CCS_prefill) < 65%` → `IMMEDIATE_CUSTOM_FUSED_ENGINE`:** **STOP stock CLI flag tweaking immediately (max 2 stock waves solely for oracle/drafter verification)** and go straight into **Phase 2A: Custom Fused Bare-Metal Engine**:
     - *Milestone 2A-1 (`<= 45 min`):* Standalone zero-spill core kernel kill-tests (`>= 90%` DRAM verify matvec, best-opcode WMMA prefill, fused FA2/SWA).
     - *Milestone 2A-2 (`<= 90 min`):* Full-layer custom forward pass parity-locked to `w00_kld_ref.json` (`KLD == 0.0000` or `<= 0.005` cross-backend).
     - *Milestone 2A-3 (`<= 60 min`):* Wire pre-trained / 1L-scratch drafter + GPU-resident sampling/rejection + prefix cache, benchmark honestly, record `custom_engine_built: true`.
   - **`65% <= min CCS < 75%` → `HYBRID_CUSTOM_KERNELS`:** Build targeted fused kernels/extensions for the lagging regime.
   - **`min CCS >= 75%` → `STOCK_ENGINE_HILLCLIMB`:** Stock runtime is already near silicon peak (e.g., H100 + TRT-LLM/SGLang); hill-climb drafters, scheduling, and micro-kernels without rewriting the engine.
4. **Law 3 — Split-Regime `CCS`, Mandatory Campaign Floor & Hard No-Stock-Graduation Lock (`Phase 2B` & `4`):**
   - Report **both** `ccs_decode_pct` and `ccs_prefill_pct` separately; gates enforce **`min(ccs_decode_pct, ccs_prefill_pct)`** so a fast regime cannot hide a neglected one!
   - **Hard Custom-Engine Pivot Lock:** If `min CCS < 65%` and `custom_engine_built == false`, **`hillclimb_gate.py check-stop` refuses graduation (`should_stop = False`)** — overriding Breaker 1, Breaker 2, and `remaining_clear_paths == 0`!
   - **Mandatory Campaign Floor & Option 3 Regime-Balanced Wave Quotas (`v1.4.0`):** Commit to **`>= 12` qualifying non-`BASE` waves (`regime ∈ {decode, prefill, both}`; `infra` & non-canonical smoke probes excluded) with `>= 4` decode/both AND `>= 4` prefill/both, AND `>= 2.5` active GPU hours** (or `4` total / `>= 2` each / `0.5 h` ONLY if `min CCS >= 75%`; per-regime quota auto-waived when that regime is already `>= 85%` CCS). Emits `regime_imbalance_alert` after `> 3` consecutive single-regime waves while the opposite regime lags `< 75%` CCS!
   - **DRAM `bytes/step` & `ms/step` Hard-Stop (`v1.4.0`):** `phase1_model_xray.py` and `check-route` persist `repack_overhead_pct` (`>= 8%` triggers lossless load-time warp-repack) and `verify_dram_floor_ms_by_b` (`B=1..64`). `check-stop` hard-blocks graduation (`decode_step_bw_hard_floor`) when `floor_ms / measured_step_ms < 75%` unless an independent 5-pillar Final Squeeze receipt (or `custom_pivot_veto`) clears decode.
   - **Hash-Chain, Wall-Clock & Kill-Test Anti-Gaming (`v1.4.0`):** `check-stop` verifies ledger SHA-256 chain integrity (`exit 1` if tampered), checks claimed active GPU hours against wall-clock timestamp span, requires real logged `KILL` waves (or `failed_killtest_wave_ids`) for `empirical_exhaustion_escape`, and refuses `EXHAUSTED` when a `> 5%` Phase 1.0 drafter winner is unwired without a kill-test/exclusion (`phase10_winner_unwired`).
   - **Drafter vs Target Precision Decoupling & Dynamic Shortlists (`v1.4.0`):** Under exact rejection sampling, aggressive drafter quantization (`Q4`/`Q3`/pruning) is `0.0000` target KLD; optimize purely for `E[C] / step_ms`. Prefer **dynamic core + prompt-injected tail draft vocab shortlists** when `vocab >= 64K`. Run a 60s `D0-Parity` logit check on custom drafter loaders + 60s `T_verify(B)` cost curve + per-op CU-utilization decode sub-profiler (`< 50%` CUs & `> 3%` step time = P0 bug) before tuning prefill!
   - **Mandatory Repeated Independent 5-Pillar Final Squeeze Audits (Separate `< 5.0%` Decode & Prefill Alpha, No Self-Signing!):** Below `85%` dual-regime `CCS`, **`check-stop` REJECTS self-written exhaustion audits**. Spawn `>= 1–2` independent blinded auditor subagents (evidence-only packet, stripping self-written excuses) covering **ALL 5 pillars (`decode_kernel`, `prefill_compute`, `drafter_asset`, `spec_geometry`, `kv_serving`)**. Repeat **audit → 15-min kill-test → implement → re-audit** until independent auditors sign **`auditor_verdict: "EXHAUSTED"`** with **BOTH `estimated_remaining_alpha_decode_pct < 5.0%` AND `estimated_remaining_alpha_prefill_pct < 5.0%`** (plus **`failed_killtests_by_regime[lagging_regime] >= 1`** when one regime is `< 80%` CCS while the other is `>= 85%`!).
   - **Mandatory Dual-Temperature Certification:** Every certification wave (`is_certification_wave: true`) MUST report **BOTH greedy (`T=0.0`) AND stochastic (`T=1.0`, `>= 2` cold repeats)** normal geomean throughput!
   - **True Dual-Regime Saturation Bypass:** Only bypasses the floor & Final Squeeze gate when **`min(ccs_decode, ccs_prefill) >= 85%`** AND `remaining_clear_paths == 0` AND dynamic target is met (`R_phys >= 3.0× -> max(3.0×, 0.80×R_phys)`; `1.5–3.0× -> 0.85×R_phys`; `< 1.5× -> 0.90×R_phys`).
   - **Post-Floor 3-Breaker Circuit Breaker:** (1) 2 consecutive `KEEP` waves `< +3.0%` at `min CCS >= 75%` → graduate; (2) 3 consecutive orthogonal kills (post-custom if required) w/ `0` open paths → graduate; (3) 4 consecutive waves / `>= 4.0` GPU hrs `< +5.0%` while `min CCS < 85%` → freeze coding & run a 10-min `blind-council` paradigm audit!
5. **Law 4 — Immutable Wave-0 Quality, `A/B/A` Noise Control & Honesty Gates (`Phase 3`):**
   - `E0`: `check_elf_spills.py` -> **0 VGPR/SGPR spills across 100% of production kernels**.
   - `D0`: `eval_drafter_noleak.py` -> **frozen-KV held-out rollout strictly at `pos >= 264`**.
   - `Q1`: **Lossless `mean KLD == 0.000000`**; **Lossy `mean KLD < 0.015`**.
   - `Q2`: **BFCL v3 `>= base - 1.0 pp`** with **`0` invalid JSON & `0` raw header leaks**.
   - `Q3`: **100% full-context RULER** up to max context + concurrent `N × ctx` soak (`>= 1.5 GiB` VRAM headroom).
   - `Q4`: **GSM8K + Paired HumanEval (`<= 1.0 pp` drop)**.
   - `P0`: **Textbook sustained `output_tokens / wall_seconds`**; strictly separate **Normal** from **Tool Calling** & **Prefill**; verify borderline/surprising wins via **interleaved `A/B/A`** (`hillclimb_gate.py check-aba`, `>= 6` samples per leg, `<= 3%` secondary regression cap).
6. **Law 5 — OS Priority Hygiene, Serialized Safe Execution & Reproducible Promotion (`Phase 4`):** Check `gpu_guard.py check-env` (blocks `BelowNormal`/`Idle` priority drag of `7–15%`) and guard every GPU run with `gpu_guard.py run --priority high` (lockfile + host RAM/VRAM floor); enforce `tool_invalid_json == 0` / `tool_raw_leaks == 0` on every `KEEP` wave; never chain KLD against prev wave (always immutable `w00`); change one causal lever per wave; auto-revert failures into `waves_ledger.jsonl`; graduate ONLY after `check-stop` returns `should_stop: true`, `CERTIFIED=True`, `publish_audit.py` (`diff-launch` + `scan-secrets`), and `promote_atomic.py` SHA-256 rollback bundle.

## Quick CLI Workflow

```bash
# 1. Initialize workspace & verify host RAM/VRAM + OS priority safety (no BelowNormal drag!)
python scripts/hillclimb_gate.py init --workdir ./hc_run --gpu-id 1
python scripts/gpu_guard.py check-env --min-free-ram-gib 2.0 --min-free-vram-gib 1.5
python scripts/gpu_guard.py run --priority high --lock-file ./hc_run/gpu1.lock -- <cmd>

# 2. Phase 0 & 1: Bare-Metal Silicon X-Ray + Byte-Exact GGUF Forensics
python scripts/phase0_silicon_xray.py --workdir ./hc_run --gpu-id 1
python scripts/phase1_model_xray.py --gguf /path/to/model.gguf --workdir ./hc_run

# 3. Phase 1.0: Tamper-Resistant Routing Gate (Stock vs IMMEDIATE_CUSTOM_FUSED_ENGINE)
python scripts/hillclimb_gate.py check-route --workdir ./hc_run \
  --stock-decode-tps 33.0 --stock-prefill-tps 800.0 --best-drafter-ec 2.8 --drafter-min-ms 3.0

# 4. Pre-Wave Guard, 0-Spill ELF Check, Dynamic Target & Campaign Stop Gate
python scripts/check_elf_spills.py --hsaco build/kernels.hsaco --readelf llvm-readelf
python scripts/hillclimb_gate.py check-wave --workdir ./hc_run --wave w01 --killtest kt_w01.json
python scripts/hillclimb_gate.py check-target --workdir ./hc_run --regime decode --wave0 33.0 --ceiling 165.0 --current 78.0
python scripts/hillclimb_gate.py check-aba --input aba_w01.json
python scripts/hillclimb_gate.py check-stop --workdir ./hc_run

# 5. Pre-Publish Audit & Atomic Promotion (only after should_stop=true & CERTIFIED=True)
python scripts/publish_audit.py scan-secrets --root ./release_bundle
python scripts/publish_audit.py diff-launch --bench-config bench.json --launch-config launch.json
python scripts/promote_atomic.py --cert cert_summary.json --live-dir /srv/prod --backup-dir /srv/rollbacks
```
