# Phase 4 — Single-Lever AB Loop, Empirical Saturation Stop & Atomic Graduation

## 1. Dual-GPU Isolation & Single-Lever AB Discipline
- **Hardware Isolation:** Certified production stays untouched on **GPU 0 (`:8080`)**. All builds, microbenchmarks, kill-tests, and certification runs execute exclusively on **GPU 1 (`:8089`)**.
- **One Causal Lever per Wave:** Never bundle untested knobs into a multi-change soup. Measure each single lever against the live baseline in the same thermal session.
- **Multi-Repeat `T=1.0` & Interleaved `A/B/A` Confirmation *(0xSero noise discipline)*:** Because `T=1.0` stochastic sampling and thermal boost swing `±5–12%`, confirm decode candidates on **`2 × 15` (`30` cold prompts) at `T=1.0`**, **`1 × 15` at deployment `T`**, and/or **interleaved `A/B/A` (`control -> candidate -> control`, `>= 6` samples per leg)** via `scripts/hillclimb_gate.py check-aba` (must beat BOTH flanking controls and regress no secondary metric by `> 3%`).
- **Serialized GPU Lock, OS Priority & Host Isolation *(0xSero safety discipline)*:** Serialize every GPU job through `scripts/gpu_guard.py run --priority high --lock-file <lock>`, run `gpu_guard.py check-env` before benchmarking (blocks `BelowNormal`/`Idle` priority drag of `7–15%` and checks host RAM + `>= 1.5 GiB` VRAM headroom), enforce same-GPU-index comparisons, and keep sibling GPUs idle during certification & `A/B/A`.
- **Automatic Revert & Negative-Knowledge Ledger:** Any wave failing a gate, regressing a domain, or delivering `< +1.0%` confirmed gain for non-trivial complexity is automatically reverted and appended to `waves_ledger.jsonl` with `decision`, `metrics`, and `failure_mechanism`.

## 2. Split-Regime `CCS`, Mandatory Campaign Floor & Hard No-Stock-Graduation Lock
Use `hillclimb_gate.py check-route`, `check-target`, and `check-stop` to enforce a relentless multi-wave, multi-hour campaign anchored to measured silicon:
- **Split-Regime `CCS` (Pareto-Consistent Single Config):** Always log `ccs_decode_pct` and `ccs_prefill_pct` separately; gates evaluate `min(ccs_decode_pct, ccs_prefill_pct)` on a **single `KEEP` config** (never `KILL` waves, never cross-wave max-mixing!).
- **Anti-Deadlock Escape Hatches (Post-Floor, Auditable Only):**
  - `custom_pivot_veto` (`blind_council_doc` + `amdahl_upside_x < 1.25`) → graduates labeled `STOCK_CAPPED_BY_ROI` when a full rewrite is objectively not worth the latency upside.
  - `blind_council_exhausted_receipt` (**INDEPENDENT only — never self-signed!** Requires non-`self` `independent_auditor_ids`, ALL 5 `audited_pillars`: `["decode_kernel", "prefill_compute", "drafter_asset", "spec_geometry", "kv_serving"]`, **BOTH `estimated_remaining_alpha_decode_pct < 5.0` AND `estimated_remaining_alpha_prefill_pct < 5.0` + `auditor_verdict: "EXHAUSTED"` + `failed_killtests >= 1`**, plus `failed_killtests_by_regime[lagging_regime] >= 1` whenever one regime lags `< 80%` CCS while the other is `>= 85%`!).
- **DRAM `bytes/step` & `ms/step` Hard-Stop (`v1.4.0`):** `phase1_model_xray.py` and `check-route` persist `verify_dram_floor_ms_by_b` (`B=1..64`) and `repack_overhead_pct` (`>= 8%` flags lossless load-time warp-repack). `check-stop` hard-blocks graduation (`decode_step_bw_hard_floor`) if `dram_step_floor_ms / measured_step_ms < 75.0%` unless an independent 5-pillar Final Squeeze receipt (or `custom_pivot_veto`) explicitly clears decode.
- **Option 3 Regime-Balanced Wave Quotas (`v1.4.0`):** Tag every wave `regime ∈ {decode, prefill, both, infra}` (`infra` and non-canonical smoke probes are excluded from `qualifying_waves_completed`). Default floor requires **`>= 12` qualifying waves (`>= 4` decode/both AND `>= 4` prefill/both) AND `>= 2.5` active GPU hours** (`>= 2` each for `already_opt`; auto-waived for any regime already `>= 85%` CCS). Emits `regime_imbalance_alert` after `> 3` consecutive single-regime waves while the opposite regime lags `< 75%` CCS (or `decode_step_bw_underutilized`).
- **Hash-Chain, Wall-Clock & Kill-Test Anti-Gaming Guards (`v1.4.0`):** `check-stop` verifies `prev_entry_sha256 -> entry_sha256` across the ledger (`exit 1` if tampered), rejects impossible `wave_active_gpu_hours` (`> wall_elapsed_hours * 1.15 + 0.50h`), requires logged `KILL` waves (or `failed_killtest_wave_ids`) for `empirical_exhaustion_escape`, and blocks `EXHAUSTED` when `phase10_winner_unwired=true` lacks a kill-test/exclusion!
- **Canonical `bench_suite_id` Lock & `W4A8` vs `W4A4`:** Set `bench_suite_id` on `BASE` and every certified `KEEP` wave; smoke probes with a different ID never inflate certified `CCS`/speedup. Default 4-bit prefill ceilings use `W4A8` (`iu8`/`fp8`); `iu4` requires explicit `int4_w4a4_lossy`.
- **Anti-Ceiling-Sandbagging:** Pass `--workdir` to `check-target` and use `check-route` so ceilings derive straight from `silicon_truth.json` + `model_xray.json` (manual ceilings `< 85%` of the physics floor are rejected).
- **True Dual-Regime Saturation Bypass:** Graduate early **only** when **`min(ccs_decode_pct, ccs_prefill_pct) >= 85%`** AND `remaining_clear_paths == 0` AND dynamic target is met (never pad fake waves once truly saturated!).
- **Hard Custom-Engine Pivot Lock:** If `min CCS < 65%` and `custom_engine_built == false`, **`check-stop` refuses graduation (`should_stop: false`)** — overriding Breaker 1, Breaker 2, and `remaining_clear_paths == 0`. Pivot immediately into Phase 2A!
- **Mandatory Campaign Floor:** Default **`>= 12` non-`BASE` waves AND `>= 2.5` active GPU hours** (`4` waves / `0.5 h` ONLY if `baseline_already_optimized: true`). Before the floor is met, Breaker 1/2 **cannot** stop the run — they trigger a 10-min `blind-council` paradigm pivot instead!
- **Dynamic Target Tiers (vs unmodified Wave-0 base):** `R_phys >= 3.0× -> max(3.0×, 0.80×R_phys)`; `1.5×–3.0× -> 0.85×R_phys`; `< 1.5× -> 0.90×R_phys`.
- **Post-Floor 3-Breaker Anti-Wheel-Spinning Circuit Breaker:**
  1. **Velocity Floor:** Last 2 consecutive `KEEP` waves each add `< +3.0%` AND `min CCS >= 75%` → graduate cleanly.
  2. **Orthogonal Kill Exhaustion:** **3 consecutive orthogonal single-lever waves** fail their 15-min kill-tests with `remaining_clear_paths == 0` (strictly post-custom if custom pivot was required).
  3. **Plateau Pivot Breaker:** 4 consecutive waves / `>= 4.0` active GPU hrs add `< +5.0%` cumulative gain while `min CCS < 85%` → freeze coding & run a 10-min `blind-council` paradigm audit!
- **Physical Saturation Signals:**
  - Verify sustains **`>= 90–95%` of Phase-0 M1 sustained DRAM floor**; prefill GEMMs sustain **`>= 85–90%` of Phase-0 M2 soaked native opcode peak**.

## 3. Full Certification (`Cert N`) & Atomic Blue-Green Promotion
1. Run the complete Phase-3 Certification Suite on GPU 1 (`:8089`) -> emit immutable `cert_summary.json` with `"CERTIFIED": true`.
2. Run `scripts/publish_audit.py` before releasing any public bundle:
   - `diff-launch`: mechanically verify shipped launch args/env match the exact benchmarked config (*"change nothing while you're there"*).
   - `scan-secrets`: verify zero leaked tokens, private emails, or local home paths.
3. Run `scripts/promote_atomic.py`:
   - Snapshots current GPU-0 production binaries, kernels, configs, and SHA-256 manifest into `rollbacks/rollback_<UTC_TS>/` with a 1-command rollback script.
   - Stages immutable versioned binaries & verifies SHA-256 checksums (never overwriting memory-mapped `.hsaco`/`.gguf` files in place).
   - Atomically swaps the GPU-0 service pointer and executes a **60-second live health + coding + tool-call smoke test** (auto-rolling back on any failure).
4. Clean up multi-GB temporary capture dumps (`.idpk`/`.itp1`/rejected `.gguf`), preserve `SILICON_REPORT.md`, `MODEL_XRAY_DOSSIER.md`, `route_decision.json`, `waves_ledger.jsonl`, and `cert_summary.json`.
