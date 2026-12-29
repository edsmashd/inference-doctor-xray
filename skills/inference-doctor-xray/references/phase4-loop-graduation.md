# Phase 4 — Single-Lever AB Loop, Empirical Saturation Stop & Atomic Graduation

## 1. Dual-GPU Isolation & Single-Lever AB Discipline
- **Hardware Isolation:** Certified production stays untouched on **GPU 0 (`:8080`)**. All builds, microbenchmarks, kill-tests, and certification runs execute exclusively on **GPU 1 (`:8089`)**.
- **One Causal Lever per Wave:** Never bundle untested knobs into a multi-change soup. Measure each single lever against the live baseline in the same thermal session.
- **Multi-Repeat `T=1.0` & Interleaved `A/B/A` Confirmation *(0xSero noise discipline)*:** Because `T=1.0` stochastic sampling and thermal boost swing `±5–12%`, confirm decode candidates on **`2 × 15` (`30` cold prompts) at `T=1.0`**, **`1 × 15` at deployment `T`**, and/or **interleaved `A/B/A` (`control -> candidate -> control`, `>= 6` samples per leg)** via `scripts/hillclimb_gate.py check-aba` (must beat BOTH flanking controls and regress no secondary metric by `> 3%`).
- **Serialized GPU Lock & Memory Watchdog *(0xSero safety discipline)*:** Serialize every GPU job through `scripts/gpu_guard.py run --lock-file <lock>` and check host RAM + `>= 1.5 GiB` VRAM headroom via `gpu_guard.py check-mem` before launching heavy jobs.
- **Automatic Revert & Negative-Knowledge Ledger:** Any wave failing a gate, regressing a domain, or delivering `< +1.0%` confirmed gain for non-trivial complexity is automatically reverted and appended to `waves_ledger.jsonl` with `decision`, `metrics`, and `failure_mechanism`.

## 2. X-Ray-Anchored `CCS` Saturation & 3-Breaker Stopping Criteria (When to Graduate)
Use `hillclimb_gate.py check-target` and `check-stop` to balance ambition against measured silicon limits:
- **Dynamic Target Tiers (vs unmodified Wave-0 base):** `R_phys >= 3.0× -> max(3.0×, 0.80×R_phys)`; `1.5×–3.0× -> 0.85×R_phys`; `< 1.5× -> 0.90×R_phys`.
- **Ceiling Capture Score (`CCS = current / C_practical`):** `< 70%` **NEVER stop** · `70%–85%` keep climbing · **`>= 85%`** (+ `remaining_clear_paths == 0`) **graduate**.
- **3-Breaker Anti-Wheel-Spinning Circuit Breaker:**
  1. **Velocity Floor:** Last 2 consecutive `KEEP` waves each add `< +3.0%` AND `CCS >= 75%` → graduate cleanly.
  2. **Orthogonal Kill Exhaustion:** **3 consecutive orthogonal single-lever waves** fail their 15-min kill-tests with `remaining_clear_paths == 0`.
  3. **Plateau Pivot Breaker:** 4 consecutive waves / 4 active GPU hrs add `< +5.0%` cumulative gain while `CCS < 85%` → freeze coding & run a 10-min `blind-council` paradigm audit!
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
3. Clean up multi-GB temporary capture dumps (`.idpk`/`.itp1`/rejected `.gguf`), preserve `SILICON_REPORT.md`, `MODEL_XRAY_DOSSIER.md`, `waves_ledger.jsonl`, and `cert_summary.json`.
