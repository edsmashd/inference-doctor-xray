# Inference Doctor w/X-Ray v1.1.0 — Standing Invariants

When running **Inference Doctor w/X-Ray** (`inference-doctor-xray` v1.1.0) in an active optimization workspace, follow these non-negotiable rules:

1. **Zero Priors — Measure Silicon, Weights & `w00` Oracle First:** Never launch Wave 1 until `silicon_truth.json` (Phase 0 M1–M5 thermally-soaked bare-metal roofline), `model_xray.json` (Phase 1 byte-exact GGUF/repack/signal-flow X-Ray), and `w00_kld_ref.json` (unmodified golden reference logits) exist and match the active GPU driver and checkpoint SHA.
2. **Immediate Custom-First Pivot (`check-route`, Minutes `15–20`):** Right after Phase 0 + 1 + `w00` + Phase 1.0 public drafter check, run `hillclimb_gate.py check-route`. If **`min(CCS_decode, CCS_prefill) < 65%`**, **STOP stock CLI flag tweaking immediately (max 2 stock waves solely for oracle/drafter verification)** and enter **Phase 2A: Custom Fused Bare-Metal Engine** (2A-1 zero-spill core kernel kill-tests -> 2A-2 full-layer parity lock -> 2A-3 drafter + GPU-resident sampling + prefix cache), locking onto `2×` native ISA opcodes (`iu8`/`fp8`) without detouring to `0.5×` FP16.
3. **Mandatory Multi-Wave, Multi-Hour Goal + Hard No-Stock-Graduation Lock:**
   - Default campaign floor: **`>= 12` non-`BASE` waves AND `>= 2.5` active GPU hours** (`4` waves / `0.5 h` ONLY if `baseline_already_optimized: true`).
   - Report split-regime `ccs_decode_pct` and `ccs_prefill_pct` separately; gates enforce **`min(ccs_decode, ccs_prefill)`** — never average away a weak regime.
   - **Anti-Ceiling-Sandbagging:** `check-route` and `check-target --workdir` derive ceilings strictly from `silicon_truth.json` + `model_xray.json` (rejecting manual ceilings `< 85%` of the physics floor).
   - **Hard Stock-Graduation Block:** `check-stop` refuses graduation (`should_stop: false`) whenever `min CCS < 65%` and `custom_engine_built == false`, overriding Breaker 1, Breaker 2, and `remaining_clear_paths == 0`.
   - **True Saturation Bypass:** Graduate early ONLY when **`min(ccs_decode, ccs_prefill) >= 85%`** AND `remaining_clear_paths == 0` AND dynamic target is met.
4. **Mandatory 5–15 Minute Kill-Test Law:** Never launch multi-hour drafter training, full-model GPTQ/AWQ requantization, or unverified multi-file rewrites without first logging a passing 5–15 minute standalone kill-test (`killtest_kernel_ab.py`, Stage-1 frozen-backbone probe, or 1K/4K KLD + `mtp` check).
5. **Lossless First (`0.0000` KLD) & Zero-Spill ELF (`sp=0, priv=0`):** Exhaust `0.0000` KLD lossless wins before spending any quality budget (`<= 1.0 pp` paired drop cap). Every compiled kernel target must pass `check_elf_spills.py` with `0` VGPR/SGPR spills across 100% of production kernels.
6. **Anti-Hallucination, Interleaved `A/B/A` & Honest Accounting:**
   - Report textbook sustained `output_tokens / wall_seconds` only, strictly separating **Normal Coding/Prose/Reasoning** from **Tool Calling** and **Prefill**.
   - Evaluate drafters strictly via **frozen-KV rollout at `pos >= 264`**; enforce `BFCL 0/0` leaks, `100%` full-context RULER, `GSM8K`, and paired `HumanEval`.
   - Confirm wins via `2×15` cold `T=1.0` repeats and interleaved **`A/B/A`** control-candidate-control (`hillclimb_gate.py check-aba`, `>= 6` samples per leg, `<= 3%` secondary regression cap — credited to `0xSero`).
7. **Serialized GPU Safety, Clean-Build Parity & Atomic Promotion:** Guard every GPU job with `gpu_guard.py` (lockfile + `>= 1.5 GiB` VRAM & host RAM floor); never disrupt live GPU 0 (`:8080`); run `publish_audit.py` (`scan-secrets` + `diff-launch`) before publishing; promote only after `check-stop` returns `should_stop: true`, `CERTIFIED: true`, and a SHA-256 timestamped rollback bundle is written.
