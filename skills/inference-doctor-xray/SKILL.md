---
name: inference-doctor-xray
description: "Inference Doctor w/X-Ray — Zero-assumptions, relentless multi-turn LLM/VLM inference hill-climbing across bare-metal GPU silicon, weights, quantization, KV compression, and speculative decoding. Enforces Phase 0 bare-metal silicon X-Ray, Phase 1 full weight/layer/engine X-Ray, Phase 1.0 public pre-trained drafter & frontload lever recon (w/ 0xSero A/B/A noise control & watchdogs), Phase 2 blinded multi-agent stress-testing + 5-15 min kill-tests, Phase 3 anti-hallucination quality gates, and Phase 4 atomic graduation. Use whenever bringing up a new model or GPU, accelerating tok/s or TTFT/prefill, training/tuning speculative drafters (DFlash/EAGLE/MTP), diagnosing mystery throughput walls, or running overnight optimization campaigns."
---

# Inference Doctor w/X-Ray (`inference-doctor-xray`)

Push LLM/VLM inference to verified bare-metal silicon limits **fast and ambitiously** — frontloading `2×–5×` structural wins on Day 1, refusing unverified back-of-napkin "limits", and eliminating ~70% of wasted runs and 100% of silent hallucination / fake-speedup traps.

> *Credits:* Interleaved `A/B/A` noise control, Day-1 serving levers, serialized GPU queue/memory watchdog pattern, and clean-build reproducible publishing checks incorporate ideas with credit from **0xSero** ([`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)).

## State-Machine Router (Mandatory Execution Order)

Check workspace state with `scripts/hillclimb_gate.py status --workdir <dir>` and memory/lock safety with `scripts/gpu_guard.py` before acting:

| Condition | Mandatory Phase | Reference to Read First |
|---|---|---|
| `silicon_truth.json` missing or GPU/driver changed | **Phase 0: Bare-Metal Silicon X-Ray** (`M1–M5` post-soak) | `references/phase0-silicon-xray.md` |
| `model_xray.json` missing or checkpoint/quant/drafter changed | **Phase 1: Full Model, Weight & Engine X-Ray** + Wave-0 baseline | `references/phase1-model-engine-xray.md` |
| Before custom training, engine forks, or Wave 1 | **Phase 1.0: Public Asset Recon & Frontload Levers (`2×–5×` ASAP)** | `references/frontload-levers.md` |
| Planning waves, hitting a plateau, or running overnight | **Phase 2: Blinded Multi-Agent Stress-Test & Kill-Test Plan** | `references/phase2-adversarial-plan.md` |
| Any candidate wave ready to evaluate or certify | **Phase 3: Wave-0 Anti-Hallucination & Honest Gates** | `references/phase3-honest-gates.md` |
| Executing single-lever AB/ABA loop, stopping, or promoting | **Phase 4: Interleaved `A/B/A` Climb, Saturation Stop & Atomic Promotion** | `references/phase4-loop-graduation.md` |
| Before designing ANY kernel, quant, drafter, or arena wave | **Anti-Patterns Pre-Flight Check** (14 concrete traps) | `references/anti-patterns-registry.md` |

---

## Core Laws (Never Violate)

1. **Law 0 — Measure Bare Metal First (`Phase 0`):** Never trust vendor boost TFLOPS, 2× sparse marketing claims, or OS launch-tax folklore. Run a 45–60 s full-TDP thermal soak followed by M1 (cache/MALL cliff & DRAM), M2 (soaked ISA opcode TOPS + `WMMA:VALU` + SFU), M3 (load/compute overlap & occupancy cliffs using $B_{\text{ridge}} = \frac{b \cdot P_{\text{sust}} \cdot 1000}{16 \cdot BW_{\text{sust}}}$), M4 (staged K-loop ablation), and M5 (graph capture, sync, and `D2D` vs `H2D`/`D2H` link probe).
2. **Law 1 — X-Ray Exact Weights + Frontload Public Assets (`Phase 1` & `1.0`):** Parse the GGUF/checkpoint directly for true param count, exact SWA vs Global schedule, quant homogeneity, stable rank, perturbation, batch-union sparsity, tap RMS, and engine timing. **Before training from scratch**, check Hugging Face & upstream repos for existing pre-trained drafters (`DFlash-2`, `EAGLE-3`, `MTP`), fast native backends, decode graphs, GPU-resident sampling, explicit prefix caching (`cached_tokens > 0`), and verify-via-decode-attention. **Never detour to a `0.5×` opcode once Phase 0 proves a `2×` native opcode (`iu8`/`fp8`) exists!**
3. **Law 2 — X-Ray-Anchored Dynamic Targeting (`CCS`) & 3-Breaker Anti-Wheel-Spinning (`Phase 2`):** Aim for **`2×–5×` structural step-functions ASAP** before micro-tweaking `+2%` flags — never accept back-of-napkin calculations as hard constraints! Compute exact per-regime practical silicon ceilings (`C_practical`) from Phase 0 + 1 + 1.0 via **`hillclimb_gate.py check-target`**:
   - **High headroom (`R_phys >= 3.0×` vs unmodified Wave-0 base):** `T_target = max(3.0×, 0.80 × R_phys)`
   - **Medium headroom (`1.5× <= R_phys < 3.0×`):** `T_target = 0.85 × R_phys`
   - **Tight / already-optimized (`R_phys < 1.5×`):** `T_target = 0.90 × R_phys`
   - **Ceiling Capture Score (`CCS = current / C_practical`):** `< 70%` **NEVER stop** (attack step-functions); `70–85%` keep climbing; `>= 85%` (+ `remaining_clear_paths == 0`) **graduate**! Stop wheel-spinning cleanly via the **3-Breaker Circuit Breaker**: (1) 2 consecutive `KEEP` waves `< +3%` at `CCS >= 75%`, (2) 3 consecutive orthogonal kills with `0` open paths, or (3) 4 waves / 4 active GPU hrs `< +5%` gain → freeze coding & run a 10-min `blind-council` paradigm audit!
4. **Law 3 — Immutable Wave-0 Quality, `A/B/A` Noise Control & Honesty Gates (`Phase 3`):**
   - `E0`: `check_elf_spills.py` -> **0 VGPR/SGPR spills across 100% of production kernels**.
   - `D0`: `eval_drafter_noleak.py` -> **frozen-KV held-out rollout strictly at `pos >= 264`**.
   - `Q1`: **Lossless `mean KLD == 0.000000`**; **Lossy `mean KLD < 0.015`**.
   - `Q2`: **BFCL v3 `>= base - 1.0 pp`** with **`0` invalid JSON & `0` raw header leaks**.
   - `Q3`: **100% full-context RULER** up to max context + concurrent `N × ctx` soak (`>= 1.5 GiB` VRAM headroom).
   - `Q4`: **GSM8K + Paired HumanEval (`<= 1.0 pp` drop)**.
   - `P0`: **Textbook sustained `output_tokens / wall_seconds`**; strictly separate **Normal** from **Tool Calling** & **Prefill**; verify borderline/surprising wins via **interleaved `A/B/A`** (`hillclimb_gate.py check-aba`, `>= 6` samples per leg, `<= 3%` secondary regression cap).
5. **Law 4 — Serialized Safe Execution, Saturation Stop & Reproducible Promotion (`Phase 4`):** Guard every GPU run with `gpu_guard.py` (lockfile + host RAM/VRAM floor); change one causal lever per wave; auto-revert failures into `waves_ledger.jsonl`; graduate ONLY after `CERTIFIED=True`, `publish_audit.py` (`diff-launch` + `scan-secrets`), and `promote_atomic.py` SHA-256 rollback bundle.

## Quick CLI Workflow

```bash
# 1. Initialize workspace & verify host RAM/VRAM safety
python scripts/hillclimb_gate.py init --workdir ./hc_run --gpu-id 1
python scripts/gpu_guard.py check-mem --min-free-ram-gib 2.0 --min-free-vram-gib 1.5

# 2. Phase 0 & 1: Bare-Metal Silicon X-Ray + Byte-Exact GGUF Forensics
python scripts/phase0_silicon_xray.py --workdir ./hc_run --gpu-id 1
python scripts/phase1_model_xray.py --gguf /path/to/model.gguf --workdir ./hc_run

# 3. Pre-Wave Guard, 0-Spill ELF Check & Interleaved A/B/A Verification
python scripts/check_elf_spills.py --hsaco build/kernels.hsaco --readelf llvm-readelf
python scripts/hillclimb_gate.py check-wave --workdir ./hc_run --wave w01 --killtest kt_w01.json
python scripts/hillclimb_gate.py check-aba --input aba_w01.json

# 4. Pre-Publish Audit & Atomic Promotion (only after CERTIFIED=True)
python scripts/publish_audit.py scan-secrets --root ./release_bundle
python scripts/publish_audit.py diff-launch --bench-config bench.json --launch-config launch.json
python scripts/promote_atomic.py --cert cert_summary.json --live-dir /srv/prod --backup-dir /srv/rollbacks
```
