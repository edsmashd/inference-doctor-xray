# Frontload Levers, Relentless Ambition & Ecosystem Recon (Phase 1.0)

> Portions of the Day-1 serving levers, interleaved `A/B/A` noise discipline, serialized GPU queue/memory watchdog pattern, and clean-build publishing checks are adapted with credit from **0xSero** ([`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)).

---

## 1. Relentless Ambition & Anti-Napkin-Constraint Doctrine

Do NOT optimize timidly. Treat every campaign as an ambitious multi-turn engineering climb:

1. **Aim for `2×–5×` Step-Functions First (Big Gains ASAP):**
   - Never burn Waves 1–3 chasing `+2%` flag tweaks while a `2×–5×` structural lever sits untouched.
   - Frontload structural multipliers immediately: **existing pre-trained drafter** (`2×–4×` decode), **2× native ISA opcode** (`iu8`/`fp8` for prefill & verify), **decode graphs**, **GPU-resident sampling**, and **explicit prefix caching** (`10×–30×` turn-2 TTFT).
2. **Never Accept Back-of-Napkin Calculations as Hard Constraints:**
   - Distinguish strictly between:
     - **Measured Silicon Pin/ISA Bounds** (post-soak Phase 0 telemetry — DRAM `GB/s`, soaked opcode `TOPS`, MALL cliff, PCIe link `GB/s`).
     - **Breakable Software & Architectural Conceits** (frequently mislabeled as "physics limits"):
       - *"Single-token DRAM wall (`B=1`)"* → shattered `2.5×–11×` by speculative decoding, trees, and draft vocabulary shortlists.
       - *"FP16 TFLOPS ceiling"* → shattered `2.05×` by native `iu8`/`fp8` matrix instructions.
       - *"Static 200K vocab wall"* → shattered by `d2t`/`t2d` pruned draft heads (`0.0000` target KLD).
       - *"Cold prefill wall"* → shattered `10×–30×` by pinned-RAM L2 prefix caching.
       - *"Cannot run fast on Windows/WDDM"* → shattered by graph-safe kernel scheduling & zero-spill ELFs.
   - Demand **both** a first-principles derivation AND a **5–15 minute falsification probe** before accepting any "impossible" verdict.
3. **Never Detour to a `0.5×` Opcode:**
   - Once Phase 0 proves a `2×` native ISA opcode exists (e.g., `v_wmma_i32_16x16x16_iu8` or FP8 Tensor Core at `2×` FP16 peak), lock that opcode as the primary prefill/verify target. Do NOT detour into building a full custom FP16 engine first just because the initial `iu8` prototype hit a VGPR cliff — fix the register cliff directly!
4. **Phase 1.0 Routing Gate (`check-route`), Split-Regime `CCS` & Mandatory Campaign Floor:**
   - Immediately after Phase 0 + 1 + `w00` + public drafter check (minutes `15–20`), run **`hillclimb_gate.py check-route`**. It computes **tamper-resistant** hardware ceilings directly from `silicon_truth.json` + `model_xray.json` (rejecting sandbagged ceilings `< 85%` of physics floor, and using the hardware DRAM verify floor — never bloated stock `step_ms`):
     - **Pure `B=1` Decode:** $C_{\text{practical}} = 0.90 \cdot BW_{\text{sust}} / \text{active\_weight\_GB}$
     - **Speculative Decode:** $C_{\text{practical}} = 0.85 \cdot E[C]_{\text{probe}} / (t_{\text{verify\_floor}} + t_{\text{draft,min}})$
     - **Prefill (`1K/4K`):** $C_{\text{practical}} = 0.65 \cdot P_{\text{best\_opcode}} \cdot 1000 / (2 \cdot N_{\text{active,B}})$
   - **Immediate Custom-First Pivot (`min(CCS_decode, CCS_prefill)`):**
     - **`< 65%` → `IMMEDIATE_CUSTOM_FUSED_ENGINE`:** **Stop stock CLI flag tweaking immediately (max 2 stock waves solely for oracle/drafter verification)** and go straight into **Phase 2A Custom Fused Bare-Metal Engine** tailored hand-in-glove to the X-Ray!
     - **`65%–75%` → `HYBRID_CUSTOM_KERNELS`:** Write targeted fused kernels/extensions for the lagging regime.
     - **`>= 75%` → `STOCK_ENGINE_HILLCLIMB`:** Stock runtime is already near silicon peak (e.g., H100 + TRT-LLM/SGLang); hill-climb drafters, scheduling, and micro-kernels without rewriting the engine.
   - **Mandatory Multi-Wave, Multi-Hour Campaign Floor:** Commit to **`>= 12` non-`BASE` waves AND `>= 2.5` active GPU hours** (`4` waves / `0.5 h` ONLY if `baseline_already_optimized: true`) unless **true dual-regime saturation (`min CCS >= 85%`)** is reached early!
   - **Hard No-Stock-Graduation Lock:** While `min CCS < 65%` and `custom_engine_built == false`, graduation is **hard-blocked** (`should_stop: false`).
   - **Dynamic Target Tiers (anchored vs unmodified Wave-0 base, NOT already-optimized stacks):**
     - `R_phys >= 3.0×`: **`T_target = max(3.0×, 0.80 × R_phys)`** (high headroom — `3×` guide active + aims higher!)
     - `1.5× <= R_phys < 3.0×`: **`T_target = 0.85 × R_phys`** (medium headroom — aspirational `85%`, never chases impossible `3×`)
     - `R_phys < 1.5×`: **`T_target = 0.90 × R_phys`** (tight / already-optimized — squeezes real fat cleanly!)
   - **Post-Floor 3-Breaker Anti-Wheel-Spinning Circuit Breaker:**
     1. *Diminishing-Returns Velocity Floor:* 2 consecutive `KEEP` waves `< +3.0%` AND `min CCS >= 75%` (after campaign floor & custom-engine requirement) → graduate cleanly.
     2. *Orthogonal Kill-Test Exhaustion:* 3 consecutive orthogonal kills AND `remaining_clear_paths == 0` (after campaign floor & custom-engine requirement) → graduate cleanly.
     3. *Plateau Pivot Breaker:* 4 consecutive waves (or `>= 4.0` active GPU hrs) `< +5.0%` cumulative gain while `min CCS < 85%` → **freeze coding & run a 10-min `blind-council` paradigm audit** (either unlock a new step-function or graduate post-floor if none passes a 15-min kill-test).

---

## 2. Phase 1.0 — Public Ecosystem & Pre-Trained Asset Recon (Run BEFORE Custom Training)

Before spending hours training a drafter from scratch or writing a custom C++/HIP/CUDA engine, run a 5-minute recon sweep:

1. **Pre-Trained Speculative Drafters — Drafter Shootout, Precision Decoupling & Anti-Excuse Rule (Biggest Day-1 Shortcut):**
   - Check Hugging Face & model cards for ALL official or community pre-trained **DFlash-2**, **EAGLE-3**, **Medusa**, or native **MTP** heads.
   - **Never default to a `LowVRAM` / `IQ2` / `Q3` drafter when `free_vram_gib >= 4.0`!** Run a 5-minute shootout measuring `E[C]` vs `draft_ms` and pick the highest net **`E[C] / step_ms`** drafter.
   - **Decouple Drafter Precision from Target Precision (`0.0000` Target KLD):** Under exact rejection sampling, aggressive drafter quantization (`Q4`/`Q3`/pruning) is **100% lossless on output quality** — optimize drafter precision purely for `E[C] / step_ms`! Whenever `vocab >= 64K`, prefer **dynamic core + prompt-injected tail draft vocab shortlists** over static vocab pruning (`~4×` smaller draft `lm_head` with full prompt coverage).
   - **Phase 1.0 #1 Drafter Anti-Excuse Rule (`v1.4.0`):** If the #1 Phase 1.0 drafter beats the wired drafter by `> 5%` on stock, you **cannot declare `EXHAUSTED`** while leaving it unwired without a documented kill-test or explicit scope exclusion (`phase10_winner_killtest_or_exclusion`).
   - **Optional Calibrated Target/KV Re-Quantization Track:** Separate from lossless target execution, teams may explore imatrix target re-quantization (e.g., `IQ4_NL`) and mixed-layer KV compression (e.g., `FP8`/`Q4` Global KV + `FP16` SWA) gated by the exact same `KLD < 0.015` + `Q2` + `RULER 100%` rules.
   - **Verify-Saturated → Attack `E[C]` Rule:** Once target `verify_ms` reaches **`>= 80%` of the pure weight-read DRAM floor** while normal-domain `E[C] < 3.0`, STOP micro-tuning target verify GEMVs and pivot directly to drafter capacity/distillation, dynamic draft LM head shortlists, or tree verification!
   - **60s `D0-Parity` Convention Check:** Before optimizing any custom drafter loader, verify exact logits against reference (`max_abs_diff < 1e-3`, `top1 == 100%`) to catch silent `NORM` vs `NEOX` RoPE or embedding mismatches immediately!
2. **Existing Fast Engine Backends & Upstream PRs:**
   - Inspect current `vLLM`, `SGLang`, `llama.cpp`, `ExLlamaV3`, and vendor forks (`ROCm`, `oneDNN`, `CUTLASS`, `FlashAttention`) for native support of your target architecture, quant format, and speculative drafter.
3. **Hardware-Native Quant Formats:**
   - Verify which formats decode natively on the target silicon (e.g., `AWQ-INT4` beats `FP8` on Ampere; `iu8`/`fp8` WMMA shines on RDNA 4; `NVFP4` shines on Blackwell).

---

## 3. Day-1 Frontload Serving Levers *(adapted with credit from 0xSero)*

Order these immediately after Phase 0 + Phase 1 + Phase 1.0 recon:

| Priority | Lever | Expected Impact / Measured Precedent | Mandatory Check |
| :-: | :--- | :--- | :--- |
| **1** | **Official / Pre-Trained Drafter + Pruned Draft LM Head** | **`2×–4×` decode**; pruning draft vocab (`d2t`/`t2d`) adds `+14%–27%` losslessly | Target still verifies full vocab (`0.0000` KLD); Gate D0 `pos >= 264` |
| **2** | **Decode Graph Capture (CUDA / HIP / XPU Graphs)** | **`1.8×–2.5×` decode** when launch-bound | Verify multi-shape interleaved replay has zero WDDM/driver hang |
| **3** | **Verify-via-Decode-Attention** | Prevents **`~3.5 ms / 1K ctx`** attention cliff when sending `k`-query verify blocks to prefill attention | Run each verify query through decode-style attention kernels |
| **4** | **GPU-Resident Sampling & Rejection** | **`+10% c1`**, saves `3–12 ms/step` PCIe D2H tax (critical on large vocabs & eGPUs) | Verify D2H transfer `< 16 KB / verify` |
| **5** | **Explicit Prefix Caching (VRAM + Pinned-RAM L2)** | **`10×–30×` turn-2 TTFT** (`36 s → 0.45 s` at 66K) | Explicitly verify `cached_tokens > 0` (some hybrid engines silently disable it!) |
| **6** | **Context- & Concurrency-Aware Draft Length `k(c, ctx)`** | **`+10%–20%`** across regimes (`k=4` at `c=1`, `k=2` at `c=16`, `k=1` at `128K`) | Sweep `k` separately per concurrency tier & context length |
| **7** | **JIT / Compile Cache Persistence + RAM-Safe Threads** | Cuts restart latency **`2.5×–3×`**; `TORCHINDUCTOR_COMPILE_THREADS=1` saves ~6 GiB transient RAM | Enforce host RAM floor via `scripts/gpu_guard.py check-mem` |
| **8** | **Concurrent Full-KV Soak (`N × ctx`)** | Prevents silent OOMs & hybrid SSM/Mamba slot caps | Keep `>= 1.5 GiB` VRAM headroom & prove `N/N` needle retrieval |
| **9** | **Tuned Chunk Size & Native Attention Backend** | Cuts inter-user stalls & adds `+7%–18%` long-context prefill | Keep intermediate activation tensors `< 1× MALL/L2 cliff` |
| **10** | **Per-Card Thread / Split-K Sweep** | `+10%–17%` on decode kernels (never copy tile sizes blindly across GPUs) | Validate `0` ELF spills (`check_elf_spills.py`) & `>= 4×` MALL working set |
