# Inference Doctor w/X-Ray (`inference-doctor-xray`)

Dual-platform (**Antigravity** + **Claude Code**) production skill and zero-dependency Python verification toolkit for pushing LLM/VLM inference to verified bare-metal silicon limits **fast, ambitiously, and without** blind trial-and-error, silent hallucination, or benchmark theater.

Distilled from **83 optimization waves** taking Meta's QAT `Muse-Glimmer-1.5-30B` (`27.85B`) on a single **AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB)** from `34.1 tok/s` (`llama.cpp` ROCm 10.0) to **`100.35 tok/s` hard cold normal / `111.9–137.1` Cert 3 prose & coding / `140.3` 5-domain geomean / `361–397` tool calling / `3,485 tok/s` 1K prefill** (`2.94×–10.6×` speedup, **`0.0000` KLD**, **`39/39` zero VGPR spills**, **`15/15` RULER `16K–227K`**, **`143/164` HumanEval**, **`98/100` GSM8K**, **`90.0%` BFCL v3 with `0/0` leaks**) — see [`edsmashd/muse-glimmer-1.5-30b-r9700-optimized`](https://github.com/edsmashd/muse-glimmer-1.5-30b-r9700-optimized).

## Core Philosophy: Autonomous Multi-Wave Goal + Custom-First Pivot (`v1.4.0`)

- **Immediate Custom-First Pivot (`hillclimb_gate.py check-route`):** Right after Phase 0 Silicon X-Ray (`M1–M5` + 2s LDS/MMA barrier NaN probe) + Phase 1 Weight X-Ray (repack overhead + `B=1..64` DRAM floor) + `w00` Golden Oracle + Phase 1.0 public drafter check, `check-route` computes **tamper-resistant** hardware ceilings. If **`min(CCS_decode, CCS_prefill) < 65%`**, stop tweaking stock CLI flags immediately and build **Phase 2A: Custom Fused Bare-Metal Engine** (`2A-1` zero-spill core kernels → `2A-2` parity lock + 60s `D0-Parity` drafter check + `T_verify(B)` cost curve → `2A-3` drafter + GPU-resident sampling + prefix cache + CU-utilization decode sub-profiler).
- **DRAM `bytes/step` & `ms/step` Hard-Stop + Option 3 Regime-Balanced Wave Quotas (`v1.4.0`):** `check-stop` hard-blocks graduation (`decode_step_bw_hard_floor`) if `dram_step_floor_ms / measured_step_ms < 75.0%` unless cleared by verified Final Squeeze, flags `repack_overhead_pct >= 8%` for lossless load-time warp-repack, excludes `infra`/smoke waves from qualifying counts, enforces **`>= 4` decode/both AND `>= 4` prefill/both out of `>= 12` qualifying waves (`>= 2.5` active GPU hrs)**, and raises `regime_imbalance_alert` after `> 3` consecutive single-regime waves while the opposite regime lags `< 75%` CCS.
- **OS Priority Hygiene, Drafter Decoupling & Anti-Gaming Guards (`v1.4.0`):** `gpu_guard.py check-env` and `run --priority high` block `BelowNormal`/`Idle` priority drag (`7–15%`); aggressive drafter compression + dynamic core/tail vocab shortlists are encouraged (`0.0000` target KLD under exact rejection sampling); `check-stop` verifies SHA-256 hash-chain integrity, cross-checks active GPU hours vs wall-clock span, enforces `tool_invalid_json == 0` / `tool_raw_leaks == 0` on every `KEEP` wave, requires real logged `KILL` waves for empirical escape, blocks `EXHAUSTED` with unwired `#1` Phase 1.0 drafters, and blocks chained `w(N) vs w(N-1)` KLD drift.
- **5-Pillar Blinded Final Squeeze (`v1.3.0`):** No self-signing. Independent non-`self` blinded auditors interrogate all 5 pillars (`decode_kernel`, `prefill_compute`, `drafter_asset`, `spec_geometry`, `kv_serving`), requiring **both** `estimated_remaining_alpha_decode_pct < 5.0%` **and** `estimated_remaining_alpha_prefill_pct < 5.0%` (plus lagging-regime kill-tests whenever one regime is `< 80%` CCS while the other is `>= 85%`), an explicit `prefill_compute` checklist (fused in-register dequant WMMA vs scratch-dequant + power-of-2 row-stride aliasing), and **mandatory dual-temperature certification (`T=0.0` greedy AND `T=1.0` stochastic, `>= 2` cold repeats)**.
- **X-Ray-Anchored Dynamic Targeting + 3-Breaker Circuit Breaker:** `R_phys >= 3.0× -> max(3.0×, 0.80×R_phys)`; `1.5–3.0× -> 0.85×R_phys`; `< 1.5× -> 0.90×R_phys`. Post-floor breakers stop wheel-spinning cleanly (`2× < +3%` at `min CCS >= 75%`, 3 orthogonal kills, or 4 waves / `>= 4` GPU hrs `< +5%` → 10-min `blind-council` paradigm pivot).
- **Never accept back-of-napkin calculations as hard constraints** — separate measured silicon pin/ISA bounds from breakable software conceits, demand a first-principles proof + 5–15 min falsification probe, and keep multi-turn hill-climbing until empirical saturation.

## Clean-Room Blind Case Studies (`v1.2.0` & `v1.3.0`)

Both case studies below were run **completely blind** on a single isolated **AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB, Windows 11)** starting from unmodified stock upstream GGUFs and stock `llama.cpp`, with zero access to prior optimization repos or target numbers.

### Case Study 1 — `Muse-Glimmer-1.5-30B` (`Q4_K`, Dense 52L, `v1.2.0` Clean-Room Blind)

| Metric (`suite_22_chat_1x256`, `T=0.0` cold) | Stock `w00` | Blind `v1.2.0` `w55` (`3.16` GPU hrs) | Manual `Wave 83` (same GPU 1, `~85–95` GPU hrs) |
| --- | ---: | ---: | ---: |
| **Normal Geomean** | `32.71 tok/s` | **`142.08 tok/s` (`4.34×`)** | **`146.20 tok/s` (`4.47×`)** |
| Code / Prose / Reasoning | `32.76 / 32.66 / 32.72` | `134.38 /` **`123.33`** `/ 173.04` | `147.50 / 113.87 / 186.04` |
| **Tool Calling** *(separate)* | `32.29 tok/s` | **`190.22 tok/s` (`5.89×`)** | `172.23 tok/s` |
| **Prefill `pp4k`** | `834.6 tok/s` | **`2,862.13 tok/s` ATH (`w52`, `3.43×`, `69.7%` W4A8)** | — |
| **Dual-Temp `T=1.0` GM** *(Tool)* | — | — *(added in `v1.3.0`)* | `125.63 tok/s` (`148.45` Tool) |

- **Audit trail & quality:** `52+` waves, `3.16` active GPU hrs, **6 rounds of independent blinded audits (`12` auditors, `18` failed kill-tests)**, `43/43` `.hsaco`s (`181` kernels, `0` spills), `KLD 128/128 (100% top-1, mean=0.001701)`, `RULER 5/5`.
- **Headline:** Fully autonomous clean-room `v1.2.0` reached **`97.2%` of an 8-day manual optimization campaign in `3.16` active GPU hours** — and beat manual Prose (`123.33` vs `113.87`) and Tool Calling (`190.22` vs `172.23`) outright. *(Manual `Wave 83` measurements above include `--lora`, `--mmproj`, and `262K` context.)*

### Case Study 2 — `Inkling-2-Mini-Uncensored` (`AD-Q4_K`, `inkling2_loop` 24→48L `128×8` MoE, `v1.3.0` Clean-Room Blind)

| Metric (`inkling_v12_full_v1`) | Stock `w00` | Blind `v1.3.0` `w39`/`w41` (`5.19` GPU hrs) | Gain vs Stock |
| --- | ---: | ---: | ---: |
| **`T=1.0` Normal Geomean** (`2×` cold) | `59.42 tok/s` | **`100.75 tok/s`** (`103.69` C / `89.39` P / `110.32` R) | **`1.70×` (`+69.6%`)** |
| **`T=0.0` Normal Geomean** | — | **`102.47 tok/s`** (`108.38` C / `92.36` P / `107.49` R) | **`1.72×` vs `T=1.0` stock** |
| **Desktop SSE (`T=0.6`, 6 prompts)** | `59.21 tok/s` | **`94.95 / 92.81 tok/s`** | **`+60.4%`** |
| **Tool Calling (`0/0` errors)** | `58.57 tok/s` | **`99.64` (`T=1.0`) / `99.86` (`T=0.0`) tok/s** | **`+70.1% / +70.5%`** |
| **Prefill (`1K / 4K / 8K`)** | `1,453 / 1,768 / 1,803` | **`3,298 / 3,914.84 / 3,508 tok/s`** | **`2.27× / 2.21× / 1.95×`** |

- **Audit trail & quality:** `38` non-`BASE` waves (`27 KEEP / 11 KILL`), `5.19` active GPU hrs, **5 rounds of independent 5-pillar audits converging unanimously to `EXHAUSTED` (`alpha_dec=4.2%`, `alpha_pf=3.5% < 5.0%`, `26` failed kill-tests)**, `43/43` `.hsaco`s (`0` spills), `RULER 9/9 (100%)`, `KLD=0.006694`, `0` invalid JSON / `0` raw leaks, VRAM prefix cache `29/33` (`4.17×`).
- **Comparison vs manual `Wave 14B` (`IQ4_NL` + DSpark `Q4_K`):** Our manual `Wave 14B` repo hit `140.91` (`F16` KV) / `147.88` (`q4rot` KV) on `T=0.6` SSE (`3,306 tok/s` 192K prefill) using imatrix re-quantization (`14.3 GiB` `IQ4_NL` vs raw `16.51 GB` `AD-Q4_K`) and deeper `--draft 5`/Tree-3. Leaving raw `AD-Q4_K` untouched (and DFlash out of scope), blind `v1.3.0` still **beat manual prefill (`3,915` vs `3,306 tok/s`)**, uncovered a **real LLVM 22/23 `gfx1201` missing `s_wait_dscnt 0` barrier bug**, and **automatically killed 5 quality-regressing speedups** (including one `w28` that passed KLD `0.0060` but tripped `tool_invalid_json=1`).

## The 6-Stage Enforcement Pipeline

1. **Phase 0 — Bare-Metal Silicon X-Ray (`M1–M5`):** 60s TDP thermal soak + cache/MALL/DRAM sweep, soaked ISA opcode TOPS + VALU co-issue, exact divisor-16 verify ridge, staged K-loop ablation, and OS/driver/PCIe traps -> `silicon_truth.json`.
2. **Phase 1 — Full Model, Weight & Engine X-Ray:** Byte-exact GGUF/repack audit, stable rank, perturbation, batch-union sparsity, tap RMS, and per-op GPU timing -> `model_xray.json`.
3. **Phase 1.0 — Public Asset Recon & Day-1 Frontload Levers:** Pre-trained drafter sweep, fast upstream backends, decode graphs, verify-via-decode-attention, explicit prefix caching (`cached_tokens > 0`), and `k(c, ctx)` tuning -> `references/frontload-levers.md`.
4. **Phase 2 — Blinded Multi-Agent Stress-Test & 5–15 Min Kill-Test Law:** 2-round blinded cross-examination fed ONLY Phase 0+1 truth, lossless-first EV/hour ranking, and mandatory 5–15 min standalone kill-tests before multi-hour runs.
5. **Phase 3 — Immutable Wave-0 Anti-Hallucination & Honest Gates:** `0`-spill ELF across 100% of kernels, frozen-KV `pos >= 264` drafter eval, `0.0000` lossless / `<0.015` lossy KLD, BFCL `0/0` leaks, `100%` full-context RULER, GSM8K + paired HumanEval, and textbook `output_tokens / wall_seconds` strictly separating Normal from Tool Calling.
6. **Phase 4 — Interleaved `A/B/A`, GPU Guard, Reproducible Audit & Atomic Promotion:** `gpu_guard.py` (exclusive lockfile + host RAM/VRAM floor), `hillclimb_gate.py check-aba` (`>= 6` samples per leg, beats both flanking controls, `<= 3%` secondary regression), `publish_audit.py` (`scan-secrets` + `diff-launch`), and `promote_atomic.py` SHA-256 rollback bundles.

## Credits & Acknowledgments

With genuine credit to **0xSero** / **Sybil Solutions** ([`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)) for the interleaved `A/B/A` noise-control discipline, evidence-ordered Day-1 serving levers, serialized GPU lock/memory-watchdog pattern, and clean-build reproducible publishing checks incorporated into this unified `v1.0.0` release. See [`NOTICE.md`](NOTICE.md).

## Installation

### Antigravity
Copy or clone into `~/.gemini/config/plugins/inference-doctor-xray/` (uses root `plugin.json` + `skills/inference-doctor-xray/SKILL.md` + `rules/HILLCLIMB_INVARIANTS.md`).

### Claude Code
Copy `skills/inference-doctor-xray/` into `~/.claude/skills/inference-doctor-xray/` (or install as a plugin using `.claude-plugin/plugin.json`).

## Run Offline Verification Tests

```bash
python -m unittest discover -s tests -v
```

## Companion Tools

- [`edsmashd/llm-xray`](https://github.com/edsmashd/llm-xray) — standalone `xray-gguf` & `xray-gpu` 1-command CLI
- [`edsmashd/blind-council`](https://github.com/edsmashd/blind-council) — domain-agnostic 2-round blinded multi-agent audit skill
- [`edsmashd/honest-eval`](https://github.com/edsmashd/honest-eval) — 5-minute Local LLM Lie Detector CLI
- [`edsmashd/tiny-eagle3-factory`](https://github.com/edsmashd/tiny-eagle3-factory) — 1-layer scratch EAGLE-3 drafter factory for native vLLM & SGLang

## License

Released under the **[`MIT + NO CLAUDE License (MITNC-1.0)`](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`), © 2026 Edward Ashdown.
