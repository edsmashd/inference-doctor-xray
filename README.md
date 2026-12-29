# Inference Doctor w/X-Ray (`inference-doctor-xray`)

Dual-platform (**Antigravity** + **Claude Code**) production skill and zero-dependency Python verification toolkit for pushing LLM/VLM inference to verified bare-metal silicon limits **fast, ambitiously, and without** blind trial-and-error, silent hallucination, or benchmark theater.

Distilled from **83 optimization waves** taking Meta's QAT `Muse-Glimmer-1.5-30B` (`27.85B`) on a single **AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB)** from `34.1 tok/s` (`llama.cpp` ROCm 10.0) to **`100.35 tok/s` hard cold normal / `111.9–137.1` Cert 3 prose & coding / `140.3` 5-domain geomean / `361–397` tool calling / `3,485 tok/s` 1K prefill** (`2.94×–10.6×` speedup, **`0.0000` KLD**, **`39/39` zero VGPR spills**, **`15/15` RULER `16K–227K`**, **`143/164` HumanEval**, **`98/100` GSM8K**, **`90.0%` BFCL v3 with `0/0` leaks**) — see [`edsmashd/muse-glimmer-1.5-30b-r9700-optimized`](https://github.com/edsmashd/muse-glimmer-1.5-30b-r9700-optimized).

## Core Philosophy: Autonomous Multi-Wave Goal + Custom-First Pivot (`v1.1.0`)

- **Immediate Custom-First Pivot (`hillclimb_gate.py check-route`):** Right after Phase 0 Silicon X-Ray + Phase 1 Weight X-Ray + `w00` Golden Oracle + Phase 1.0 public drafter check (minutes `15–20`), `check-route` computes **tamper-resistant** hardware ceilings. If **`min(CCS_decode, CCS_prefill) < 65%`**, stop tweaking stock CLI flags immediately and build **Phase 2A: Custom Fused Bare-Metal Engine** tailored hand-in-glove to the X-Ray (`2A-1` zero-spill core kernels → `2A-2` full-layer parity lock → `2A-3` drafter + GPU-resident sampling + prefix cache).
- **Mandatory Multi-Wave, Multi-Hour Floor & Split-Regime `CCS`:** Default campaigns require **`>= 12` non-`BASE` waves AND `>= 2.5` active GPU hours** (`4` waves / `0.5 h` ONLY for already-optimized baselines) and report Decode & Prefill `CCS` separately so neither regime hides behind averaging. Graduation is **hard-blocked** on stock engines at `min CCS < 65%`, and anti-sandbagging (`check-target --workdir`) rejects ceilings `< 85%` of physics floor. Only true dual-regime saturation (`min CCS >= 85%`) bypasses the floor early!
- **X-Ray-Anchored Dynamic Targeting + 3-Breaker Circuit Breaker:** `R_phys >= 3.0× -> max(3.0×, 0.80×R_phys)`; `1.5–3.0× -> 0.85×R_phys`; `< 1.5× -> 0.90×R_phys`. Post-floor breakers stop wheel-spinning cleanly (`2× < +3%` at `min CCS >= 75%`, 3 orthogonal kills, or 4 waves / `>= 4` GPU hrs `< +5%` → 10-min `blind-council` paradigm pivot).
- **Never accept back-of-napkin calculations as hard constraints** — separate measured silicon pin/ISA bounds from breakable software conceits, demand a first-principles proof + 5–15 min falsification probe, and keep multi-turn hill-climbing until empirical saturation.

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
