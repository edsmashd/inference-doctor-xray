# Phase 3 — Immutable Wave-0 Anti-Hallucination & Honest-Benchmarking Gates

Lock all evaluation prompts, reference token files, reference logits, and unit-test binaries at **Wave 0** inside `hillclimb_gate.py`. No wave may alter prompts, skip domains, or relax gates.

## Mandatory Gate Matrix

| Gate | Requirement | Exact Threshold |
|---|---|---|
| **E0 — Zero-Spill ELF & Cliff Audit** | `scripts/check_elf_spills.py` on **every** compiled kernel target | `vgpr_spill == 0`, `sgpr_spill == 0`, unexpected `private_bytes == 0` across **100% of production kernels**; flag VGPR/LDS occupancy cliff crossings |
| **D0 — Zero-Leakage Drafter Eval & `D0-Parity`** | `scripts/eval_drafter_noleak.py` frozen-target-KV multi-depth rollout + 60s reference logit parity check | Held-out Coding/Prose/Reasoning prompts strictly at **`pos >= 264`** (`T=1.0` & deployment `T`); custom drafter loader matches reference (`max_abs_diff < 1e-3`, `top1 == 100%`) |
| **Q1 — Exact KLD & Spec Distribution** | Reference 1K/4K token KLD vs **immutable Wave-0 base logits (`w00`)** + `G0` rejection unit test | Lossless: **`mean KLD == 0.000000`**; Lossy: **`mean KLD < 0.015`**, `p99 < 0.15`, `max < 2.5`; never chain `w(N) vs w(N-1)`! |
| **Q2 — BFCL v3 Structural Hygiene (Every `KEEP`/Quant Wave!)** | Official BFCL v3 across all 5 categories + `G7` boundary/overflow test + **per-`KEEP` JSON/leak check** | **`>= baseline - 1.0 pp`**, **`invalid_json == 0`**, **`raw_leaks == 0`** (enforced on EVERY `KEEP`/quant wave by `validate_accounting()`!) |
| **Q3 — Full-Context RULER Needles & Prefix Fuzz** | Multi-depth RULER (`16K–128K`) + terminal-context 3-needle (`227K–256K`) + multi-length fuzz `{1, 7, 9, 33, 1025, 4097}` | **`100%` needle recall**, `same_branch cache_n > 0` AND `diverge cache_n == 0`, `G9` L2 RAM restore exact |
| **Q4 — GSM8K + Paired HumanEval** | Real math + Python unit-test execution at `T=1.0` | `GSM8K >= baseline - 1.0 pp` AND **Paired `HumanEval` (`n >= 120–164`) `<= 1.0 pp` net drop** |
| **P0 — Textbook Sustained `tok/s`, Priority & Dual-Temp** | End-to-end `emitted_user_tokens / decode_wall_seconds` at **`Normal`/`High` OS priority** (`gpu_guard check-env`) | **Normal** strictly separate from **Tool Calling** & **Prefill**; log `measured_step_ms` + `avg_mtp` together; reject `BelowNormal`/`Idle`; cert waves require **both `T=0.0` AND `T=1.0` (`>= 2` cold repeats)** |
