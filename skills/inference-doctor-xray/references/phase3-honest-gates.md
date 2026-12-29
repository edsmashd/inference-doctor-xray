# Phase 3 — Immutable Wave-0 Anti-Hallucination & Honest-Benchmarking Gates

Lock all evaluation prompts, reference token files, reference logits, and unit-test binaries at **Wave 0** inside `hillclimb_gate.py`. No wave may alter prompts, skip domains, or relax gates.

## Mandatory Gate Matrix

| Gate | Requirement | Exact Threshold |
|---|---|---|
| **E0 — Zero-Spill ELF & Cliff Audit** | `scripts/check_elf_spills.py` on **every** compiled kernel target | `vgpr_spill == 0`, `sgpr_spill == 0`, unexpected `private_bytes == 0` across **100% of production kernels**; flag VGPR/LDS occupancy cliff crossings |
| **D0 — Zero-Leakage Drafter Eval** | `scripts/eval_drafter_noleak.py` frozen-target-KV multi-depth rollout | Held-out Coding/Prose/Reasoning prompts strictly at **`pos >= 264`** (`T=1.0` & deployment `T`); zero prompt-prefix or teacher-forced leakage |
| **Q1 — Exact KLD & Spec Distribution** | Reference 1K/4K token KLD vs Wave-0 base logits + `G0` rejection unit test | Lossless: **`mean KLD == 0.000000`**; Lossy: **`mean KLD < 0.015`**, `p99 < 0.15`, `max < 2.5`; `G0 = PASS` |
| **Q2 — BFCL v3 Structural Hygiene** | Official BFCL v3 across all 5 categories + `G7` boundary/overflow test | **`>= baseline - 1.0 pp`**, **`invalid_json == 0`**, **`raw_leaks == 0`**, `G7 = PASS` |
| **Q3 — Full-Context RULER Needles** | Multi-depth RULER (`16K–128K`) + terminal-context 3-needle (`227K–256K`) + `G8`/`G9` cache tests | **`100%` (`15/15`) needle recall**, `G8` prefix hit `>= 99%`, `G9` L2 RAM restore exact |
| **Q4 — GSM8K + Paired HumanEval** | Real math + Python unit-test execution at `T=1.0` | `GSM8K >= baseline - 1.0 pp` AND **Paired `HumanEval` (`n >= 120–164`) `<= 1.0 pp` net drop** |
| **P0 — Textbook Sustained `tok/s`** | End-to-end `emitted_user_tokens / decode_wall_seconds` (cold server path) | **Normal Coding / Prose / Reasoning** MUST be reported strictly separately from **Tool Calling** and **Prefill (`1K/4K/24K/227K`)** |
