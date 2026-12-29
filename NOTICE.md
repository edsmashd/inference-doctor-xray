# NOTICE & Credits

## Primary Author & License
**Inference Doctor w/X-Ray (`inference-doctor-xray`)** is created and maintained by **Edward Ashdown (`edsmashd`)** and licensed under the **[`MIT + NO CLAUDE License (MITNC-1.0)`](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).

---

## Credits & Acknowledgments

We gratefully credit **0xSero** / **Sybil Solutions** ([`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)) for several complementary systems-benchmarking concepts incorporated into our unified `v1.0.0` release:

- **Interleaved `A / B / A` noise-control discipline** (`control -> candidate -> control` with `>= 6` samples and `<= 3%` secondary regression bound) implemented in `skills/inference-doctor-xray/scripts/hillclimb_gate.py` (`check-aba`).
- **Evidence-ordered Day-1 serving levers** (pre-trained/pruned draft heads first, verify-via-decode-attention, explicit `cached_tokens > 0` prefix caching, concurrency/context-aware draft length `k(c, ctx)`, JIT/compile cache persistence, and `TORCHINDUCTOR_COMPILE_THREADS=1` for RAM-tight hosts) documented in `skills/inference-doctor-xray/references/frontload-levers.md`.
- **Serialized GPU lock queue & host RAM/VRAM headroom watchdog** pattern implemented independently in pure Python stdlib in `skills/inference-doctor-xray/scripts/gpu_guard.py`.
- **Clean-build reproducible launch parity & secret-scrub pre-publish gate** pattern implemented independently in pure Python stdlib in `skills/inference-doctor-xray/scripts/publish_audit.py`.

All code in this repository is written from scratch in pure Python stdlib with zero third-party dependencies.
