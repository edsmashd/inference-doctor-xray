# Phase 0 — Zero-Assumptions Bare-Metal Silicon X-Ray (`M1–M5`)

Never take vendor boost-clock specs, sparse marketing TOPS, or OS launch-tax folklore as physics. Before loading any model, run a **45–60 s full-TDP thermal soak** on the isolated staging GPU (`GPU 1`) logging power (W), sustained shader clock, and temperature, then execute **M1–M5** (~10 minutes total) to produce `silicon_truth.json` and `SILICON_REPORT.md`.

## M1 — Cache-to-DRAM Working-Set Sweep (`4 MiB -> 16 GiB`, `90 s`)
- Stream 128-bit vector reads across power-of-two ring buffers (`4, 8, 16, 32, 48, 64, 96, 128, 256, 512 MiB, 1–16 GiB`).
- Simulate exact compulsory active bytes (`n=200` hot iterations over rotating buffers strictly larger than L3/MALL).
- **Outputs:** L2 BW (`TB/s`), L3/MALL plateau BW (`TB/s`), **exact MALL capacity cliff (`MiB`)** (dictates max prefill `chunk` & intermediate buffer size), and `p50`/`p95` **sustained GDDR/HBM DRAM ceiling (`GB/s`)**.

## M2 — All-Opcode Matrix, VALU Co-Issue & SFU Roofline (`120 s`, post-soak)
- Measure pure register-resident throughput for every native matrix opcode (`f16`, `bf16`, `iu8`, `fp8_fp8`, dense `iu4`, 2:4 sparse `v_swmmac` / `mma.sp`).
- **Disassembly Check:** Verify `2 * M * N * K` ops/instruction directly in ISA; never confuse `191 TFLOPS` FP16 with `383 TOPS` INT8 or forget `1 TOPS = 0.5 TMAC/s`.
- **VALU Co-Issue Sweep:** Interleave `WMMA + k:1 VALU` (`k = 1, 2, 4, 8`) to measure free dequant/unpack budget before VALU saturates.
- **SFU Floor:** Measure pure `exp2f` (`Gexp/s`) for FlashAttention softmax bounds.

## M3 — Load/Compute Overlap & Occupancy Cliff Ladder (`T = 1..256`, `110 s`)
- On 4 rotating FFN-sized weight matrices (`> 500 MB >> MALL`), time: (a) Load-only, (b) LDS-Compute-only, (c) Combined `Load + Compute`.
- Compute the **exact Verify Ridge**:
  $$B_{\text{ridge}} = \frac{b \cdot P_{\text{sust}}}{16 \cdot BW_{\text{sust}}}$$
  (denominator is **`16`**, not `8`, because `1 TOPS = 2 ops = 1 MAC` and `b` is bits/weight!).
- Inspect ELF `vgpr_count` and `lds_bytes` at every tile tier to expose discrete occupancy cliffs (`96/120/168/200` VGPRs, `>32 KiB` LDS).

## M4 — Staged GEMM K-Loop Ablation (`T = 1024`, `90 s`)
- Progressively strip a representative quantized GEMM: (1) full baseline -> (2) defer rank-1 `mn·sa` dot-product outside K-loop -> (3) remove in-loop FP32 accumulator flush -> (4) strip nibble unpack -> (5) LDS-only.
- Attributes exact milliseconds & TOPS to each software stage before writing engine code.

## M5 — OS / Driver / WDDM / PCIe / Graph, Compiler Barrier & Priority Probe (`120 s`)
- Time a 450-kernel launch train: direct stream vs HIP/CUDA Graph (`us/launch`) + **multi-shape dynamic graph stress test** (catches Windows WDDM HIP Graph deadlocks immediately!).
- **2-Second Compiler / Barrier Sanity Micro-Probe:** Run a small shared-memory/LDS + MMA/WMMA reduction checking for `0` NaNs and exact reference match (catches LLVM/ROCm/CUDA barrier codegen bugs such as missing `s_wait_dscnt 0` before `s_barrier_signal` in Minute 5 instead of Wave 9!).
- **OS Process Priority & Host-Contention Hygiene:** Verify benchmark/server processes run at **`Normal` or `High` priority** (never inherited `BelowNormal`/`Idle`, which adds 7–15% WDDM/launch latency drag), enforce **same-GPU-index apples-to-apples comparisons**, and keep sibling GPUs idle during certification & `A/B/A` (`gpu_guard.py check-env` & `gpu_guard.py run --priority high`).
- Time `StreamSynchronize` vs pinned host-memory `ZSYNC` (`p50`/`p95` `us`).
- Time `H2D`, `D2H`, and `D2D` VRAM copies on a realistic `164 MB` KV snapshot (exposes `2.3 GB/s` PCIe/eGPU traps vs `381 GB/s` D2D VRAM!).
