#!/usr/bin/env python3
"""killtest_kernel_ab.py — Standalone Rotating-Buffer Kernel AB Kill-Test Gate.

Validates a 5-15 minute standalone kernel kill-test BEFORE authorizing multi-hour engine
integration or wave training. Enforces:
1. Rotating buffer working set >= 4x MALL/L2 cache cliff (prevents cache-resident mirages).
2. Zero ELF spills (Gate E0) on the candidate kernel.
3. Exact numerical parity (max_abs_diff == 0.0 for lossless, or <= max_abs_tol for lossy).
4. Net median latency win >= min_gain_pct (default 3.0%).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def evaluate_kernel_killtest(
    payload: Dict[str, Any],
    mall_cliff_mib: float,
    min_gain_pct: float = 3.0,
    lossless: bool = True,
    max_abs_tol: float = 0.0,
) -> Dict[str, Any]:
    reasons: List[str] = []

    working_set_mib = float(payload.get("working_set_mib", 0.0))
    required_ws = max(4.0 * mall_cliff_mib, 256.0)
    if working_set_mib < required_ws:
        reasons.append(
            f"Working set too small ({working_set_mib:.1f} MiB < {required_ws:.1f} MiB = 4x MALL cliff): "
            "cache-resident mirage risk."
        )

    spills = int(payload.get("elf_vgpr_spills", 0)) + int(payload.get("elf_sgpr_spills", 0))
    if spills > 0:
        reasons.append(f"Candidate kernel has {spills} ELF register spills (Gate E0 requires 0).")

    max_abs_diff = float(payload.get("max_abs_diff", float("inf")))
    allowed_tol = 0.0 if lossless else max_abs_tol
    if max_abs_diff > allowed_tol:
        reasons.append(
            f"Numerical mismatch: max_abs_diff={max_abs_diff} > allowed {allowed_tol}."
        )

    base_ms = float(payload.get("baseline_median_ms", 0.0))
    cand_ms = float(payload.get("candidate_median_ms", 0.0))
    if base_ms <= 0 or cand_ms <= 0:
        reasons.append("Invalid median timing (baseline_median_ms and candidate_median_ms must be > 0).")
        gain_pct = 0.0
    else:
        gain_pct = ((base_ms - cand_ms) / base_ms) * 100.0
        if gain_pct < min_gain_pct:
            reasons.append(
                f"Insufficient speedup: {gain_pct:+.2f}% < required +{min_gain_pct:.2f}% "
                f"({base_ms:.3f} ms -> {cand_ms:.3f} ms)."
            )

    passed = len(reasons) == 0
    return {
        "passed": passed,
        "wave_id": payload.get("wave_id", "unknown"),
        "kernel_name": payload.get("kernel_name", "unknown"),
        "working_set_mib": working_set_mib,
        "required_working_set_mib": required_ws,
        "elf_spills": spills,
        "max_abs_diff": max_abs_diff,
        "baseline_median_ms": base_ms,
        "candidate_median_ms": cand_ms,
        "speedup_pct": round(gain_pct, 2),
        "reasons": reasons,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify standalone rotating-buffer kernel AB kill-test before wave integration."
    )
    parser.add_argument("--input", type=Path, required=True, help="JSON file with standalone AB measurements")
    parser.add_argument("--silicon-truth", type=Path, default=None, help="Optional silicon_truth.json for MALL cliff")
    parser.add_argument("--mall-cliff-mib", type=float, default=64.0)
    parser.add_argument("--min-gain-pct", type=float, default=3.0)
    parser.add_argument("--lossy", action="store_true", help="Allow non-zero max_abs_tol")
    parser.add_argument("--max-abs-tol", type=float, default=1e-4)
    parser.add_argument("--out", type=Path, default=None, help="Output kill-test verdict JSON")
    args = parser.parse_args(argv)

    mall = args.mall_cliff_mib
    if args.silicon_truth is not None and args.silicon_truth.exists():
        st = json.loads(args.silicon_truth.read_text(encoding="utf-8"))
        mall = float(st["memory"]["mall_cliff_mib"])

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    verdict = evaluate_kernel_killtest(
        payload,
        mall_cliff_mib=mall,
        min_gain_pct=args.min_gain_pct,
        lossless=not args.lossy,
        max_abs_tol=args.max_abs_tol,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")

    if verdict["passed"]:
        print(
            f"[KILL-TEST PASS] {verdict['kernel_name']}: "
            f"{verdict['baseline_median_ms']:.3f} ms -> {verdict['candidate_median_ms']:.3f} ms "
            f"({verdict['speedup_pct']:+.2f}%), ws={verdict['working_set_mib']:.0f} MiB, 0 spills."
        )
        return 0

    print(f"[KILL-TEST FAIL] {verdict['kernel_name']}:", file=sys.stderr)
    for r in verdict["reasons"]:
        print(f"  - {r}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
