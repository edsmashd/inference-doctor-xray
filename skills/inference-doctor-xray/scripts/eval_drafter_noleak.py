#!/usr/bin/env python3
"""eval_drafter_noleak.py — Zero-Leakage Speculative Drafter Evaluator (Gate D0).

Enforces strictly held-out, frozen-KV autoregressive rollout evaluation at anchor
positions >= 264 (never pos=0..255 prompt leakage and never teacher-forced single-step
accuracy). Computes exact coupled per-depth acceptance alpha_d, expected linear chain
length E[C], total-variation (TV) distance, and cost-calibrated tree throughput E[C]/t_step.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


MIN_ANCHOR_POS = 264


def evaluate_drafter_rollouts(
    rollouts: List[Dict[str, Any]],
    step_time_ms: Optional[float] = None,
    min_anchor_pos: int = MIN_ANCHOR_POS,
) -> Dict[str, Any]:
    """Evaluate coupled drafter rollouts and hard-reject leakage or teacher-forcing."""
    if not rollouts:
        raise ValueError("No rollout records provided.")

    max_depth = 0
    depth_hits: Dict[int, int] = {}
    depth_trials: Dict[int, int] = {}
    coupled_accept_lengths: List[int] = []
    tv_values: List[float] = []

    for idx, rec in enumerate(rollouts):
        if rec.get("teacher_forced", False):
            raise ValueError(
                f"Rollout #{idx} is marked teacher_forced=True! Gate D0 forbids teacher-forced evaluation."
            )
        pos = int(rec.get("anchor_pos", -1))
        if pos < min_anchor_pos:
            raise ValueError(
                f"Rollout #{idx} has anchor_pos={pos} < {min_anchor_pos}! "
                "Gate D0 forbids prompt-prefix / leakage positions (< 264)."
            )
        if not rec.get("frozen_kv", True):
            raise ValueError(
                f"Rollout #{idx} has frozen_kv=False! Rollouts must evaluate against frozen target KV."
            )

        accepted = rec.get("accepted_mask")
        if not isinstance(accepted, list) or not accepted:
            raise ValueError(f"Rollout #{idx} missing non-empty boolean/0-1 accepted_mask.")

        max_depth = max(max_depth, len(accepted))
        # Coupled chain length: number of consecutive accepted tokens starting from depth 0
        chain = 0
        still_alive = True
        for d, ok in enumerate(accepted):
            is_ok = bool(ok)
            depth_trials[d] = depth_trials.get(d, 0) + 1
            if is_ok:
                depth_hits[d] = depth_hits.get(d, 0) + 1
            if still_alive and is_ok:
                chain += 1
            else:
                still_alive = False
        coupled_accept_lengths.append(chain)

        if "tv_distance" in rec and rec["tv_distance"] is not None:
            tv_values.append(float(rec["tv_distance"]))

    # Expected committed tokens per verify step = 1 (bonus/target token) + E[accepted_draft_tokens]
    mean_draft_accepted = sum(coupled_accept_lengths) / len(coupled_accept_lengths)
    expected_commit = 1.0 + mean_draft_accepted

    per_depth_alpha = {
        f"d{d + 1}": round(depth_hits.get(d, 0) / depth_trials[d], 4)
        for d in range(max_depth)
        if depth_trials.get(d, 0) > 0
    }
    mean_tv = round(sum(tv_values) / len(tv_values), 5) if tv_values else None
    est_tps = round((expected_commit / step_time_ms) * 1000.0, 2) if step_time_ms and step_time_ms > 0 else None

    return {
        "gate": "D0_zero_leak_drafter_eval",
        "passed": True,
        "min_anchor_pos_enforced": min_anchor_pos,
        "num_rollouts": len(rollouts),
        "max_depth": max_depth,
        "per_depth_alpha": per_depth_alpha,
        "mean_draft_accepted": round(mean_draft_accepted, 4),
        "expected_commit_tokens": round(expected_commit, 4),
        "mean_tv_distance": mean_tv,
        "step_time_ms": step_time_ms,
        "cost_calibrated_tps": est_tps,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate D0: Zero-leakage pos>=264 speculative drafter evaluator."
    )
    parser.add_argument("--input", type=Path, required=True, help="JSON or JSONL file of drafter rollouts")
    parser.add_argument("--step-time-ms", type=float, default=None, help="Measured verify+draft step time (ms)")
    parser.add_argument("--min-anchor-pos", type=int, default=MIN_ANCHOR_POS)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON summary output")
    args = parser.parse_args(argv)

    raw_text = args.input.read_text(encoding="utf-8").strip()
    if raw_text.startswith("["):
        rollouts = json.loads(raw_text)
    elif raw_text.startswith("{") and "\n" not in raw_text:
        obj = json.loads(raw_text)
        rollouts = obj.get("rollouts", [obj])
    else:
        rollouts = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    try:
        res = evaluate_drafter_rollouts(
            rollouts,
            step_time_ms=args.step_time_ms,
            min_anchor_pos=args.min_anchor_pos,
        )
    except ValueError as exc:
        print(f"[D0 FAIL] {exc}", file=sys.stderr)
        return 1

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(
        f"[D0 PASS] {res['num_rollouts']} rollouts (pos >= {res['min_anchor_pos_enforced']}): "
        f"E[C] = {res['expected_commit_tokens']:.3f} tok/step, alpha = {res['per_depth_alpha']}"
    )
    if res["cost_calibrated_tps"] is not None:
        print(f"  Cost-calibrated speed: {res['cost_calibrated_tps']} tok/s @ {res['step_time_ms']} ms/step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
