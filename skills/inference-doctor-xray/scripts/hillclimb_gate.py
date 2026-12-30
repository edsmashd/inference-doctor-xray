#!/usr/bin/env python3
"""hillclimb_gate.py — Hardened v1.1.0 State-Machine & Accounting Enforcer.

Enforces watertight zero-priors, custom-first, anti-hallucination hill-climbing:
  - Phase 0 (`silicon_truth.json`, exact divisor-16 integer), Phase 1 (`model_xray.json`),
    and Golden Oracle (`w00_kld_ref.json`) required before Wave 1.
  - Speculation-decoupled `check-route` persists `route_decision.json` bound by SHA-256
    prefixes; never conflates missing drafter with bad engine kernels; models MoE batch-union
    and compute-bound verify floors; selects opcodes compatible with active quant precision.
  - `validate_accounting` rejects NaN/Inf/negatives, enforces strict decision/category enums,
    VGPR/SGPR/private-byte 0-spill gates, `lossless` (0.0), `cross_backend_parity` (<=0.005),
    and `lossy` (<0.015) modes, and blocks blended tool+normal headlines.
  - `evaluate_saturation` reads metrics & `custom_engine_built` strictly from `KEEP` entries
    (never `KILL`/`DEFER`), computes Pareto-consistent `min(ccs_decode, ccs_prefill)` on a
    SINGLE `KEEP` config (zero Frankenstein cross-wave max-mixing), requires split CCS +
    speedup, blocks stock graduation at `min CCS < 65%`, enforces mandatory campaign floors
    (`>= 12` waves / `>= 2.5` active GPU hrs unless dual-regime `>= 85%` saturation), and
    provides two auditable anti-deadlock escape hatches (`custom_pivot_veto` and
    `blind_council_exhausted_receipt`).
  - Hash-chains `waves_ledger.jsonl` (`prev_entry_sha256` -> `entry_sha256`), enforces unique
    `wave_id` and monotonic UTC timestamps, serializes strictly with `allow_nan=False`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


LOSSY_KLD_MAX = 0.015
CROSS_BACKEND_KLD_MAX = 0.005
KILLTEST_HOURS_THRESHOLD = 0.5
SATURATION_DRAM_PCT = 90.0
SATURATION_CONSECUTIVE_KILLS = 3
MIN_AMBITION_SPEEDUP_X = 3.0
CUSTOM_PIVOT_CCS_PCT = 65.0
HYBRID_PIVOT_CCS_PCT = 75.0
CCS_DIMINISHING_FLOOR_PCT = 75.0
CCS_SATURATED_PCT = 85.0
DEFAULT_MIN_WAVES = 12
DEFAULT_MIN_ACTIVE_GPU_HOURS = 2.5
ALREADY_OPT_MIN_WAVES = 4
ALREADY_OPT_MIN_ACTIVE_GPU_HOURS = 0.5
MAX_STOCK_WAVES_ON_CUSTOM_ROUTE = 2
CEILING_SANDBAG_FLOOR_RATIO = 0.85
ABA_HARD_MIN_SAMPLES = 6
ABA_HARD_MAX_REGRESSION_PCT = 3.0
ALLOWED_DECISIONS = {"BASE", "KEEP", "KILL", "DEFER"}
ALLOWED_REGIMES = {"decode", "prefill", "both", "infra"}
DEFAULT_MIN_DECODE_WAVES = 4
DEFAULT_MIN_PREFILL_WAVES = 4
ALREADY_OPT_MIN_DECODE_WAVES = 2
ALREADY_OPT_MIN_PREFILL_WAVES = 2
MAX_CONSECUTIVE_SINGLE_REGIME_WAVES = 3
DECODE_STEP_BW_HARD_FLOOR_PCT = 75.0
DECODE_STEP_BW_SATURATED_PCT = 88.0
DECODE_STEP_BW_REPACK_WARN_PCT = 8.0
VERIFY_FLOOR_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 48, 64)
ALLOWED_CATEGORIES = {
    "memory",
    "compute",
    "kernel",
    "speculation",
    "quantization",
    "cache",
    "runtime",
    "scheduling",
    "engine",
}
PRECISION_COMPAT_BY_MODE = {
    "bf16_lossless": {"bf16", "f16", "wmma_bf16", "wmma_f16", "wmma_fp16"},
    "f16_lossless": {"f16", "bf16", "wmma_f16", "wmma_fp16", "wmma_bf16"},
    "fp8": {"fp8", "wmma_fp8", "bf16", "f16", "wmma_f16", "wmma_bf16"},
    # Separate W4A8 (iu8/fp8 activations — lossless/near-lossless) from W4A4 (iu4 activations — lossy!)
    "int4_quant": {"iu8", "fp8", "wmma_iu8", "wmma_fp8", "bf16", "f16", "wmma_fp16"},
    "int4_w4a8": {"iu8", "fp8", "wmma_iu8", "wmma_fp8", "bf16", "f16", "wmma_fp16"},
    "int4_w4a4_lossy": {"iu4", "wmma_iu4", "iu8", "fp8", "wmma_iu8", "wmma_fp8", "bf16", "f16", "wmma_fp16"},
    "int8_quant": {"iu8", "fp8", "wmma_iu8", "wmma_fp8", "bf16", "f16", "wmma_fp16"},
}
REQUIRED_AUDIT_PILLARS = {
    "decode_kernel",
    "prefill_compute",
    "drafter_asset",
    "spec_geometry",
    "kv_serving",
}
ALPHA_CONVERGENCE_PCT = 5.0
MAX_FINAL_SQUEEZE_ROUNDS = 6
MAX_CONSECUTIVE_ZERO_GAIN_ROUNDS = 2


def _validate_final_squeeze_receipt(
    entry: Dict[str, Any],
    *,
    lagging_regime: Optional[str] = None,
    logged_kill_waves: int = 0,
) -> Tuple[bool, str, str]:
    """Validate an independent 5-pillar Final Squeeze adversarial audit receipt (v1.3.0).

    Enforces:
      - >= 1 distinct non-'self' independent auditor ID
      - ALL 5 orthogonal pillars ('decode_kernel', 'prefill_compute', 'drafter_asset',
        'spec_geometry', 'kv_serving')
      - Separate finite non-negative `estimated_remaining_alpha_decode_pct` AND
        `estimated_remaining_alpha_prefill_pct` (max < 5.0% for clean convergence!)
      - When `lagging_regime` is set ('prefill' or 'decode'), requires >= 1 failed
        kill-test STRICTLY inside that lagging regime before empirical escape passes!
    """
    rcpt = entry.get("blind_council_exhausted_receipt")
    if not isinstance(rcpt, dict):
        return False, "missing", "No blind_council_exhausted_receipt provided."

    doc = str(rcpt.get("council_doc", "") or "").strip()
    if not doc:
        return False, "invalid", "blind_council_exhausted_receipt missing non-empty council_doc."

    worker_id = str(entry.get("worker_id", "") or "").strip().lower()
    raw_ids = rcpt.get("independent_auditor_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        return (
            False,
            "self_signed_rejected",
            "blind_council_exhausted_receipt rejected: missing non-empty independent_auditor_ids (self-signed audits are forbidden!).",
        )
    valid_ids = {
        str(x).strip()
        for x in raw_ids
        if str(x).strip() and str(x).strip().lower() not in {"self", "worker", "me", worker_id}
    }
    if not valid_ids:
        return (
            False,
            "self_signed_rejected",
            "blind_council_exhausted_receipt rejected: independent_auditor_ids cannot be 'self' or the worker_id.",
        )

    raw_pillars = rcpt.get("audited_pillars")
    pillars = {str(p).strip().lower() for p in raw_pillars} if isinstance(raw_pillars, list) else set()
    missing_pillars = sorted(REQUIRED_AUDIT_PILLARS - pillars)
    if missing_pillars:
        return (
            False,
            "missing_pillars",
            f"blind_council_exhausted_receipt rejected: missing required pillar(s) {missing_pillars} "
            f"(must cover all 5: {sorted(REQUIRED_AUDIT_PILLARS)}).",
        )

    verdict = str(rcpt.get("auditor_verdict", "") or "").strip().upper()
    if verdict not in {"EXHAUSTED", "CONTINUE"}:
        return (
            False,
            "invalid_verdict",
            f"blind_council_exhausted_receipt rejected: auditor_verdict must be 'EXHAUSTED' or 'CONTINUE' (got {verdict!r}).",
        )

    if (
        "estimated_remaining_alpha_decode_pct" not in rcpt
        or rcpt["estimated_remaining_alpha_decode_pct"] is None
        or "estimated_remaining_alpha_prefill_pct" not in rcpt
        or rcpt["estimated_remaining_alpha_prefill_pct"] is None
    ):
        return (
            False,
            "missing_split_alpha_estimate",
            "blind_council_exhausted_receipt rejected (v1.3.0): MUST provide BOTH "
            "estimated_remaining_alpha_decode_pct AND estimated_remaining_alpha_prefill_pct "
            "(single scalar cannot hide a lagging regime!).",
        )
    try:
        alpha_dec = _require_finite_nonneg(rcpt["estimated_remaining_alpha_decode_pct"], "estimated_remaining_alpha_decode_pct")
        alpha_pf = _require_finite_nonneg(rcpt["estimated_remaining_alpha_prefill_pct"], "estimated_remaining_alpha_prefill_pct")
    except ValueError as exc:
        return False, "invalid_alpha_estimate", f"blind_council_exhausted_receipt rejected: {exc}"

    max_alpha = max(alpha_dec, alpha_pf)
    audit_round = int(rcpt.get("audit_round", 0) or 0)
    failed_kt = int(rcpt.get("failed_killtests", 0) or 0)
    zero_gain_rounds = int(rcpt.get("consecutive_zero_gain_audit_rounds", 0) or 0)
    by_reg = rcpt.get("failed_killtests_by_regime") or {}
    if audit_round < 1:
        return False, "invalid_round", "blind_council_exhausted_receipt rejected: audit_round must be >= 1."

    # v1.4.0: Refuse EXHAUSTED if a >5% Phase 1.0 drafter winner was left unwired with no kill-test/exclusion
    if rcpt.get("phase10_winner_unwired") is True and not str(
        rcpt.get("phase10_winner_killtest_or_exclusion", "") or ""
    ).strip():
        return (
            False,
            "phase10_winner_unwired",
            "blind_council_exhausted_receipt rejected (v1.4.0): phase10_winner_unwired=true requires a "
            "non-empty phase10_winner_killtest_or_exclusion documenting why the #1 Phase 1.0 drafter was skipped.",
        )

    # Enforce lagging-regime kill-test proof so 4 decode kill-tests cannot sign off lagging prefill!
    if lagging_regime in ("prefill", "decode"):
        lag_kt = int(by_reg.get(lagging_regime, 0) or 0) if isinstance(by_reg, dict) else 0
        if lag_kt < 1:
            return (
                False,
                "lagging_regime_untested",
                f"blind_council_exhausted_receipt rejected: lagging_regime='{lagging_regime}' has "
                f"failed_killtests_by_regime['{lagging_regime}']={lag_kt} (< 1). "
                f"Run at least 1 real kill-test strictly inside '{lagging_regime}' before graduating!",
            )

    # Empirical anti-infinite-loop escape hatches (prevent fantasy auditors from looping forever)
    # v1.4.0: Cross-check against real logged KILL waves or explicit failed_killtest_wave_ids!
    raw_kt_ids = rcpt.get("failed_killtest_wave_ids")
    has_kt_wave_refs = isinstance(raw_kt_ids, list) and any(str(x).strip() for x in raw_kt_ids)
    empirical_escape = (
        (zero_gain_rounds >= MAX_CONSECUTIVE_ZERO_GAIN_ROUNDS and failed_kt >= 2)
        or (audit_round >= MAX_FINAL_SQUEEZE_ROUNDS and failed_kt >= 2)
    )
    if empirical_escape:
        if logged_kill_waves < 2 and not has_kt_wave_refs:
            return (
                False,
                "unverified_killtest_count",
                f"blind_council_exhausted_receipt rejected (v1.4.0): empirical escape claims "
                f"failed_killtests={failed_kt}, but only {logged_kill_waves} KILL wave(s) are logged in ledger "
                "and no failed_killtest_wave_ids were provided.",
            )
        return (
            True,
            "empirical_exhaustion_escape",
            f"Independent 5-pillar Final Squeeze empirical escape triggered (round {audit_round}, "
            f"zero_gain_rounds={zero_gain_rounds}, failed_killtests={failed_kt}, "
            f"alpha_dec={alpha_dec:.1f}%, alpha_pf={alpha_pf:.1f}%).",
        )

    if max_alpha >= ALPHA_CONVERGENCE_PCT:
        return (
            False,
            "alpha_remaining_too_high",
            f"Independent 5-pillar Final Squeeze Audit (round {audit_round}) estimates "
            f"alpha_decode={alpha_dec:.1f}%, alpha_prefill={alpha_pf:.1f}% "
            f"(max {max_alpha:.1f}% >= {ALPHA_CONVERGENCE_PCT:.1f}% threshold) — "
            "graduation DENIED; execute 15-min kill-tests on the lagging regime and re-audit!",
        )

    if verdict == "CONTINUE":
        return (
            False,
            "continue_required",
            f"Independent 5-pillar Final Squeeze Audit (round {audit_round}) returned "
            "verdict='CONTINUE' — graduation DENIED; execute 15-min kill-tests on the auditor's top levers!",
        )

    if failed_kt < 1:
        return (
            False,
            "missing_killtests",
            "blind_council_exhausted_receipt rejected: failed_killtests must be >= 1.",
        )

    return (
        True,
        "alpha_converged_verified",
        f"Independent 5-pillar Final Squeeze Audit converged ({len(valid_ids)} auditor(s), round {audit_round}, "
        f"verdict={verdict}, alpha_dec={alpha_dec:.1f}%, alpha_pf={alpha_pf:.1f}% < {ALPHA_CONVERGENCE_PCT:.1f}%, "
        f"failed_killtests={failed_kt}).",
    )


def _sha256_file_prefix(path: Path, max_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        remaining = max_bytes
        while remaining > 0:
            chunk = f.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()[:16]


def _entry_digest(entry_without_digest: Dict[str, Any]) -> str:
    canonical = json.dumps(entry_without_digest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _require_finite_pos(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite positive number (got bool).")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive number (got {val!r}).") from exc
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0 (got {f!r}).")
    return f


def _require_finite_nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite non-negative number (got bool).")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative number (got {val!r}).") from exc
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0 (got {f!r}).")
    return f


def _select_compatible_tops(
    compute: Dict[str, Any],
    *,
    precision_mode: str = "auto",
    model_bpw: float = 4.5,
) -> Tuple[str, float]:
    primary_name = str(compute["primary_opcode"])
    primary_tops = _require_finite_pos(compute["sustained_tops"], "compute.sustained_tops")
    secondary_raw = compute.get("secondary_opcodes") or {}
    compat_map = compute.get("opcode_dtype_compat") or {}

    if precision_mode == "auto":
        if model_bpw >= 14.0:
            precision_mode = "bf16_lossless"
        elif model_bpw >= 7.0:
            precision_mode = "int8_quant"
        else:
            precision_mode = "int4_quant"

    allowed_tags = PRECISION_COMPAT_BY_MODE.get(precision_mode, set())
    candidates: List[Tuple[str, float]] = [(primary_name, primary_tops)]
    for name, tops_val in secondary_raw.items():
        tops = _require_finite_pos(tops_val, f"compute.secondary_opcodes.{name}")
        lname = str(name).lower()
        explicit_compat = compat_map.get(name)
        if isinstance(explicit_compat, list) and explicit_compat:
            if precision_mode in explicit_compat or any(t in allowed_tags for t in explicit_compat):
                candidates.append((str(name), tops))
        elif not allowed_tags or any(tok in lname for tok in allowed_tags):
            candidates.append((str(name), tops))

    return max(candidates, key=lambda kv: kv[1])


def load_xray_physics(
    workdir: Path,
    *,
    precision_mode: str = "auto",
) -> Dict[str, Any]:
    """Read tamper-resistant physical specs from silicon_truth.json + model_xray.json."""
    st_path = workdir / "silicon_truth.json"
    mx_path = workdir / "model_xray.json"
    if not st_path.exists():
        raise FileNotFoundError(f"Phase 0 missing: {st_path}")
    if not mx_path.exists():
        raise FileNotFoundError(f"Phase 1 missing: {mx_path}")

    st = json.loads(st_path.read_text(encoding="utf-8"))
    mx = json.loads(mx_path.read_text(encoding="utf-8"))

    divisor = st.get("rooflines", {}).get("formula_divisor")
    if isinstance(divisor, bool) or not isinstance(divisor, int) or divisor != 16:
        raise ValueError("silicon_truth.json invalid: formula_divisor must be exact integer 16.")

    dram_sust_gbs = _require_finite_pos(st["memory"]["dram_sust_gbs"], "memory.dram_sust_gbs")
    fp = mx["footprint"]
    topo = mx.get("topology", {})
    total_bytes = _require_finite_pos(fp["total_bytes"], "footprint.total_bytes")
    active_bytes = _require_finite_pos(
        fp.get("active_bytes_decode_b1", fp["active_bytes_per_token_est"]),
        "footprint.active_bytes_per_token_est",
    )
    if active_bytes > total_bytes * 1.001:
        raise ValueError(
            f"model_xray.json invalid: active_bytes ({active_bytes:.0f}) > total_bytes ({total_bytes:.0f})."
        )
    total_params = _require_finite_pos(fp["total_params"], "footprint.total_params")
    model_bpw = _require_finite_pos(fp.get("effective_bpw", (total_bytes * 8.0) / total_params), "effective_bpw")

    best_opcode, best_tops = _select_compatible_tops(
        st["compute"], precision_mode=precision_mode, model_bpw=model_bpw
    )
    active_weight_gb = active_bytes / 1e9

    if fp.get("active_params_prefill") is not None:
        active_params_prefill_b = _require_finite_pos(fp["active_params_prefill"], "footprint.active_params_prefill") / 1e9
    else:
        token_embd_b = float(fp.get("token_embd_bytes", 0) or 0)
        out_head_b = float(fp.get("output_head_bytes", 0) or 0)
        non_embd_bytes = max(1.0, active_bytes - (0.0 if out_head_b == 0.0 else out_head_b))
        # Rough fallback if older model_xray.json lacked active_params_prefill
        active_params_prefill_b = (total_params * min(1.0, non_embd_bytes / max(total_bytes - token_embd_b, 1.0))) / 1e9

    active_params_prefill_b = max(1e-6, min(active_params_prefill_b, total_params / 1e9))

    return {
        "dram_sust_gbs": dram_sust_gbs,
        "best_opcode": best_opcode,
        "best_soaked_tops": best_tops,
        "model_bpw": model_bpw,
        "active_weight_gb": active_weight_gb,
        "active_params_b": active_params_prefill_b,
        "total_params_b": total_params / 1e9,
        "b1_dram_floor_ms": (active_weight_gb / dram_sust_gbs) * 1000.0,
        "routed_expert_weight_gb_b1": float(fp.get("routed_expert_bytes_b1", 0) or 0) / 1e9,
        "repack_overhead_pct": float(fp.get("repack_overhead_pct", 0.0) or 0.0),
        "is_moe": bool(topo.get("is_moe", False)),
        "expert_count": int(topo.get("expert_count", 0) or 0),
        "expert_used_count": int(topo.get("expert_used_count", 0) or 0),
        "silicon_sha256_prefix": _sha256_file_prefix(st_path),
        "model_xray_sha256_prefix": _sha256_file_prefix(mx_path),
    }


def evaluate_engine_route(
    *,
    dram_sust_gbs: float,
    best_soaked_tops: float,
    active_weight_gb: float,
    active_params_b: float,
    stock_decode_tps: float,
    stock_prefill_tps: float,
    stock_spec_tps: Optional[float] = None,
    best_drafter_ec: float = 1.0,
    drafter_min_ms: float = 0.0,
    verify_batch_size: int = 1,
    kv_read_gb_per_step: float = 0.0,
    is_moe: bool = False,
    expert_count: int = 0,
    expert_used_count: int = 0,
    moe_routed_weight_gb_b1: float = 0.0,
) -> Dict[str, Any]:
    """Speculation-decoupled, MoE- & compute-aware X-Ray routing gate.

    Compares pure B=1 kernel efficiency apples-to-apples against B=1 DRAM ceiling,
    and evaluates speculative efficiency separately ONLY when `stock_spec_tps` is
    provided — so an H100 TRT-LLM/SGLang stack running fast B=1 without a drafter
    is NEVER falsely ordered to rewrite CUDA!
    """
    dram_sust_gbs = _require_finite_pos(dram_sust_gbs, "dram_sust_gbs")
    best_soaked_tops = _require_finite_pos(best_soaked_tops, "best_soaked_tops")
    active_weight_gb = _require_finite_pos(active_weight_gb, "active_weight_gb")
    active_params_b = _require_finite_pos(active_params_b, "active_params_b")
    stock_decode_tps = _require_finite_pos(stock_decode_tps, "stock_decode_tps")
    stock_prefill_tps = _require_finite_pos(stock_prefill_tps, "stock_prefill_tps")
    best_drafter_ec = _require_finite_pos(best_drafter_ec, "best_drafter_ec")
    if best_drafter_ec < 1.0:
        raise ValueError("best_drafter_ec must be >= 1.0.")
    drafter_min_ms = _require_finite_nonneg(drafter_min_ms, "drafter_min_ms")
    kv_read_gb_per_step = _require_finite_nonneg(kv_read_gb_per_step, "kv_read_gb_per_step")
    b_ver = max(1, int(verify_batch_size))

    mem_eff = 0.90
    spec_eff = 0.85
    comp_eff_prefill = 0.45 if is_moe else 0.65

    # Pure B=1 decode kernel ceiling (apples-to-apples with stock_decode_tps)
    t_b1_floor_s = (active_weight_gb + kv_read_gb_per_step) / (mem_eff * dram_sust_gbs)
    c_practical_b1 = 1.0 / t_b1_floor_s
    ccs_kernel_b1_pct = (stock_decode_tps / c_practical_b1) * 100.0

    # Verify batch floor (accounts for MoE unique-expert union AND compute-bound verify ridge)
    verify_weight_gb = active_weight_gb + kv_read_gb_per_step
    if is_moe and expert_count > 0 and expert_used_count > 0 and moe_routed_weight_gb_b1 > 0 and b_ver > 1:
        uniq = expert_count * (1.0 - (1.0 - expert_used_count / expert_count) ** b_ver)
        exp_mult = max(1.0, uniq / expert_used_count)
        verify_weight_gb = (active_weight_gb - moe_routed_weight_gb_b1) + moe_routed_weight_gb_b1 * exp_mult + kv_read_gb_per_step

    t_verify_mem_s = verify_weight_gb / (mem_eff * dram_sust_gbs)
    t_verify_cmp_s = (2.0 * active_params_b * b_ver) / (comp_eff_prefill * best_soaked_tops * 1000.0)
    t_verify_floor_s = max(t_verify_mem_s, t_verify_cmp_s)

    c_practical_spec: Optional[float] = None
    ccs_spec_pct: Optional[float] = None
    if best_drafter_ec > 1.0:
        # Floor against B=1 prevents drafter_min_ms inflation from sandbagging ceiling
        raw_spec = (spec_eff * best_drafter_ec) / (t_verify_floor_s + (drafter_min_ms / 1000.0))
        c_practical_spec = max(c_practical_b1, raw_spec)
        if stock_spec_tps is not None:
            stock_spec_tps = _require_finite_pos(stock_spec_tps, "stock_spec_tps")
            ccs_spec_pct = (stock_spec_tps / c_practical_spec) * 100.0

    c_practical_prefill = (comp_eff_prefill * best_soaked_tops * 1000.0) / (2.0 * active_params_b)
    ccs_prefill_pct = (stock_prefill_tps / c_practical_prefill) * 100.0

    # Apples-to-apples decode CCS: speculative ONLY when stock_spec_tps was actually measured
    if ccs_spec_pct is not None:
        ccs_decode_pct = ccs_spec_pct
        c_practical_decode = float(c_practical_spec)
        decode_regime = "speculative"
    else:
        ccs_decode_pct = ccs_kernel_b1_pct
        c_practical_decode = c_practical_b1
        decode_regime = "b1_dense"

    min_ccs_pct = min(ccs_decode_pct, ccs_prefill_pct)

    if min_ccs_pct < CUSTOM_PIVOT_CCS_PCT:
        route = "IMMEDIATE_CUSTOM_FUSED_ENGINE"
        reason = (
            f"Stock engine leaves massive headroom (min CCS={min_ccs_pct:.1f}% < {CUSTOM_PIVOT_CCS_PCT:.0f}% "
            f"[{decode_regime}={ccs_decode_pct:.1f}%, prefill={ccs_prefill_pct:.1f}%]): "
            "STOP stock CLI flag tuning immediately after w00 golden oracle + Phase 1.0 drafter check "
            "and enter Phase 2A Custom Fused Bare-Metal Engine (start with 2A-0 fork-vs-scratch)!"
        )
    elif min_ccs_pct < HYBRID_PIVOT_CCS_PCT:
        route = "HYBRID_CUSTOM_KERNELS"
        reason = (
            f"Stock engine lags on at least one regime (min CCS={min_ccs_pct:.1f}% in "
            f"[{CUSTOM_PIVOT_CCS_PCT:.0f}%, {HYBRID_PIVOT_CCS_PCT:.0f}%)): inject targeted fused custom "
            "kernels/extensions for the lagging regime."
        )
    elif best_drafter_ec > 1.0 and stock_spec_tps is None:
        route = "ENABLE_STOCK_SPECULATION"
        reason = (
            f"Stock kernels already near silicon peak (B=1={ccs_kernel_b1_pct:.1f}%, prefill={ccs_prefill_pct:.1f}%), "
            "and a pre-trained drafter is available: enable native speculative decoding first before considering "
            "any custom rewrite!"
        )
    else:
        route = "STOCK_ENGINE_HILLCLIMB"
        reason = (
            f"Stock engine already near silicon peak (min CCS={min_ccs_pct:.1f}% >= {HYBRID_PIVOT_CCS_PCT:.0f}%): "
            "hill-climb drafters, scheduling, and micro-kernels without a full engine rewrite."
        )

    # v1.4.0: Zero-overhead physical DRAM step floor across B=1..64 (dense + MoE unique-expert union)
    verify_dram_floor_ms_by_b: Dict[str, float] = {}
    for b_sz in VERIFY_FLOOR_BATCH_SIZES:
        b_w_gb = active_weight_gb + kv_read_gb_per_step
        if is_moe and expert_count > 0 and expert_used_count > 0 and moe_routed_weight_gb_b1 > 0 and b_sz > 1:
            uniq_b = expert_count * (1.0 - (1.0 - expert_used_count / expert_count) ** b_sz)
            exp_mult_b = max(1.0, uniq_b / expert_used_count)
            b_w_gb = (active_weight_gb - moe_routed_weight_gb_b1) + moe_routed_weight_gb_b1 * exp_mult_b + kv_read_gb_per_step
        verify_dram_floor_ms_by_b[str(b_sz)] = round((b_w_gb / dram_sust_gbs) * 1000.0, 3)

    return {
        "schema_version": "1.2",
        "route": route,
        "decode_regime": decode_regime,
        "is_moe": is_moe,
        "verify_batch_size": b_ver,
        "best_drafter_ec": round(best_drafter_ec, 3),
        "drafter_min_ms": round(drafter_min_ms, 3),
        "verify_floor_ms": round(t_verify_floor_s * 1000.0, 3),
        "b1_dram_floor_ms": round(((active_weight_gb + kv_read_gb_per_step) / dram_sust_gbs) * 1000.0, 3),
        "verify_dram_floor_ms_by_b": verify_dram_floor_ms_by_b,
        "c_practical_b1_tps": round(c_practical_b1, 2),
        "c_practical_spec_tps": round(c_practical_spec, 2) if c_practical_spec is not None else None,
        "c_practical_decode_tps": round(c_practical_decode, 2),
        "c_practical_prefill_tps": round(c_practical_prefill, 2),
        "stock_decode_tps": round(stock_decode_tps, 2),
        "stock_spec_tps": round(stock_spec_tps, 2) if stock_spec_tps is not None else None,
        "stock_prefill_tps": round(stock_prefill_tps, 2),
        "ccs_kernel_b1_pct": round(ccs_kernel_b1_pct, 2),
        "ccs_spec_pct": round(ccs_spec_pct, 2) if ccs_spec_pct is not None else None,
        "ccs_decode_pct": round(ccs_decode_pct, 2),
        "ccs_prefill_pct": round(ccs_prefill_pct, 2),
        "min_ccs_pct": round(min_ccs_pct, 2),
        "custom_engine_required": route == "IMMEDIATE_CUSTOM_FUSED_ENGINE",
        "reason": reason,
    }


def compute_dynamic_target(
    wave0_speed: float,
    practical_ceiling: float,
    current_speed: Optional[float] = None,
    ambition_guide_x: float = MIN_AMBITION_SPEEDUP_X,
    physics_ceiling_floor: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute X-Ray-anchored dynamic target & Ceiling Capture Score (CCS)."""
    wave0_speed = _require_finite_pos(wave0_speed, "wave0_speed")
    practical_ceiling = _require_finite_pos(practical_ceiling, "practical_ceiling")
    ambition_guide_x = max(MIN_AMBITION_SPEEDUP_X, _require_finite_pos(ambition_guide_x, "ambition_guide_x"))

    if physics_ceiling_floor is not None:
        physics_ceiling_floor = _require_finite_pos(physics_ceiling_floor, "physics_ceiling_floor")
        min_allowed = CEILING_SANDBAG_FLOOR_RATIO * physics_ceiling_floor
        if practical_ceiling < min_allowed:
            raise ValueError(
                f"Anti-sandbagging check failed: practical_ceiling={practical_ceiling:.2f} "
                f"< {CEILING_SANDBAG_FLOOR_RATIO:.0%} of X-Ray physics floor ({min_allowed:.2f})."
            )

    r_phys = practical_ceiling / wave0_speed
    if r_phys >= ambition_guide_x:
        tier = "high_headroom"
        target_ratio_x = max(ambition_guide_x, 0.80 * r_phys)
    elif r_phys >= 1.5:
        tier = "medium_headroom"
        target_ratio_x = 0.85 * r_phys
    else:
        tier = "tight_or_optimized"
        target_ratio_x = 0.90 * r_phys

    target_speed = wave0_speed * target_ratio_x
    ccs_pct: Optional[float] = None
    band: Optional[str] = None
    if current_speed is not None:
        current_speed = _require_finite_nonneg(current_speed, "current_speed")
        ccs_pct = (current_speed / practical_ceiling) * 100.0
        if ccs_pct < CUSTOM_PIVOT_CCS_PCT:
            band = "UNDER_OPTIMIZED"
        elif ccs_pct < CCS_SATURATED_PCT:
            band = "CLIMBING"
        else:
            band = "SILICON_SATURATED"

    return {
        "wave0_speed": round(wave0_speed, 3),
        "practical_ceiling": round(practical_ceiling, 3),
        "r_phys_x": round(r_phys, 3),
        "tier": tier,
        "target_ratio_x": round(target_ratio_x, 3),
        "target_speed": round(target_speed, 3),
        "current_speed": round(current_speed, 3) if current_speed is not None else None,
        "ccs_pct": round(ccs_pct, 2) if ccs_pct is not None else None,
        "band": band,
    }


def load_ledger(workdir: Path) -> List[Dict[str, Any]]:
    ledger_path = workdir / "waves_ledger.jsonl"
    if not ledger_path.exists():
        return []
    entries: List[Dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            entries.append(json.loads(line))
    return entries


def load_route_decision(workdir: Path) -> Optional[Dict[str, Any]]:
    rp = workdir / "route_decision.json"
    if not rp.exists():
        return None
    return json.loads(rp.read_text(encoding="utf-8"))


def check_prerequisites(workdir: Path, *, require_oracle: bool = False) -> Tuple[bool, List[str]]:
    missing: List[str] = []
    st_path = workdir / "silicon_truth.json"
    mx_path = workdir / "model_xray.json"
    oracle_path = workdir / "w00_kld_ref.json"

    if not st_path.exists():
        missing.append("Phase 0 missing: silicon_truth.json not found. Run phase0_silicon_xray.py first.")
    else:
        st = json.loads(st_path.read_text(encoding="utf-8"))
        div = st.get("rooflines", {}).get("formula_divisor")
        if isinstance(div, bool) or not isinstance(div, int) or div != 16:
            missing.append("Phase 0 invalid: silicon_truth.json must use exact integer formula_divisor == 16.")

    if not mx_path.exists():
        missing.append("Phase 1 missing: model_xray.json not found. Run phase1_model_xray.py first.")

    if require_oracle and not oracle_path.exists():
        missing.append("Phase 1 golden oracle missing: w00_kld_ref.json not found.")

    return len(missing) == 0, missing


def check_wave_authorization(
    workdir: Path,
    wave_id: str,
    expected_hours: float = 1.0,
    killtest_path: Optional[Path] = None,
    category: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    ok, reasons = check_prerequisites(workdir)
    errors = list(reasons)

    try:
        exp_h = _require_finite_pos(expected_hours, "expected_hours")
    except ValueError as exc:
        errors.append(str(exc))
        exp_h = KILLTEST_HOURS_THRESHOLD + 1.0

    if exp_h > KILLTEST_HOURS_THRESHOLD:
        if killtest_path is None or not killtest_path.exists():
            errors.append(
                f"Wave '{wave_id}' estimates {exp_h:.1f}h (> {KILLTEST_HOURS_THRESHOLD}h) "
                "without a passing 5-15 min kill-test JSON. Run a kill-test first!"
            )
        else:
            kt = json.loads(killtest_path.read_text(encoding="utf-8"))
            if not kt.get("passed", False):
                errors.append(f"Kill-test artifact {killtest_path} did NOT pass (passed={kt.get('passed')}).")
            kt_wave = kt.get("wave_id")
            if kt_wave is not None and str(kt_wave) != wave_id:
                errors.append(f"Kill-test wave_id '{kt_wave}' does not match requested wave '{wave_id}'.")

    # Enforce stock-wave cap when route_decision.json mandates IMMEDIATE_CUSTOM_FUSED_ENGINE
    route = load_route_decision(workdir)
    if route and route.get("route") == "IMMEDIATE_CUSTOM_FUSED_ENGINE":
        entries = load_ledger(workdir)
        has_custom = any(
            e.get("decision") == "KEEP" and bool(e.get("custom_engine_built", False))
            for e in entries
        )
        stock_waves = sum(
            1
            for e in entries
            if e.get("decision") != "BASE"
            and e.get("category") not in ("engine", "kernel")
            and not bool(e.get("custom_engine_built", False))
        )
        if not has_custom and category not in ("engine", "kernel") and stock_waves >= MAX_STOCK_WAVES_ON_CUSTOM_ROUTE:
            errors.append(
                f"Route lock: IMMEDIATE_CUSTOM_FUSED_ENGINE active and {stock_waves} stock waves already run "
                f"(cap={MAX_STOCK_WAVES_ON_CUSTOM_ROUTE}). Switch to category 'engine'/'kernel' (Phase 2A)!"
            )

    return len(errors) == 0, errors


def _infer_wave_regime(entry: Dict[str, Any]) -> str:
    """Return explicit wave regime or backward-compatibly infer from category/id/metrics."""
    explicit = str(entry.get("regime", "") or "").strip().lower()
    if explicit in ALLOWED_REGIMES:
        return explicit
    cat = str(entry.get("category", "") or "").strip().lower()
    if cat == "speculation":
        return "decode"
    wid = str(entry.get("wave_id", "") or "").lower()
    if "prefill" in wid and "decode" not in wid:
        return "prefill"
    return "both"


def validate_accounting(
    metrics: Dict[str, Any],
    *,
    lossless_required: bool,
    kld: float,
    elf_vgpr_spills: int,
    elf_sgpr_spills: int = 0,
    elf_priv_bytes: int = 0,
    stochastic_temp: float = 1.0,
    cross_backend_parity: bool = False,
    top1_match_pct: Optional[float] = None,
) -> Tuple[bool, List[str]]:
    """Enforce honest accounting (P0), zero ELF spills (E0), and KLD bounds (Q1)."""
    errors: List[str] = []

    try:
        vgpr = int(elf_vgpr_spills)
        sgpr = int(elf_sgpr_spills)
        priv = int(elf_priv_bytes)
        if isinstance(elf_vgpr_spills, bool) or vgpr < 0 or sgpr < 0 or priv < 0:
            raise ValueError("Spill counts and priv bytes must be non-negative integers.")
    except (TypeError, ValueError) as exc:
        errors.append(f"Gate E0 invalid: {exc}")
        vgpr = sgpr = priv = 0

    if vgpr > 0 or sgpr > 0 or priv > 0:
        errors.append(
            f"Gate E0 failed: elf_vgpr_spills={vgpr}, elf_sgpr_spills={sgpr}, elf_priv_bytes={priv} (all must be 0)."
        )

    try:
        kld_f = _require_finite_nonneg(kld, "kld")
    except ValueError as exc:
        errors.append(f"Gate Q1 invalid: {exc}")
        kld_f = 999.0

    if cross_backend_parity:
        if kld_f > CROSS_BACKEND_KLD_MAX:
            errors.append(
                f"Gate Q1 (cross_backend_parity) failed: kld={kld_f:.6f} > {CROSS_BACKEND_KLD_MAX:.6f}."
            )
        if top1_match_pct is not None:
            try:
                t1 = _require_finite_nonneg(top1_match_pct, "top1_match_pct")
                if t1 < 100.0:
                    errors.append(f"Gate Q1 (cross_backend_parity) failed: top1_match_pct={t1:.2f}% < 100.0%.")
            except ValueError as exc:
                errors.append(f"Gate Q1 invalid: {exc}")
    elif lossless_required:
        if kld_f > 0.0:
            errors.append(f"Gate Q1 (lossless) failed: kld={kld_f:.6f} > 0.000000.")
    else:
        if kld_f >= LOSSY_KLD_MAX:
            errors.append(f"Gate Q1 (lossy) failed: kld={kld_f:.6f} >= {LOSSY_KLD_MAX}.")

    # Validate numeric finiteness across reported metrics
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if not math.isfinite(float(v)):
                errors.append(f"Gate P0 failed: metric '{k}' is non-finite ({v!r}).")

    # Anti-fake-accounting checks
    if metrics.get("blended_tool_and_normal", False):
        errors.append(
            "Gate P0 failed: Refusing blended tool-call + normal throughput headline! "
            "Report normal_code_tps, normal_prose_tps, normal_reasoning_tps separately from tool_call_tps."
        )

    tool_raw = metrics.get("tool_call_tps", 0.0)
    try:
        has_tool = _require_finite_nonneg(tool_raw or 0.0, "tool_call_tps") > 0.0
    except ValueError as exc:
        errors.append(f"Gate P0 failed: {exc}")
        has_tool = False

    normal_domains: List[float] = []
    for k in ("normal_code_tps", "normal_prose_tps", "normal_reasoning_tps"):
        try:
            normal_domains.append(_require_finite_nonneg(metrics.get(k, 0.0) or 0.0, k))
        except ValueError as exc:
            errors.append(f"Gate P0 failed: {exc}")
            normal_domains.append(0.0)

    if has_tool and not all(v > 0.0 for v in normal_domains):
        errors.append(
            "Gate P0 failed: tool_call_tps reported without complete normal domain measurements "
            "(normal_code_tps, normal_prose_tps, normal_reasoning_tps)."
        )

    try:
        temp_f = _require_finite_nonneg(stochastic_temp, "stochastic_temp")
    except ValueError as exc:
        errors.append(f"Gate P0 failed: {exc}")
        temp_f = 1.0

    runs_confirmed = int(metrics.get("runs_confirmed", 0) or 0)
    if temp_f > 0.0 and runs_confirmed < 2:
        errors.append(
            f"Gate P0 failed: stochastic decode (T={temp_f}) requires >= 2 cold repeat runs "
            f"(got runs_confirmed={runs_confirmed})."
        )

    # v1.3.0: Mandatory dual-temperature reporting (greedy T=0.0 AND stochastic T=1.0) on certification waves
    if bool(metrics.get("is_certification_wave", False)):
        has_greedy = (
            temp_f == 0.0
            or float(metrics.get("greedy_normal_geomean_tps", 0.0) or 0.0) > 0.0
            or float(metrics.get("greedy_t0_tps", 0.0) or 0.0) > 0.0
        )
        has_stoch_t1 = (
            (temp_f >= 0.99 and runs_confirmed >= 2)
            or float(metrics.get("stochastic_t1_normal_geomean_tps", 0.0) or 0.0) > 0.0
        )
        if not (has_greedy and has_stoch_t1):
            errors.append(
                "Gate P0 (v1.3.0 dual-temp) failed: certification waves MUST report BOTH greedy (T=0.0) "
                "AND stochastic (T=1.0, >= 2 cold repeats) normal geomean throughput!"
            )

    # v1.4.0: Per-KEEP tool-call hygiene (Q2) & OS process priority hygiene (no BelowNormal/Idle drag)
    if metrics.get("tool_invalid_json") is not None and int(metrics.get("tool_invalid_json", 0) or 0) > 0:
        errors.append(
            f"Gate Q2 (v1.4.0) failed: tool_invalid_json={metrics['tool_invalid_json']} (must be 0 on every KEEP wave!)."
        )
    if metrics.get("tool_raw_leaks") is not None and int(metrics.get("tool_raw_leaks", 0) or 0) > 0:
        errors.append(
            f"Gate Q2 (v1.4.0) failed: tool_raw_leaks={metrics['tool_raw_leaks']} (must be 0 on every KEEP wave!)."
        )
    proc_prio = str(metrics.get("process_priority", "") or "").strip().lower()
    if proc_prio in {"below_normal", "idle"}:
        errors.append(
            f"Gate P0 (v1.4.0 priority hygiene) failed: process_priority='{proc_prio}' causes 7-15% latency drag. "
            "Re-run at 'normal' or 'high' priority (use gpu_guard.py run --priority high)!"
        )

    # v1.4.0: Immutable Wave-0 golden oracle anti-drift guard (never chain KLD against prev wave!)
    kld_ref = str(metrics.get("kld_reference_wave", "") or "").strip().lower()
    if kld_ref and kld_ref not in {"w00", "w00_base", "base", "w4a8_base", "golden_oracle"}:
        errors.append(
            f"Gate Q1 (v1.4.0 anti-drift) failed: kld_reference_wave='{metrics['kld_reference_wave']}' — "
            "KLD MUST be measured against immutable Wave-0 golden oracle (not chained against previous wave)!"
        )

    return len(errors) == 0, errors


def verify_ledger_chain(entries: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """Verify hash-chain integrity across all hashed entries in waves_ledger.jsonl."""
    errors: List[str] = []
    prev_hash: Optional[str] = None
    for idx, e in enumerate(entries):
        if "entry_sha256" not in e:
            continue
        expected_prev = "GENESIS" if prev_hash is None else prev_hash
        actual_prev = str(e.get("prev_entry_sha256", ""))
        if actual_prev != expected_prev:
            errors.append(
                f"Entry #{idx} ('{e.get('wave_id')}'): prev_entry_sha256 mismatch "
                f"(expected '{expected_prev}', got '{actual_prev}')."
            )
        body = {k: v for k, v in e.items() if k != "entry_sha256"}
        recomputed = _entry_digest(body)
        recorded = str(e.get("entry_sha256", ""))
        if recomputed != recorded:
            errors.append(
                f"Entry #{idx} ('{e.get('wave_id')}'): entry_sha256 mismatch "
                f"(expected '{recomputed}', got '{recorded}') — ledger tampered!"
            )
        prev_hash = recorded
    return len(errors) == 0, errors


def _parse_utc_ts(val: Any) -> Optional[dt.datetime]:
    s = str(val or "").strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        parsed = dt.datetime.fromisoformat(s)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed
    except ValueError:
        return None


def _infer_wave_regime(entry: Dict[str, Any]) -> str:
    """Return explicit wave regime or backward-compatibly infer from category/id/metrics."""
    explicit = str(entry.get("regime", "") or "").strip().lower()
    if explicit in ALLOWED_REGIMES:
        return explicit
    cat = str(entry.get("category", "") or "").strip().lower()
    if cat == "speculation":
        return "decode"
    wid = str(entry.get("wave_id", "") or "").lower()
    if "prefill" in wid and "decode" not in wid:
        return "prefill"
    return "both"


def evaluate_saturation(
    entries: List[Dict[str, Any]],
    min_speedup_x: float = MIN_AMBITION_SPEEDUP_X,
    baseline_already_optimized: bool = False,
    min_waves: int = DEFAULT_MIN_WAVES,
    min_gpu_hours: float = DEFAULT_MIN_ACTIVE_GPU_HOURS,
    enforce_campaign_floor: bool = True,
    route_decision: Optional[Dict[str, Any]] = None,
    require_independent_final_squeeze: bool = True,
) -> Dict[str, Any]:
    """Hardened v1.2.0 saturation evaluator:
      - STRICTLY aggregates metrics & `custom_engine_built` from `KEEP` entries only
        (never `KILL` / `DEFER` / arbitrary strings).
      - Locks certified CCS/speedup to the canonical `BASE` `bench_suite_id` when set,
        so short smoke probes never contaminate full-suite figures.
      - Pareto-consistent split-regime CCS: evaluates `min(ccs_decode, ccs_prefill)` on
        a SINGLE `KEEP` config (never cross-wave max-mixing!).
      - Blocks stock graduation whenever `min CCS < 65%` and `custom_engine_built == False`.
      - Enforces mandatory campaign floors (`>= 12` waves / `>= 2.5` GPU hrs) unless
        dual-regime `min CCS >= 85%` saturation is reached on a single `KEEP` config.
      - Below `85%` dual-regime CCS, requires a valid INDEPENDENT 4-pillar Final Squeeze
        adversarial audit receipt (rejects self-signed audits!) before graduating.
    """
    valid_entries = [e for e in entries if e.get("decision") in ALLOWED_DECISIONS]
    base_entries = [e for e in valid_entries if e.get("decision") == "BASE"]
    keep_entries = [e for e in valid_entries if e.get("decision") == "KEEP"]
    non_base_entries = [e for e in valid_entries if e.get("decision") != "BASE"]
    waves_completed = len(non_base_entries)

    base_suite_id: Optional[str] = None
    for be in base_entries:
        sid = str(be.get("bench_suite_id", "") or "").strip()
        if sid:
            base_suite_id = sid
            break

    # v1.4.0 Option 3: Qualifying waves exclude 'infra' and non-canonical bench_suite_id smoke probes
    qualifying_entries: List[Dict[str, Any]] = []
    qualifying_regimes: List[str] = []
    for e in non_base_entries:
        reg = _infer_wave_regime(e)
        if reg == "infra":
            continue
        if base_suite_id:
            entry_sid = str(e.get("bench_suite_id", "") or "").strip()
            if entry_sid and entry_sid != base_suite_id:
                continue
        qualifying_entries.append(e)
        qualifying_regimes.append(reg)

    qualifying_waves_completed = len(qualifying_entries)
    decode_waves_completed = sum(1 for r in qualifying_regimes if r in {"decode", "both"})
    prefill_waves_completed = sum(1 for r in qualifying_regimes if r in {"prefill", "both"})

    # Trust `already_opt` ONLY from route_decision (measured >= 75%) or explicit caller kwarg
    route_min_ccs = float(route_decision["min_ccs_pct"]) if (route_decision and route_decision.get("min_ccs_pct") is not None) else None
    already_opt = bool(baseline_already_optimized) or (
        route_min_ccs is not None and route_min_ccs >= HYBRID_PIVOT_CCS_PCT
    )

    total_active_gpu_hours = 0.0
    parsed_timestamps: List[dt.datetime] = []
    for e in valid_entries:
        ts_dt = _parse_utc_ts(e.get("timestamp_utc"))
        if ts_dt is not None:
            parsed_timestamps.append(ts_dt)
    for e in non_base_entries:
        hrs = float(e.get("metrics", {}).get("wave_active_gpu_hours", 0.0) or 0.0)
        if math.isfinite(hrs) and hrs > 0.0:
            total_active_gpu_hours += hrs

    # v1.4.0: Wall-clock vs claimed active GPU hours anti-inflation guard
    gpu_hours_tamper_suspected = False
    wall_elapsed_hours: Optional[float] = None
    if len(parsed_timestamps) >= 2:
        wall_elapsed_hours = max(0.0, (max(parsed_timestamps) - min(parsed_timestamps)).total_seconds() / 3600.0)
        if total_active_gpu_hours > (wall_elapsed_hours * 1.15 + 0.50):
            gpu_hours_tamper_suspected = True

    # Compute Pareto-consistent single-config snapshot from KEEP entries ONLY
    # (locked to canonical `base_suite_id` when BASE declared one)
    custom_engine_built = False
    best_keep_pair_min_ccs: Optional[float] = None
    best_keep_ccs_decode: Optional[float] = None
    best_keep_ccs_prefill: Optional[float] = None
    best_keep_ccs_display: Optional[float] = None
    best_keep_dram_pin = 0.0
    best_keep_speedup_x: Optional[float] = None
    latest_dynamic_target_x: Optional[float] = None
    best_dram_step_eff_pct: Optional[float] = None

    for e in keep_entries:
        m = e.get("metrics", {})
        if bool(e.get("custom_engine_built", False)) or bool(m.get("custom_engine_built", False)):
            custom_engine_built = True

        pin = float(m.get("dram_pin_pct", 0.0) or 0.0)
        if math.isfinite(pin):
            best_keep_dram_pin = max(best_keep_dram_pin, pin)

        if base_suite_id:
            entry_sid = str(e.get("bench_suite_id", "") or "").strip()
            if entry_sid != base_suite_id:
                continue

        # v1.4.0: Track best canonical measured DRAM step efficiency (floor_ms / measured_step_ms)
        meas_ms = m.get("measured_step_ms")
        floor_ms = m.get("dram_step_floor_ms")
        if meas_ms is not None and math.isfinite(float(meas_ms)) and float(meas_ms) > 0.0:
            if floor_ms is None and route_decision:
                b_key = str(m.get("verify_batch_size") or route_decision.get("verify_batch_size") or "")
                vmap = route_decision.get("verify_dram_floor_ms_by_b") or {}
                if b_key and b_key in vmap:
                    floor_ms = vmap[b_key]
                elif route_decision.get("verify_floor_ms") is not None:
                    floor_ms = route_decision.get("verify_floor_ms")
            if floor_ms is not None and math.isfinite(float(floor_ms)) and float(floor_ms) > 0.0:
                eff_step = round((float(floor_ms) / float(meas_ms)) * 100.0, 2)
                if best_dram_step_eff_pct is None or eff_step > best_dram_step_eff_pct:
                    best_dram_step_eff_pct = eff_step
        elif m.get("dram_step_eff_pct") is not None and math.isfinite(float(m["dram_step_eff_pct"])):
            eff_step = round(float(m["dram_step_eff_pct"]), 2)
            if best_dram_step_eff_pct is None or eff_step > best_dram_step_eff_pct:
                best_dram_step_eff_pct = eff_step

        dec_ccs = float(m["ccs_decode_pct"]) if m.get("ccs_decode_pct") is not None else None
        pref_ccs = float(m["ccs_prefill_pct"]) if m.get("ccs_prefill_pct") is not None else None
        scalar_ccs = float(m["ccs_pct"]) if m.get("ccs_pct") is not None else None

        if dec_ccs is not None and pref_ccs is not None and math.isfinite(dec_ccs) and math.isfinite(pref_ccs):
            pair_min = min(dec_ccs, pref_ccs)
            if best_keep_pair_min_ccs is None or pair_min > best_keep_pair_min_ccs:
                best_keep_pair_min_ccs = pair_min
                best_keep_ccs_decode = dec_ccs
                best_keep_ccs_prefill = pref_ccs
                best_keep_ccs_display = (dec_ccs + pref_ccs) / 2.0
        elif scalar_ccs is not None and math.isfinite(scalar_ccs):
            if best_keep_pair_min_ccs is None or scalar_ccs > best_keep_pair_min_ccs:
                best_keep_pair_min_ccs = scalar_ccs
                best_keep_ccs_display = scalar_ccs

        # Never blend tool_call speedup into headline normal target
        cand_sp: Optional[float] = None
        if m.get("normal_speedup_vs_base_x") is not None and m.get("prefill_speedup_vs_base_x") is not None:
            cand_sp = (float(m["normal_speedup_vs_base_x"]) + float(m["prefill_speedup_vs_base_x"])) / 2.0
        elif m.get("normal_speedup_vs_base_x") is not None:
            cand_sp = float(m["normal_speedup_vs_base_x"])
        elif m.get("avg_speedup_vs_base_x") is not None:
            cand_sp = float(m["avg_speedup_vs_base_x"])
        elif m.get("avg_speedup_x") is not None:
            cand_sp = float(m["avg_speedup_x"])
        if cand_sp is not None and math.isfinite(cand_sp) and cand_sp > 0.0:
            best_keep_speedup_x = cand_sp if best_keep_speedup_x is None else max(best_keep_speedup_x, cand_sp)

        if m.get("dynamic_target_x") is not None:
            dt_x = float(m["dynamic_target_x"])
            # Dynamic target may NEVER be lowered below min_speedup_x unless already_opt
            if math.isfinite(dt_x) and dt_x >= (1.0 if already_opt else min_speedup_x):
                latest_dynamic_target_x = dt_x

    # v1.4.0: DRAM step-ms efficiency hard-stop check
    decode_step_bw_underutilized = (
        best_dram_step_eff_pct is not None and best_dram_step_eff_pct < DECODE_STEP_BW_HARD_FLOOR_PCT
    )

    # Detect lagging regime so a maxed-out regime (>=85%) cannot sign off an under-optimized one (<80%)
    lagging_regime: Optional[str] = None
    if (
        best_keep_ccs_prefill is not None
        and best_keep_ccs_prefill < 80.0
        and (best_keep_ccs_decode is None or best_keep_ccs_decode >= 85.0)
    ):
        lagging_regime = "prefill"
    elif (
        best_keep_ccs_decode is not None
        and best_keep_ccs_decode < 80.0
        and (best_keep_ccs_prefill is None or best_keep_ccs_prefill >= 85.0)
    ):
        lagging_regime = "decode"
    elif decode_step_bw_underutilized:
        lagging_regime = "decode"

    # v1.4.0 Option 3: Detect consecutive single-regime tunnel vision while opposite regime lags
    regime_imbalance_alert: Optional[str] = None
    if len(qualifying_regimes) > MAX_CONSECUTIVE_SINGLE_REGIME_WAVES:
        tail_regs = qualifying_regimes[-(MAX_CONSECUTIVE_SINGLE_REGIME_WAVES + 1) :]
        if all(r == "prefill" for r in tail_regs) and (
            (best_keep_ccs_decode is not None and best_keep_ccs_decode < CCS_DIMINISHING_FLOOR_PCT)
            or decode_step_bw_underutilized
        ):
            regime_imbalance_alert = "prefill_tunnel_vision_decode_lagging"
        elif all(r == "decode" for r in tail_regs) and (
            best_keep_ccs_prefill is not None and best_keep_ccs_prefill < CCS_DIMINISHING_FLOOR_PCT
        ):
            regime_imbalance_alert = "decode_tunnel_vision_prefill_lagging"

    # Auditable anti-deadlock escape hatches
    veto_ok = any(
        isinstance(e.get("custom_pivot_veto"), dict)
        and bool(e["custom_pivot_veto"].get("blind_council_doc"))
        and float(e["custom_pivot_veto"].get("amdahl_upside_x", 9.9)) < 1.25
        for e in non_base_entries
    )
    logged_kill_waves = sum(1 for e in non_base_entries if e.get("decision") == "KILL")
    final_squeeze_passed = False
    final_squeeze_status = "not_submitted"
    final_squeeze_reason = ""
    for e in reversed(non_base_entries[-3:]):
        if "blind_council_exhausted_receipt" in e:
            ok_fs, st_fs, rsn_fs = _validate_final_squeeze_receipt(
                e, lagging_regime=lagging_regime, logged_kill_waves=logged_kill_waves
            )
            final_squeeze_passed = ok_fs
            final_squeeze_status = st_fs
            final_squeeze_reason = rsn_fs
            break
    council_exhausted_ok = final_squeeze_passed and (
        int(non_base_entries[-1].get("remaining_clear_paths", 1) or 0) == 0 if non_base_entries else False
    )

    remaining_clear_paths = (
        int(non_base_entries[-1]["remaining_clear_paths"])
        if (non_base_entries and "remaining_clear_paths" in non_base_entries[-1] and non_base_entries[-1]["remaining_clear_paths"] is not None)
        else (0 if not non_base_entries else int(non_base_entries[-1].get("remaining_clear_paths", 0) or 0))
    )

    tail_kills = []
    for e in reversed(non_base_entries):
        if e.get("decision") == "KILL":
            tail_kills.append(e)
        else:
            break
    orthogonal_kill_categories = {
        e.get("category") for e in tail_kills[:SATURATION_CONSECUTIVE_KILLS] if e.get("category") in ALLOWED_CATEGORIES
    }
    three_orthogonal_kills = (
        len(tail_kills) >= SATURATION_CONSECUTIVE_KILLS
        and len(orthogonal_kill_categories) >= SATURATION_CONSECUTIVE_KILLS
    )

    dram_saturated = best_keep_dram_pin >= SATURATION_DRAM_PCT
    ccs_saturated = best_keep_pair_min_ccs is not None and best_keep_pair_min_ccs >= CCS_SATURATED_PCT
    eff_target_x = latest_dynamic_target_x if latest_dynamic_target_x is not None else min_speedup_x
    target_3x_met = already_opt or (
        best_keep_speedup_x is not None and best_keep_speedup_x >= eff_target_x
    )

    eff_min_waves = ALREADY_OPT_MIN_WAVES if already_opt else min_waves
    eff_min_gpu_hrs = ALREADY_OPT_MIN_ACTIVE_GPU_HOURS if already_opt else min_gpu_hours
    req_decode_waves = (
        0
        if (best_keep_ccs_decode is not None and best_keep_ccs_decode >= CCS_SATURATED_PCT)
        else (ALREADY_OPT_MIN_DECODE_WAVES if already_opt else DEFAULT_MIN_DECODE_WAVES)
    )
    req_prefill_waves = (
        0
        if (best_keep_ccs_prefill is not None and best_keep_ccs_prefill >= CCS_SATURATED_PCT)
        else (ALREADY_OPT_MIN_PREFILL_WAVES if already_opt else DEFAULT_MIN_PREFILL_WAVES)
    )
    campaign_floor_met = (not enforce_campaign_floor) or (
        not gpu_hours_tamper_suspected
        and qualifying_waves_completed >= eff_min_waves
        and total_active_gpu_hours >= eff_min_gpu_hrs
        and decode_waves_completed >= req_decode_waves
        and prefill_waves_completed >= req_prefill_waves
    )

    # Hard custom-engine pivot lock (unless auditable ROI veto exists!)
    custom_engine_pivot_required = (
        best_keep_pair_min_ccs is not None
        and best_keep_pair_min_ccs < CUSTOM_PIVOT_CCS_PCT
        and not custom_engine_built
        and not veto_ok
    )

    breaker_tripped: Optional[str] = None
    pivot_required = False
    reasons: List[str] = []
    should_stop = False

    # Independent 4-pillar Final Squeeze Audit required below 85% dual-regime CCS
    final_squeeze_required = (
        require_independent_final_squeeze
        and not ccs_saturated
        and not veto_ok
        and (best_keep_pair_min_ccs is not None and best_keep_pair_min_ccs < CCS_SATURATED_PCT)
    )

    # Priority 1: True single-config dual-regime >= 85% saturation bypass (never forces busywork!)
    # v1.4.0: Also gated by DRAM step-ms efficiency floor (>= 75%) unless verified Final Squeeze or veto cleared.
    if decode_step_bw_underutilized and not (final_squeeze_passed or veto_ok):
        should_stop = False
        pivot_required = True
        breaker_tripped = "decode_step_bw_hard_floor"
        reasons.append(
            f"HARD BLOCK (decode_step_bw_hard_floor): measured DRAM step efficiency="
            f"{best_dram_step_eff_pct:.1f}% < {DECODE_STEP_BW_HARD_FLOOR_PCT:.0f}% — "
            "run per-op CU-utilization decode sub-profiler (flag ops < 50% CUs & > 3% step time), "
            "check lossless warp-repack overhead, and verify OS process priority='high'/'normal'!"
        )
    elif ccs_saturated and remaining_clear_paths == 0 and (already_opt or target_3x_met or best_keep_speedup_x is None):
        should_stop = True
        reasons.append(
            f"True silicon saturation reached on single KEEP config: min CCS={best_keep_pair_min_ccs:.1f}% >= "
            f"{CCS_SATURATED_PCT:.0f}% with 0 clear paths remaining."
        )
    # Priority 2: Hard Custom-Engine Pivot Lock
    elif custom_engine_pivot_required:
        should_stop = False
        pivot_required = True
        breaker_tripped = "stock_engine_ceiling_pivot"
        reasons.append(
            f"HARD BLOCK (stock_engine_ceiling_pivot): best single-config min CCS={best_keep_pair_min_ccs:.1f}% "
            f"< {CUSTOM_PIVOT_CCS_PCT:.0f}% with custom_engine_built=false — stock graduation FORBIDDEN. "
            "Enter Phase 2A Custom Fused Bare-Metal Engine immediately (or record auditable custom_pivot_veto if Amdahl < 1.25x)!"
        )
    else:
        tail_keeps = [e for e in non_base_entries[-2:] if e.get("decision") == "KEEP"]
        b1_ready = (
            len(non_base_entries) >= 2
            and len(tail_keeps) == 2
            and all("wave_gain_pct" in e.get("metrics", {}) for e in tail_keeps)
            and all(0.0 <= float(e["metrics"]["wave_gain_pct"]) < 3.0 for e in tail_keeps)
            and best_keep_pair_min_ccs is not None
            and best_keep_pair_min_ccs >= CCS_DIMINISHING_FLOOR_PCT
        )
        b2_ready = three_orthogonal_kills and remaining_clear_paths == 0
        b3_ready = False
        if len(non_base_entries) >= 4:
            last4 = non_base_entries[-4:]
            # Sum KEEP-only gains (KILL/DEFER contribute 0.0 so a killed wave cannot suppress Breaker 3!)
            cum_gain = sum(
                float(e.get("metrics", {}).get("wave_gain_pct", 0.0) or 0.0)
                for e in last4
                if e.get("decision") == "KEEP"
            )
            cum_gpu_hrs = sum(float(e.get("metrics", {}).get("wave_active_gpu_hours", 0.0) or 0.0) for e in last4)
            if (cum_gain < 5.0 or (cum_gpu_hrs >= 4.0 and cum_gain < 10.0)) and (
                best_keep_pair_min_ccs is None or best_keep_pair_min_ccs < CCS_SATURATED_PCT
            ):
                b3_ready = True

        # Priority 3: Mandatory Campaign Floor Lock (with Option 3 per-regime quotas!)
        if not campaign_floor_met:
            should_stop = False
            if gpu_hours_tamper_suspected and wall_elapsed_hours is not None:
                reasons.append(
                    f"GPU hours inflation detected: claimed active_gpu_hours={total_active_gpu_hours:.2f}h "
                    f"exceeds ledger wall-clock span ({wall_elapsed_hours:.2f}h * 1.15 + 0.50h)!"
                )
            reasons.append(
                f"Campaign floor NOT yet met: qualifying_waves={qualifying_waves_completed}/{eff_min_waves}, "
                f"decode_waves={decode_waves_completed}/{req_decode_waves}, "
                f"prefill_waves={prefill_waves_completed}/{req_prefill_waves}, "
                f"active_gpu_hours={total_active_gpu_hours:.2f}/{eff_min_gpu_hrs:.2f}h — "
                "continue balanced multi-wave hill-climbing (unless single KEEP config hits >= 85% dual-regime CCS)!"
            )
            if b1_ready or b2_ready or b3_ready:
                pivot_required = True
                breaker_tripped = "plateau_blind_council_pivot"
                reasons.append("Early plateau/kill streak before floor — run 10-min Blind Council pivot!")
        # Anti-deadlock escape hatches (post-floor only)
        elif veto_ok:
            should_stop = True
            breaker_tripped = "custom_pivot_veto_roi"
            reasons.append("Graduated as STOCK_CAPPED_BY_ROI via auditable custom_pivot_veto (< 1.25x Amdahl upside).")
        elif council_exhausted_ok and (custom_engine_built or best_keep_pair_min_ccs is None or best_keep_pair_min_ccs >= CUSTOM_PIVOT_CCS_PCT):
            should_stop = True
            breaker_tripped = "blind_council_exhausted"
            reasons.append(final_squeeze_reason or "Graduated via independent 4-pillar Final Squeeze audit.")
        # Priority 4: Mandatory Independent 4-Pillar Final Squeeze Gate below 85% CCS
        elif final_squeeze_required and not final_squeeze_passed:
            should_stop = False
            pivot_required = True
            breaker_tripped = "independent_final_squeeze_required"
            reasons.append(
                f"FINAL SQUEEZE BLOCK: min CCS={best_keep_pair_min_ccs:.1f}% < {CCS_SATURATED_PCT:.0f}% — "
                "graduation requires an INDEPENDENT 4-pillar adversarial audit "
                f"(pillars={sorted(REQUIRED_AUDIT_PILLARS)}, non-self independent_auditor_ids, verdict='EXHAUSTED')."
            )
            if final_squeeze_reason:
                reasons.append(final_squeeze_reason)
        elif b3_ready and not b1_ready:
            breaker_tripped = "plateau_blind_council_pivot"
            pivot_required = True
            should_stop = False
            reasons.append(
                "Breaker 3 tripped (plateau_blind_council_pivot): freeze coding and run a 10-min Blind Council "
                "paradigm audit (or attach verified independent 4-pillar Final Squeeze receipt post-floor)!"
            )
        elif b1_ready:
            breaker_tripped = "diminishing_returns_velocity"
            should_stop = True
            reasons.append(
                f"Breaker 1 tripped (diminishing_returns_velocity): last 2 KEEP waves < +3.0% "
                f"at min CCS={best_keep_pair_min_ccs:.1f}% >= {CCS_DIMINISHING_FLOOR_PCT:.0f}% — graduate cleanly!"
            )
        elif b2_ready:
            breaker_tripped = "orthogonal_kill_exhaustion"
            should_stop = True
            reasons.append(
                f"Breaker 2 tripped (orthogonal_kill_exhaustion): {SATURATION_CONSECUTIVE_KILLS} consecutive "
                f"KILLED orthogonal waves ({sorted(orthogonal_kill_categories)}) with 0 clear paths remaining."
            )
        elif best_keep_pair_min_ccs is not None and best_keep_pair_min_ccs < CUSTOM_PIVOT_CCS_PCT:
            should_stop = False
            reasons.append(
                f"min CCS={best_keep_pair_min_ccs:.1f}% < {CUSTOM_PIVOT_CCS_PCT:.0f}% (UNDER_OPTIMIZED) — "
                "do NOT stop; attack structural step-functions or log verified independent 4-pillar Final Squeeze audit!"
            )
        elif remaining_clear_paths > 0:
            should_stop = False
            reasons.append(f"{remaining_clear_paths} clear improvement path(s) still open — keep executing waves!")
        elif (not already_opt) and (best_keep_speedup_x is not None) and (best_keep_speedup_x < eff_target_x):
            should_stop = False
            reasons.append(
                f"Speedup vs base ({best_keep_speedup_x:.2f}x) < {eff_target_x:.2f}x dynamic target — keep climbing!"
            )
        else:
            should_stop = dram_saturated or ccs_saturated or three_orthogonal_kills
            if dram_saturated:
                reasons.append(f"DRAM pin wall reached: {best_keep_dram_pin:.1f}% >= {SATURATION_DRAM_PCT:.1f}%.")
            if ccs_saturated:
                reasons.append(f"CCS saturation reached: {best_keep_pair_min_ccs:.1f}% >= {CCS_SATURATED_PCT:.0f}%.")
            if three_orthogonal_kills:
                reasons.append(
                    f"{SATURATION_CONSECUTIVE_KILLS} consecutive KILLED orthogonal waves "
                    f"({sorted(orthogonal_kill_categories)})."
                )
            if not already_opt and best_keep_speedup_x is not None and best_keep_speedup_x >= eff_target_x:
                reasons.append(f"Dynamic target >= {eff_target_x:.2f}x MET ({best_keep_speedup_x:.2f}x).")

    return {
        "should_stop": should_stop,
        "base_suite_id": base_suite_id,
        "max_dram_pin_pct": best_keep_dram_pin,
        "best_dram_step_eff_pct": best_dram_step_eff_pct,
        "decode_step_bw_underutilized": decode_step_bw_underutilized,
        "best_avg_speedup_vs_base_x": round(best_keep_speedup_x, 3) if best_keep_speedup_x is not None else None,
        "best_ccs_pct": round(best_keep_ccs_display, 2) if best_keep_ccs_display is not None else None,
        "best_ccs_decode_pct": round(best_keep_ccs_decode, 2) if best_keep_ccs_decode is not None else None,
        "best_ccs_prefill_pct": round(best_keep_ccs_prefill, 2) if best_keep_ccs_prefill is not None else None,
        "best_min_ccs_pct": round(best_keep_pair_min_ccs, 2) if best_keep_pair_min_ccs is not None else None,
        "custom_engine_built": custom_engine_built,
        "custom_engine_pivot_required": custom_engine_pivot_required,
        "final_squeeze_required": final_squeeze_required,
        "final_squeeze_passed": final_squeeze_passed,
        "final_squeeze_status": final_squeeze_status,
        "lagging_regime": lagging_regime,
        "regime_imbalance_alert": regime_imbalance_alert,
        "waves_completed": waves_completed,
        "qualifying_waves_completed": qualifying_waves_completed,
        "decode_waves_completed": decode_waves_completed,
        "prefill_waves_completed": prefill_waves_completed,
        "min_decode_waves_required": req_decode_waves if enforce_campaign_floor else 0,
        "min_prefill_waves_required": req_prefill_waves if enforce_campaign_floor else 0,
        "min_waves_required": eff_min_waves if enforce_campaign_floor else 0,
        "total_active_gpu_hours": round(total_active_gpu_hours, 3),
        "wall_elapsed_hours": round(wall_elapsed_hours, 3) if wall_elapsed_hours is not None else None,
        "gpu_hours_tamper_suspected": gpu_hours_tamper_suspected,
        "logged_kill_waves": logged_kill_waves,
        "min_gpu_hours_required": eff_min_gpu_hrs if enforce_campaign_floor else 0.0,
        "campaign_floor_met": campaign_floor_met,
        "min_speedup_x": min_speedup_x,
        "effective_target_x": round(eff_target_x, 3),
        "baseline_already_optimized": already_opt,
        "target_3x_met": target_3x_met,
        "remaining_clear_paths": remaining_clear_paths,
        "breaker_tripped": breaker_tripped,
        "pivot_required": pivot_required,
        "trailing_consecutive_kills": len(tail_kills),
        "trailing_orthogonal_categories": sorted(orthogonal_kill_categories),
        "reasons": reasons,
    }


def _median(vals: List[float]) -> float:
    s = sorted(float(v) for v in vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0


def evaluate_aba_interleaved(
    ctrl_before: List[float],
    candidate: List[float],
    ctrl_after: List[float],
    *,
    secondary_before: Optional[Dict[str, float]] = None,
    secondary_cand: Optional[Dict[str, float]] = None,
    secondary_lower_is_better: Optional[Sequence[str]] = None,
    max_regression_pct: float = ABA_HARD_MAX_REGRESSION_PCT,
    min_samples: int = ABA_HARD_MIN_SAMPLES,
) -> Dict[str, Any]:
    """Interleaved A/B/A noise-control gate with NaN & metric-directionality guards."""
    errors: List[str] = []
    min_s = max(ABA_HARD_MIN_SAMPLES, int(min_samples))
    max_reg = min(ABA_HARD_MAX_REGRESSION_PCT, float(max_regression_pct))
    lower_set = {str(k) for k in (secondary_lower_is_better or ())}

    for name, arr in (("ctrl_before", ctrl_before), ("candidate", candidate), ("ctrl_after", ctrl_after)):
        if len(arr) < min_s:
            errors.append(f"{name} requires >= {min_s} samples (got {len(arr)}).")
        for v in arr:
            if not math.isfinite(float(v)) or float(v) <= 0.0:
                errors.append(f"{name} contains non-finite or non-positive sample ({v!r}).")

    if errors:
        return {"passed": False, "errors": errors}

    m_before = _median(ctrl_before)
    m_cand = _median(candidate)
    m_after = _median(ctrl_after)
    top_ctrl = max(m_before, m_after)

    if not math.isfinite(m_cand) or m_cand <= top_ctrl:
        errors.append(
            f"Candidate median {m_cand:.3f} did not beat BOTH flanking controls "
            f"(before={m_before:.3f}, after={m_after:.3f})."
        )

    if secondary_before and secondary_cand:
        for k, bval_raw in secondary_before.items():
            if k not in secondary_cand:
                continue
            bval = float(bval_raw)
            cval = float(secondary_cand[k])
            if not (math.isfinite(bval) and math.isfinite(cval)):
                errors.append(f"Secondary metric '{k}' has non-finite value.")
                continue
            if bval <= 0.0:
                continue
            if k in lower_set:
                reg_pct = ((cval - bval) / bval) * 100.0  # higher latency/KLD/VRAM = regression
            else:
                reg_pct = ((bval - cval) / bval) * 100.0  # lower throughput = regression
            if reg_pct > max_reg:
                errors.append(
                    f"Secondary metric '{k}' regressed {reg_pct:.2f}% (> {max_reg:.2f}% cap): "
                    f"{bval:.3f} -> {cval:.3f}."
                )

    gain_pct = ((m_cand - top_ctrl) / top_ctrl) * 100.0 if top_ctrl > 0 else 0.0
    return {
        "passed": len(errors) == 0,
        "median_ctrl_before": round(m_before, 4),
        "median_candidate": round(m_cand, 4),
        "median_ctrl_after": round(m_after, 4),
        "gain_vs_stronger_ctrl_pct": round(gain_pct, 2),
        "min_samples": min_s,
        "max_regression_pct": max_reg,
        "errors": errors,
    }


def record_wave(workdir: Path, entry: Dict[str, Any]) -> Path:
    decision = entry.get("decision")
    if decision not in ALLOWED_DECISIONS:
        raise ValueError(f"Invalid decision {decision!r}; must be one of {sorted(ALLOWED_DECISIONS)}.")
    category = entry.get("category")
    if category is not None and category not in ALLOWED_CATEGORIES:
        raise ValueError(f"Invalid category {category!r}; must be one of {sorted(ALLOWED_CATEGORIES)}.")
    regime = entry.get("regime")
    if regime is not None and str(regime).strip().lower() not in ALLOWED_REGIMES:
        raise ValueError(f"Invalid regime {regime!r}; must be one of {sorted(ALLOWED_REGIMES)}.")

    existing = load_ledger(workdir)
    wid = str(entry.get("wave_id", "")).strip()
    if not wid:
        raise ValueError("wave_id must be a non-empty string.")
    if any(str(e.get("wave_id")) == wid for e in existing):
        raise ValueError(f"Duplicate wave_id '{wid}' rejected (anti-padding rule).")

    ts = str(entry.get("timestamp_utc") or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    if existing and existing[-1].get("timestamp_utc") and ts < str(existing[-1]["timestamp_utc"]):
        raise ValueError(f"Non-monotonic timestamp_utc '{ts}' < '{existing[-1]['timestamp_utc']}'.")

    metrics = dict(entry.get("metrics", {}))
    normals = [
        float(metrics.get(k, 0.0) or 0.0)
        for k in ("normal_code_tps", "normal_prose_tps", "normal_reasoning_tps")
    ]
    if all(v > 0 for v in normals) and not metrics.get("normal_geomean_tps"):
        metrics["normal_geomean_tps"] = round((normals[0] * normals[1] * normals[2]) ** (1.0 / 3.0), 2)

    out_entry = dict(entry)
    out_entry["metrics"] = metrics
    out_entry["schema_version"] = "1.1"
    out_entry["timestamp_utc"] = ts
    out_entry["prev_entry_sha256"] = existing[-1].get("entry_sha256", "GENESIS") if existing else "GENESIS"
    out_entry.pop("entry_sha256", None)
    out_entry["entry_sha256"] = _entry_digest(out_entry)

    ledger_path = workdir / "waves_ledger.jsonl"
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(out_entry, allow_nan=False) + "\n")
    return ledger_path


def cmd_init(args: argparse.Namespace) -> int:
    args.workdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": "1.1",
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "staging_gpu_id": args.gpu_id,
    }
    (args.workdir / "workspace.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (args.workdir / "waves_ledger.jsonl").touch(exist_ok=True)
    print(f"[INIT OK] Workspace ready at {args.workdir} (staging GPU {args.gpu_id}).")
    print("  Next mandatory step: Phase 0 -> python scripts/phase0_silicon_xray.py --workdir ...")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    st_ok = (args.workdir / "silicon_truth.json").exists()
    mx_ok = (args.workdir / "model_xray.json").exists()
    entries = load_ledger(args.workdir)
    route = load_route_decision(args.workdir)
    sat = evaluate_saturation(entries, route_decision=route)

    if not st_ok:
        next_phase = "Phase 0: Bare-Metal Silicon X-Ray (silicon_truth.json missing)"
    elif not mx_ok:
        next_phase = "Phase 1: Full Model, Weight & Engine X-Ray (model_xray.json missing)"
    elif route is None:
        next_phase = "Phase 1.0: Run check-route (route_decision.json missing)"
    elif sat.get("custom_engine_pivot_required"):
        next_phase = "Phase 2A: IMMEDIATE Custom Fused Bare-Metal Engine Pivot (min CCS < 65%)"
    elif sat["should_stop"]:
        next_phase = "Phase 4 Graduation: Empirical saturation reached — certify & promote!"
    else:
        next_phase = "Phase 2B/4: Multi-Wave Hill-Climbing & Single-Lever AB Loop"

    status = {
        "workdir": str(args.workdir),
        "phase0_silicon_truth": st_ok,
        "phase1_model_xray": mx_ok,
        "route_decision": route["route"] if route else None,
        "waves_recorded": len(entries),
        "waves_completed": sat["waves_completed"],
        "total_active_gpu_hours": sat["total_active_gpu_hours"],
        "custom_engine_built": sat["custom_engine_built"],
        "keeps": sum(1 for e in entries if e.get("decision") == "KEEP"),
        "kills": sum(1 for e in entries if e.get("decision") == "KILL"),
        "saturation": sat,
        "next_mandatory_phase": next_phase,
    }
    print(json.dumps(status, indent=2))
    return 0


def cmd_check_wave(args: argparse.Namespace) -> int:
    ok, errors = check_wave_authorization(
        args.workdir,
        wave_id=args.wave,
        expected_hours=args.expected_hours,
        killtest_path=args.killtest,
        category=args.category,
    )
    if ok:
        print(f"[WAVE AUTHORIZED] '{args.wave}' cleared Phase 0/1, route & kill-test gates.")
        sat_w = evaluate_saturation(load_ledger(args.workdir), route_decision=load_route_decision(args.workdir))
        if sat_w.get("regime_imbalance_alert"):
            print(
                f"[REGIME IMBALANCE WARN] {sat_w['regime_imbalance_alert']} — "
                f"decode_waves={sat_w['decode_waves_completed']}/{sat_w['min_decode_waves_required']}, "
                f"prefill_waves={sat_w['prefill_waves_completed']}/{sat_w['min_prefill_waves_required']}. "
                "Switch next wave to the lagging regime!",
                file=sys.stderr,
            )
        return 0
    print(f"[WAVE BLOCKED] '{args.wave}' cannot start:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


def cmd_record_wave(args: argparse.Namespace) -> int:
    payload = json.loads(args.entry.read_text(encoding="utf-8"))
    decision = payload.get("decision")
    if decision not in ALLOWED_DECISIONS:
        print(f"[RECORD BLOCKED] Invalid decision {decision!r}.", file=sys.stderr)
        return 1
    if decision == "KEEP":
        for req in ("kld", "elf_vgpr_spills", "remaining_clear_paths"):
            if req not in payload:
                print(f"[RECORD BLOCKED] KEEP entry missing mandatory field '{req}'.", file=sys.stderr)
                return 1
        ok, errors = validate_accounting(
            payload.get("metrics", {}),
            lossless_required=bool(payload.get("lossless_required", True)),
            kld=payload["kld"],
            elf_vgpr_spills=payload["elf_vgpr_spills"],
            elf_sgpr_spills=payload.get("elf_sgpr_spills", 0),
            elf_priv_bytes=payload.get("elf_priv_bytes", 0),
            stochastic_temp=payload.get("stochastic_temp", 1.0),
            cross_backend_parity=bool(payload.get("cross_backend_parity", False)),
            top1_match_pct=payload.get("top1_match_pct"),
        )
        if not ok:
            print("[RECORD BLOCKED] KEEP decision violated quality/honesty gates:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
    try:
        path = record_wave(args.workdir, payload)
    except ValueError as exc:
        print(f"[RECORD BLOCKED] {exc}", file=sys.stderr)
        return 1
    print(f"[LEDGER OK] Recorded wave '{payload.get('wave_id')}' ({decision}) -> {path}")
    return 0


def cmd_check_stop(args: argparse.Namespace) -> int:
    entries = load_ledger(args.workdir)
    chain_ok, chain_errors = verify_ledger_chain(entries)
    if not chain_ok:
        print("[LEDGER TAMPERED] Hash-chain verification failed:", file=sys.stderr)
        for err in chain_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    route = load_route_decision(args.workdir)
    # Clamp floors so CLI cannot silently zero out campaign commitments
    eff_min_waves = max(DEFAULT_MIN_WAVES, int(args.min_waves))
    eff_min_hrs = max(DEFAULT_MIN_ACTIVE_GPU_HOURS, float(args.min_gpu_hours))
    eff_min_speedup = max(MIN_AMBITION_SPEEDUP_X, float(args.min_speedup_x))
    sat = evaluate_saturation(
        entries,
        min_speedup_x=eff_min_speedup,
        min_waves=eff_min_waves,
        min_gpu_hours=eff_min_hrs,
        enforce_campaign_floor=True,
        route_decision=route,
    )
    print(json.dumps(sat, indent=2))
    return 0 if sat["should_stop"] else 2


def cmd_check_route(args: argparse.Namespace) -> int:
    phys = load_xray_physics(args.workdir, precision_mode=args.precision_mode)
    res = evaluate_engine_route(
        dram_sust_gbs=phys["dram_sust_gbs"],
        best_soaked_tops=phys["best_soaked_tops"],
        active_weight_gb=phys["active_weight_gb"],
        active_params_b=phys["active_params_b"],
        stock_decode_tps=args.stock_decode_tps,
        stock_prefill_tps=args.stock_prefill_tps,
        stock_spec_tps=args.stock_spec_tps,
        best_drafter_ec=args.best_drafter_ec,
        drafter_min_ms=args.drafter_min_ms,
        verify_batch_size=args.verify_batch_size,
        kv_read_gb_per_step=args.kv_read_gb,
        is_moe=phys["is_moe"],
        expert_count=phys["expert_count"],
        expert_used_count=phys["expert_used_count"],
        moe_routed_weight_gb_b1=phys.get("routed_expert_weight_gb_b1", 0.0),
    )
    res["best_opcode"] = phys["best_opcode"]
    res["precision_mode"] = args.precision_mode
    res["silicon_sha256_prefix"] = phys["silicon_sha256_prefix"]
    res["model_xray_sha256_prefix"] = phys["model_xray_sha256_prefix"]
    rp = args.workdir / "route_decision.json"
    rp.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


def cmd_check_aba(args: argparse.Namespace) -> int:
    data = json.loads(args.input.read_text(encoding="utf-8"))
    res = evaluate_aba_interleaved(
        ctrl_before=data["ctrl_before"],
        candidate=data["candidate"],
        ctrl_after=data["ctrl_after"],
        secondary_before=data.get("secondary_before"),
        secondary_cand=data.get("secondary_cand"),
        secondary_lower_is_better=data.get("secondary_lower_is_better"),
        max_regression_pct=ABA_HARD_MAX_REGRESSION_PCT,
        min_samples=ABA_HARD_MIN_SAMPLES,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


def cmd_check_target(args: argparse.Namespace) -> int:
    phys = load_xray_physics(args.workdir, precision_mode=args.precision_mode)
    if args.regime == "prefill":
        comp_eff = 0.45 if phys["is_moe"] else 0.65
        floor = (comp_eff * phys["best_soaked_tops"] * 1000.0) / (2.0 * phys["active_params_b"])
    else:
        floor = (0.90 * phys["dram_sust_gbs"]) / phys["active_weight_gb"]
    res = compute_dynamic_target(
        wave0_speed=args.wave0,
        practical_ceiling=args.ceiling,
        current_speed=args.current,
        ambition_guide_x=args.ambition_guide,
        physics_ceiling_floor=floor,
    )
    print(json.dumps(res, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inference Doctor w/X-Ray v1.4.0 hardened state-machine & quality gate CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize a hill-climb workspace")
    p_init.add_argument("--workdir", type=Path, required=True)
    p_init.add_argument("--gpu-id", type=int, default=1)
    p_init.set_defaults(func=cmd_init)

    p_st = sub.add_parser("status", help="Inspect workspace state and next mandatory phase")
    p_st.add_argument("--workdir", type=Path, required=True)
    p_st.set_defaults(func=cmd_status)

    p_rt = sub.add_parser(
        "check-route",
        help="Persist tamper-resistant route_decision.json (stock vs custom-fused engine)",
    )
    p_rt.add_argument("--workdir", type=Path, required=True)
    p_rt.add_argument("--stock-decode-tps", type=float, required=True)
    p_rt.add_argument("--stock-prefill-tps", type=float, required=True)
    p_rt.add_argument("--stock-spec-tps", type=float, default=None)
    p_rt.add_argument("--best-drafter-ec", type=float, default=1.0)
    p_rt.add_argument("--drafter-min-ms", type=float, default=0.0)
    p_rt.add_argument("--verify-batch-size", type=int, default=1)
    p_rt.add_argument("--kv-read-gb", type=float, default=0.0)
    p_rt.add_argument("--precision-mode", default="auto")
    p_rt.set_defaults(func=cmd_check_route)

    p_cw = sub.add_parser("check-wave", help="Verify Phase 0/1, route lock & kill-test gates")
    p_cw.add_argument("--workdir", type=Path, required=True)
    p_cw.add_argument("--wave", required=True)
    p_cw.add_argument("--expected-hours", type=float, default=1.0)
    p_cw.add_argument("--killtest", type=Path, default=None)
    p_cw.add_argument("--category", default=None)
    p_cw.set_defaults(func=cmd_check_wave)

    p_rw = sub.add_parser("record-wave", help="Validate & hash-chain append a wave entry to waves_ledger.jsonl")
    p_rw.add_argument("--workdir", type=Path, required=True)
    p_rw.add_argument("--entry", type=Path, required=True)
    p_rw.set_defaults(func=cmd_record_wave)

    p_cs = sub.add_parser("check-stop", help="Evaluate Pareto split-regime CCS, custom-engine lock & floors")
    p_cs.add_argument("--workdir", type=Path, required=True)
    p_cs.add_argument("--min-speedup-x", type=float, default=MIN_AMBITION_SPEEDUP_X)
    p_cs.add_argument("--min-waves", type=int, default=DEFAULT_MIN_WAVES)
    p_cs.add_argument("--min-gpu-hours", type=float, default=DEFAULT_MIN_ACTIVE_GPU_HOURS)
    p_cs.set_defaults(func=cmd_check_stop)

    p_aba = sub.add_parser("check-aba", help="Validate interleaved A/B/A control-candidate-control sweep")
    p_aba.add_argument("--input", type=Path, required=True)
    p_aba.set_defaults(func=cmd_check_aba)

    p_tgt = sub.add_parser("check-target", help="Compute X-Ray-anchored dynamic target & CCS (anti-sandbagging)")
    p_tgt.add_argument("--workdir", type=Path, required=True)
    p_tgt.add_argument("--regime", choices=["decode", "prefill"], default="decode")
    p_tgt.add_argument("--precision-mode", default="auto")
    p_tgt.add_argument("--wave0", type=float, required=True)
    p_tgt.add_argument("--ceiling", type=float, required=True)
    p_tgt.add_argument("--current", type=float, default=None)
    p_tgt.add_argument("--ambition-guide", type=float, default=MIN_AMBITION_SPEEDUP_X)
    p_tgt.set_defaults(func=cmd_check_target)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
