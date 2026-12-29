#!/usr/bin/env python3
"""hillclimb_gate.py — State-Machine & Accounting Enforcer for Zero-Priors Hill-Climbing.

Enforces the five immutable laws across an optimization workspace:
  - Blocks Wave 1 until BOTH `silicon_truth.json` (Phase 0) and `model_xray.json` (Phase 1) exist.
  - Blocks any multi-hour wave (`expected_hours > 0.5`) unless a passing kill-test JSON is supplied.
  - Enforces Gate E0 (0 ELF spills) and Gate Q1 (0.0000 KLD for lossless; < 0.015 for lossy).
  - Enforces honest accounting (Gate P0): rejects blending tool-call speeds with normal speeds
    without separate normal domains, and rejects single-run unconfirmed stochastic T=1.0 claims.
  - Evaluates empirical silicon saturation stop criteria (>=90% DRAM pin wall or 3 consecutive
    killed orthogonal levers).
  - Appends every KEEP/KILL/DEFER outcome to `waves_ledger.jsonl`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


LOSSY_KLD_MAX = 0.015
KILLTEST_HOURS_THRESHOLD = 0.5
SATURATION_DRAM_PCT = 90.0
SATURATION_CONSECUTIVE_KILLS = 3
MIN_AMBITION_SPEEDUP_X = 3.0
CCS_UNDER_OPT_PCT = 70.0
CCS_DIMINISHING_FLOOR_PCT = 75.0
CCS_SATURATED_PCT = 85.0


def compute_dynamic_target(
    wave0_speed: float,
    practical_ceiling: float,
    current_speed: Optional[float] = None,
    ambition_guide_x: float = MIN_AMBITION_SPEEDUP_X,
) -> Dict[str, Any]:
    """Compute X-Ray-anchored dynamic target & Ceiling Capture Score (CCS).

    Blends Phase-0/1 practical silicon ceilings with aspiration:
      - High headroom  (R_phys >= ambition_guide_x): max(ambition_guide_x, 0.80 * R_phys)
      - Medium headroom (1.5 <= R_phys < guide):     0.85 * R_phys
      - Tight / optimized (R_phys < 1.5):            0.90 * R_phys
    """
    if wave0_speed <= 0 or practical_ceiling <= 0:
        raise ValueError("wave0_speed and practical_ceiling must be > 0.")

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
        ccs_pct = (current_speed / practical_ceiling) * 100.0
        if ccs_pct < CCS_UNDER_OPT_PCT:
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


def check_prerequisites(workdir: Path) -> Tuple[bool, List[str]]:
    missing: List[str] = []
    st_path = workdir / "silicon_truth.json"
    mx_path = workdir / "model_xray.json"

    if not st_path.exists():
        missing.append("Phase 0 missing: silicon_truth.json not found. Run phase0_silicon_xray.py first.")
    else:
        st = json.loads(st_path.read_text(encoding="utf-8"))
        if st.get("rooflines", {}).get("formula_divisor") != 16:
            missing.append("Phase 0 invalid: silicon_truth.json must use exact verify ridge formula_divisor == 16.")

    if not mx_path.exists():
        missing.append("Phase 1 missing: model_xray.json not found. Run phase1_model_xray.py first.")

    return len(missing) == 0, missing


def check_wave_authorization(
    workdir: Path,
    wave_id: str,
    expected_hours: float = 1.0,
    killtest_path: Optional[Path] = None,
) -> Tuple[bool, List[str]]:
    ok, reasons = check_prerequisites(workdir)
    errors = list(reasons)

    if expected_hours > KILLTEST_HOURS_THRESHOLD:
        if killtest_path is None or not killtest_path.exists():
            errors.append(
                f"Wave '{wave_id}' estimates {expected_hours:.1f}h (> {KILLTEST_HOURS_THRESHOLD}h) "
                "without a passing 5-15 min kill-test JSON. Run a kill-test first!"
            )
        else:
            kt = json.loads(killtest_path.read_text(encoding="utf-8"))
            if not kt.get("passed", False):
                errors.append(f"Kill-test artifact {killtest_path} did NOT pass (passed={kt.get('passed')}).")

    return len(errors) == 0, errors


def validate_accounting(
    metrics: Dict[str, Any],
    *,
    lossless_required: bool,
    kld: float,
    elf_vgpr_spills: int,
    stochastic_temp: float = 1.0,
) -> Tuple[bool, List[str]]:
    """Enforce honest accounting (P0), zero ELF spills (E0), and KLD bounds (Q1)."""
    errors: List[str] = []

    if elf_vgpr_spills > 0:
        errors.append(f"Gate E0 failed: elf_vgpr_spills={elf_vgpr_spills} (must be 0).")

    if lossless_required:
        if kld > 0.0:
            errors.append(f"Gate Q1 (lossless) failed: kld={kld:.6f} > 0.000000.")
    else:
        if kld >= LOSSY_KLD_MAX:
            errors.append(f"Gate Q1 (lossy) failed: kld={kld:.6f} >= {LOSSY_KLD_MAX}.")

    # Anti-fake-accounting checks
    if metrics.get("blended_tool_and_normal", False):
        errors.append(
            "Gate P0 failed: Refusing blended tool-call + normal throughput headline! "
            "Report normal_code_tps, normal_prose_tps, normal_reasoning_tps separately from tool_call_tps."
        )

    has_tool = float(metrics.get("tool_call_tps", 0.0) or 0.0) > 0.0
    normal_domains = [
        float(metrics.get(k, 0.0) or 0.0)
        for k in ("normal_code_tps", "normal_prose_tps", "normal_reasoning_tps")
    ]
    if has_tool and not all(v > 0.0 for v in normal_domains):
        errors.append(
            "Gate P0 failed: tool_call_tps reported without complete normal domain measurements "
            "(normal_code_tps, normal_prose_tps, normal_reasoning_tps)."
        )

    runs_confirmed = int(metrics.get("runs_confirmed", 0) or 0)
    if stochastic_temp > 0.0 and runs_confirmed < 2:
        errors.append(
            f"Gate P0 failed: stochastic decode (T={stochastic_temp}) requires >= 2 cold repeat runs "
            f"(got runs_confirmed={runs_confirmed})."
        )

    return len(errors) == 0, errors


def evaluate_saturation(
    entries: List[Dict[str, Any]],
    min_speedup_x: float = MIN_AMBITION_SPEEDUP_X,
    baseline_already_optimized: bool = False,
) -> Dict[str, Any]:
    """Check empirical saturation using CCS, dynamic targets & 3-breaker anti-wheel-spinning."""
    max_dram_pin = 0.0
    best_avg_speedup_x: Optional[float] = None
    best_ccs_pct: Optional[float] = None
    latest_dynamic_target_x: Optional[float] = None
    already_opt = baseline_already_optimized or any(
        bool(e.get("baseline_already_optimized", False)) for e in entries
    )

    for e in entries:
        m = e.get("metrics", {})
        pin = float(m.get("dram_pin_pct", 0.0) or 0.0)
        max_dram_pin = max(max_dram_pin, pin)

        cand_avg: Optional[float] = None
        if m.get("avg_speedup_vs_base_x") is not None:
            cand_avg = float(m["avg_speedup_vs_base_x"])
        elif m.get("avg_speedup_x") is not None:
            cand_avg = float(m["avg_speedup_x"])
        else:
            comps = [
                float(m[k])
                for k in ("normal_speedup_vs_base_x", "prefill_speedup_vs_base_x", "tool_speedup_vs_base_x")
                if m.get(k) is not None and float(m[k]) > 0.0
            ]
            if comps:
                cand_avg = sum(comps) / len(comps)
        if cand_avg is not None:
            best_avg_speedup_x = cand_avg if best_avg_speedup_x is None else max(best_avg_speedup_x, cand_avg)

        cand_ccs: Optional[float] = None
        if m.get("ccs_pct") is not None:
            cand_ccs = float(m["ccs_pct"])
        else:
            ccs_comps = [
                float(m[k])
                for k in ("ccs_decode_pct", "ccs_prefill_pct")
                if m.get(k) is not None
            ]
            if ccs_comps:
                cand_ccs = sum(ccs_comps) / len(ccs_comps)
        if cand_ccs is not None:
            best_ccs_pct = cand_ccs if best_ccs_pct is None else max(best_ccs_pct, cand_ccs)

        if m.get("dynamic_target_x") is not None:
            latest_dynamic_target_x = float(m["dynamic_target_x"])

    remaining_clear_paths = int(entries[-1].get("remaining_clear_paths", 0) or 0) if entries else 0

    # Check tail for 3 consecutive KILLED waves across orthogonal categories
    tail_kills = []
    for e in reversed(entries):
        if e.get("decision") == "KILL":
            tail_kills.append(e)
        else:
            break

    orthogonal_kill_categories = {e.get("category") for e in tail_kills[:SATURATION_CONSECUTIVE_KILLS]}
    three_orthogonal_kills = (
        len(tail_kills) >= SATURATION_CONSECUTIVE_KILLS
        and len(orthogonal_kill_categories) >= SATURATION_CONSECUTIVE_KILLS
    )
    dram_saturated = max_dram_pin >= SATURATION_DRAM_PCT
    ccs_saturated = best_ccs_pct is not None and best_ccs_pct >= CCS_SATURATED_PCT
    eff_target_x = latest_dynamic_target_x if latest_dynamic_target_x is not None else min_speedup_x
    target_3x_met = already_opt or (best_avg_speedup_x is not None and best_avg_speedup_x >= eff_target_x)

    # 3-Breaker Anti-Wheel-Spinning Circuit Breaker
    breaker_tripped: Optional[str] = None
    pivot_required = False

    # Breaker 1: Diminishing-returns velocity floor (last 2 consecutive KEEP waves < +3% & CCS >= 75%)
    tail_keeps = [e for e in entries[-2:] if e.get("decision") == "KEEP"]
    if (
        len(entries) >= 2
        and len(tail_keeps) == 2
        and all("wave_gain_pct" in e.get("metrics", {}) for e in tail_keeps)
        and all(float(e["metrics"]["wave_gain_pct"]) < 3.0 for e in tail_keeps)
        and best_ccs_pct is not None
        and best_ccs_pct >= CCS_DIMINISHING_FLOOR_PCT
    ):
        breaker_tripped = "diminishing_returns_velocity"

    # Breaker 2: Orthogonal kill-test exhaustion
    if breaker_tripped is None and three_orthogonal_kills and remaining_clear_paths == 0:
        breaker_tripped = "orthogonal_kill_exhaustion"

    # Breaker 3: Plateau pivot breaker (last 4 entries gain sum < +5% OR >= 4 GPU hrs < +5% while CCS < 85%)
    if breaker_tripped is None and len(entries) >= 4:
        last4 = entries[-4:]
        if all("wave_gain_pct" in e.get("metrics", {}) for e in last4):
            cum_gain = sum(float(e["metrics"]["wave_gain_pct"]) for e in last4)
            cum_gpu_hrs = sum(float(e.get("metrics", {}).get("wave_active_gpu_hours", 0.0) or 0.0) for e in last4)
            if (cum_gain < 5.0 or (cum_gpu_hrs >= 4.0 and cum_gain < 5.0)) and (
                best_ccs_pct is None or best_ccs_pct < CCS_SATURATED_PCT
            ):
                breaker_tripped = "plateau_blind_council_pivot"
                pivot_required = True

    reasons: List[str] = []
    should_stop = False

    if breaker_tripped in ("diminishing_returns_velocity", "orthogonal_kill_exhaustion"):
        should_stop = True
        if breaker_tripped == "diminishing_returns_velocity":
            reasons.append(
                f"Breaker 1 tripped (diminishing_returns_velocity): last 2 KEEP waves < +3.0% "
                f"at CCS={best_ccs_pct:.1f}% >= {CCS_DIMINISHING_FLOOR_PCT:.0f}% — graduate cleanly!"
            )
        else:
            reasons.append(
                f"Breaker 2 tripped (orthogonal_kill_exhaustion): {SATURATION_CONSECUTIVE_KILLS} consecutive "
                f"KILLED orthogonal waves ({sorted(orthogonal_kill_categories)}) with 0 clear paths remaining."
            )
    elif pivot_required:
        should_stop = False
        reasons.append(
            "Breaker 3 tripped (plateau_blind_council_pivot): PLATEAU BREAKER TRIPPED — freeze coding and "
            "run a 10-min Blind Council paradigm audit before any more waves "
            "(or graduate if no new paradigm passes a 15-min kill-test)!"
        )
    elif best_ccs_pct is not None and best_ccs_pct < CCS_UNDER_OPT_PCT:
        should_stop = False
        reasons.append(
            f"CCS={best_ccs_pct:.1f}% < {CCS_UNDER_OPT_PCT:.0f}% (UNDER_OPTIMIZED) — "
            "do NOT stop; attack structural step-functions!"
        )
    elif remaining_clear_paths > 0:
        should_stop = False
        reasons.append(
            f"{remaining_clear_paths} clear improvement path(s) still open — do NOT stop; keep executing waves!"
        )
    elif (not already_opt) and (best_avg_speedup_x is not None) and (best_avg_speedup_x < eff_target_x):
        should_stop = False
        reasons.append(
            f"Average speedup vs unmodified base model ({best_avg_speedup_x:.2f}x) < {eff_target_x:.2f}x "
            "dynamic target — do NOT stop; continue multi-turn hill-climbing!"
        )
    else:
        should_stop = dram_saturated or ccs_saturated or three_orthogonal_kills
        if dram_saturated:
            reasons.append(f"DRAM pin wall reached: {max_dram_pin:.1f}% >= {SATURATION_DRAM_PCT:.1f}%.")
        if ccs_saturated:
            reasons.append(f"CCS silicon saturation reached: {best_ccs_pct:.1f}% >= {CCS_SATURATED_PCT:.0f}%.")
        if three_orthogonal_kills:
            reasons.append(
                f"{SATURATION_CONSECUTIVE_KILLS} consecutive KILLED orthogonal waves "
                f"({sorted(orthogonal_kill_categories)})."
            )
        if not already_opt and best_avg_speedup_x is not None and best_avg_speedup_x >= eff_target_x:
            reasons.append(f"Dynamic target >= {eff_target_x:.2f}x vs unmodified base model MET ({best_avg_speedup_x:.2f}x).")

    return {
        "should_stop": should_stop,
        "max_dram_pin_pct": max_dram_pin,
        "best_avg_speedup_vs_base_x": round(best_avg_speedup_x, 3) if best_avg_speedup_x is not None else None,
        "best_ccs_pct": round(best_ccs_pct, 2) if best_ccs_pct is not None else None,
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
    max_regression_pct: float = 3.0,
    min_samples: int = 6,
) -> Dict[str, Any]:
    """Interleaved A/B/A (control -> candidate -> control) noise-control gate.

    Adapted with credit from 0xSero's `sybil-solutions/inference-optimisation-skill`.
    Accepts candidate ONLY if its median strictly beats BOTH flanking control medians
    with >= `min_samples` per leg and no secondary metric regresses by > `max_regression_pct`.
    """
    errors: List[str] = []
    for name, arr in (("ctrl_before", ctrl_before), ("candidate", candidate), ("ctrl_after", ctrl_after)):
        if len(arr) < min_samples:
            errors.append(f"{name} requires >= {min_samples} samples (got {len(arr)}).")

    if errors:
        return {"passed": False, "errors": errors}

    m_before = _median(ctrl_before)
    m_cand = _median(candidate)
    m_after = _median(ctrl_after)
    top_ctrl = max(m_before, m_after)

    if m_cand <= top_ctrl:
        errors.append(
            f"Candidate median {m_cand:.3f} did not beat BOTH flanking controls "
            f"(before={m_before:.3f}, after={m_after:.3f})."
        )

    sec_regressions: List[str] = []
    if secondary_before and secondary_cand:
        for k, bval in secondary_before.items():
            if k not in secondary_cand or bval <= 0:
                continue
            cval = float(secondary_cand[k])
            reg_pct = ((bval - cval) / bval) * 100.0
            if reg_pct > max_regression_pct:
                sec_regressions.append(
                    f"Secondary metric '{k}' regressed {reg_pct:.2f}% (> {max_regression_pct:.2f}% cap): "
                    f"{bval:.3f} -> {cval:.3f}."
                )
    errors.extend(sec_regressions)

    gain_pct = ((m_cand - top_ctrl) / top_ctrl) * 100.0 if top_ctrl > 0 else 0.0
    return {
        "passed": len(errors) == 0,
        "median_ctrl_before": round(m_before, 4),
        "median_candidate": round(m_cand, 4),
        "median_ctrl_after": round(m_after, 4),
        "gain_vs_stronger_ctrl_pct": round(gain_pct, 2),
        "min_samples": min_samples,
        "max_regression_pct": max_regression_pct,
        "errors": errors,
    }


def record_wave(workdir: Path, entry: Dict[str, Any]) -> Path:
    metrics = entry.get("metrics", {})
    normals = [
        float(metrics.get(k, 0.0) or 0.0)
        for k in ("normal_code_tps", "normal_prose_tps", "normal_reasoning_tps")
    ]
    if all(v > 0 for v in normals) and not metrics.get("normal_geomean_tps"):
        metrics["normal_geomean_tps"] = round((normals[0] * normals[1] * normals[2]) ** (1.0 / 3.0), 2)
    entry["metrics"] = metrics
    entry.setdefault("schema_version", "1.0")
    entry.setdefault("timestamp_utc", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    ledger_path = workdir / "waves_ledger.jsonl"
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return ledger_path


def cmd_init(args: argparse.Namespace) -> int:
    args.workdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": "1.0",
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
    sat = evaluate_saturation(entries)

    if not st_ok:
        next_phase = "Phase 0: Bare-Metal Silicon X-Ray (silicon_truth.json missing)"
    elif not mx_ok:
        next_phase = "Phase 1: Full Model, Weight & Engine X-Ray (model_xray.json missing)"
    elif sat["should_stop"]:
        next_phase = "Phase 4 Graduation: Empirical saturation reached — certify & promote!"
    else:
        next_phase = "Phase 2/4: Adversarial Plan & Single-Lever AB Hill-Climbing"

    status = {
        "workdir": str(args.workdir),
        "phase0_silicon_truth": st_ok,
        "phase1_model_xray": mx_ok,
        "waves_recorded": len(entries),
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
    )
    if ok:
        print(f"[WAVE AUTHORIZED] '{args.wave}' cleared Phase 0/1 & kill-test gates.")
        return 0
    print(f"[WAVE BLOCKED] '{args.wave}' cannot start:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


def cmd_record_wave(args: argparse.Namespace) -> int:
    payload = json.loads(args.entry.read_text(encoding="utf-8"))
    if payload.get("decision") == "KEEP":
        ok, errors = validate_accounting(
            payload.get("metrics", {}),
            lossless_required=bool(payload.get("lossless_required", True)),
            kld=float(payload.get("kld", 0.0)),
            elf_vgpr_spills=int(payload.get("elf_vgpr_spills", 0)),
            stochastic_temp=float(payload.get("stochastic_temp", 1.0)),
        )
        if not ok:
            print("[RECORD BLOCKED] KEEP decision violated quality/honesty gates:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
    path = record_wave(args.workdir, payload)
    print(f"[LEDGER OK] Recorded wave '{payload.get('wave_id')}' ({payload.get('decision')}) -> {path}")
    return 0


def cmd_check_stop(args: argparse.Namespace) -> int:
    entries = load_ledger(args.workdir)
    sat = evaluate_saturation(
        entries,
        min_speedup_x=args.min_speedup_x,
        baseline_already_optimized=args.already_optimized,
    )
    print(json.dumps(sat, indent=2))
    return 0


def cmd_check_aba(args: argparse.Namespace) -> int:
    data = json.loads(args.input.read_text(encoding="utf-8"))
    res = evaluate_aba_interleaved(
        ctrl_before=data["ctrl_before"],
        candidate=data["candidate"],
        ctrl_after=data["ctrl_after"],
        secondary_before=data.get("secondary_before"),
        secondary_cand=data.get("secondary_cand"),
        max_regression_pct=float(data.get("max_regression_pct", 3.0)),
        min_samples=int(data.get("min_samples", 6)),
    )
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


def cmd_check_target(args: argparse.Namespace) -> int:
    res = compute_dynamic_target(
        wave0_speed=args.wave0,
        practical_ceiling=args.ceiling,
        current_speed=args.current,
        ambition_guide_x=args.ambition_guide,
    )
    print(json.dumps(res, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-Priors Inference Hill-Climbing state-machine & quality gate CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize a hill-climb workspace")
    p_init.add_argument("--workdir", type=Path, required=True)
    p_init.add_argument("--gpu-id", type=int, default=1)
    p_init.set_defaults(func=cmd_init)

    p_st = sub.add_parser("status", help="Inspect workspace state and next mandatory phase")
    p_st.add_argument("--workdir", type=Path, required=True)
    p_st.set_defaults(func=cmd_status)

    p_cw = sub.add_parser("check-wave", help="Verify Phase 0/1 & kill-test gates before starting a wave")
    p_cw.add_argument("--workdir", type=Path, required=True)
    p_cw.add_argument("--wave", required=True)
    p_cw.add_argument("--expected-hours", type=float, default=1.0)
    p_cw.add_argument("--killtest", type=Path, default=None)
    p_cw.set_defaults(func=cmd_check_wave)

    p_rw = sub.add_parser("record-wave", help="Validate & append a wave entry JSON to waves_ledger.jsonl")
    p_rw.add_argument("--workdir", type=Path, required=True)
    p_rw.add_argument("--entry", type=Path, required=True)
    p_rw.set_defaults(func=cmd_record_wave)

    p_cs = sub.add_parser("check-stop", help="Evaluate empirical silicon saturation & >=3.0x-vs-base stop criteria")
    p_cs.add_argument("--workdir", type=Path, required=True)
    p_cs.add_argument("--min-speedup-x", type=float, default=MIN_AMBITION_SPEEDUP_X)
    p_cs.add_argument(
        "--already-optimized",
        action="store_true",
        help="Set ONLY if starting from an already-optimized stack rather than an unmodified stock base model.",
    )
    p_cs.set_defaults(func=cmd_check_stop)

    p_aba = sub.add_parser("check-aba", help="Validate interleaved A/B/A control-candidate-control sweep")
    p_aba.add_argument("--input", type=Path, required=True)
    p_aba.set_defaults(func=cmd_check_aba)

    p_tgt = sub.add_parser("check-target", help="Compute X-Ray-anchored dynamic target & Ceiling Capture Score (CCS)")
    p_tgt.add_argument("--wave0", type=float, required=True, help="Unmodified Wave-0 base speed")
    p_tgt.add_argument("--ceiling", type=float, required=True, help="Phase-0/1 practical silicon ceiling (C_practical)")
    p_tgt.add_argument("--current", type=float, default=None, help="Current live measured speed")
    p_tgt.add_argument("--ambition-guide", type=float, default=MIN_AMBITION_SPEEDUP_X)
    p_tgt.set_defaults(func=cmd_check_target)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
