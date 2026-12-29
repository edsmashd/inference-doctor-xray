#!/usr/bin/env python3
"""phase0_silicon_xray.py — Phase 0 Bare-Metal Silicon X-Ray & Exact Roofline Calculator.

Computes exact verified rooflines using the mandatory divisor-16 formula:
    B_ridge(b) = (b * P_sust * 1000) / (16 * BW_sust)

Where:
    b       = bits per weight (e.g., 4.0, 4.5, 8.0, 16.0)
    P_sust  = sustained post-soak TOPS/TFLOPS for the active opcode (1 TOPS = 1000 GFLOP/s)
    BW_sust = sustained post-soak DRAM bandwidth in GB/s

Derivation (2 FLOPs per MAC, 8 bits per byte):
    AI(B, b) = (B * 2) / (b / 8) = (B * 16) / b  FLOP/byte
    Setting AI(B_ridge, b) = (P_sust * 1000) / BW_sust gives:
    B_ridge(b) = (b * P_sust * 1000) / (16 * BW_sust)
    Example: at b=4.5, P_sust=70 TOPS (70,000 GFLOP/s), BW_sust=576 GB/s:
    B_ridge = 4.5 * 70000 / (16 * 576) = 34.18 tokens.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional


FORMULA_DIVISOR = 16


def compute_verify_ridge(
    bits_per_weight: float,
    sustained_tops: float,
    dram_sust_gbs: float,
) -> float:
    """Compute exact verify batch ridge B_ridge = b * (P_sust * 1000) / (16 * BW_sust).

    Uses divisor 16 (2 FLOPs/MAC * 8 bits/byte) to avoid the common 2x-error
    divisor-8 mistake that overestimates verify ridge by 2x.
    """
    if bits_per_weight <= 0 or sustained_tops <= 0 or dram_sust_gbs <= 0:
        raise ValueError("bits_per_weight, sustained_tops, and dram_sust_gbs must be > 0")
    p_gflops = sustained_tops * 1000.0
    return (bits_per_weight * p_gflops) / (FORMULA_DIVISOR * dram_sust_gbs)


def detect_gpu_summary(gpu_id: int = 0) -> Dict[str, str]:
    """Best-effort non-destructive GPU identification via rocm-smi or nvidia-smi."""
    info = {
        "name": f"GPU-{gpu_id} (unprobed)",
        "vendor": "other",
        "arch": "unknown",
        "os": f"{platform.system()} {platform.release()}",
        "driver": "unknown",
        "sdk": "unknown",
    }
    for cmd, vendor in (
        (["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader", "-i", str(gpu_id)], "nvidia"),
        (["rocm-smi", "--showproductname", "--showdriverversion"], "amd"),
        (["system_profiler", "SPDisplaysDataType"], "apple"),
    ):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                if vendor == "apple" and "Apple" not in proc.stdout:
                    continue
                info["vendor"] = vendor
                first = proc.stdout.strip().splitlines()[0]
                info["name"] = first.strip()
                if vendor == "nvidia" and "," in first:
                    parts = [p.strip() for p in first.split(",", 1)]
                    info["name"], info["driver"] = parts[0], parts[1]
                elif vendor == "apple":
                    for line in proc.stdout.splitlines():
                        if "Chipset Model:" in line:
                            info["name"] = line.split(":", 1)[1].strip()
                            info["arch"] = "metal"
                            break
                break
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    return info


def build_silicon_truth(
    *,
    device_name: str,
    vendor: str,
    arch: str,
    vram_gib: float,
    dram_spec_gbs: Optional[float],
    dram_sust_gbs: float,
    mall_cliff_mib: float,
    primary_opcode: str,
    sustained_tops: float,
    peak_spec_tops: float = 0.0,
    secondary_opcodes: Optional[Dict[str, float]] = None,
    opcode_dtype_compat: Optional[Dict[str, List[str]]] = None,
    mall_peak_gbs: float = 0.0,
    d2d_gbs: float = 0.0,
    d2h_gbs: float = 0.0,
    h2d_gbs: float = 0.0,
    graph_capture_safe: bool = True,
    graph_capture_notes: str = "",
    launch_overhead_us: float = 4.0,
    os_name: Optional[str] = None,
    driver: str = "measured",
    sdk: str = "measured",
    bpw_grid: Optional[List[float]] = None,
    probes_run: Optional[List[str]] = None,
) -> Dict[str, object]:
    if bpw_grid is None:
        bpw_grid = [4.0, 4.5, 6.0, 8.0, 16.0]
    if probes_run is None:
        probes_run = ["M1_dram_mall_sweep", "M2_soaked_opcode", "M3_ridge_occupancy", "M4_kloop", "M5_runtime_copy"]

    eff_pct: Optional[float] = (
        round((dram_sust_gbs / dram_spec_gbs) * 100.0, 2)
        if (dram_spec_gbs is not None and dram_spec_gbs > 0)
        else None
    )
    ridges = {
        f"{bpw:.1f}": round(compute_verify_ridge(bpw, sustained_tops, dram_sust_gbs), 2)
        for bpw in bpw_grid
    }
    compute_obj: Dict[str, object] = {
        "primary_opcode": primary_opcode,
        "peak_spec_tops": peak_spec_tops,
        "sustained_tops": sustained_tops,
    }
    if secondary_opcodes:
        compute_obj["secondary_opcodes"] = {k: float(v) for k, v in secondary_opcodes.items()}
    if opcode_dtype_compat:
        compute_obj["opcode_dtype_compat"] = opcode_dtype_compat
    return {
        "schema_version": "1.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": {
            "name": device_name,
            "vendor": vendor,
            "arch": arch,
            "vram_gib": vram_gib,
            "os": os_name or f"{platform.system()} {platform.release()}",
            "driver": driver,
            "sdk": sdk,
        },
        "memory": {
            "dram_spec_gbs": dram_spec_gbs,
            "dram_sust_gbs": dram_sust_gbs,
            "dram_efficiency_pct": eff_pct,
            "mall_cliff_mib": mall_cliff_mib,
            "mall_peak_gbs": mall_peak_gbs,
            "d2d_gbs": d2d_gbs,
            "d2h_gbs": d2h_gbs,
            "h2d_gbs": h2d_gbs,
        },
        "compute": compute_obj,
        "rooflines": {
            "formula_divisor": FORMULA_DIVISOR,
            "verify_ridge_by_bpw": ridges,
            "prefill_cliff_note": (
                f"Verify/prefill transitions from memory-bound to compute-bound at "
                f"B_ridge(4.5 bpw) = {ridges.get('4.5', 'N/A')} tokens."
            ),
        },
        "runtime": {
            "graph_capture_safe": graph_capture_safe,
            "graph_capture_notes": graph_capture_notes,
            "launch_overhead_us": launch_overhead_us,
        },
        "probes_run": probes_run,
    }


def render_silicon_report(truth: Dict[str, object]) -> str:
    dev = truth["device"]
    mem = truth["memory"]
    comp = truth["compute"]
    roof = truth["rooflines"]
    rt = truth["runtime"]

    ridge_rows = "\n".join(
        f"| `{bpw}` bpw | `{val}` tokens |"
        for bpw, val in roof["verify_ridge_by_bpw"].items()
    )
    return f"""# SILICON_REPORT — Phase 0 Bare-Metal Truth

> Generated `{truth['timestamp_utc']}` by `phase0_silicon_xray.py` (Zero-Priors Inference Hill-Climbing).

## 1. Device & Runtime Envelope
- **Device:** `{dev['name']}` (`{dev['vendor']}` / `{dev['arch']}`, `{dev['vram_gib']} GiB` VRAM)
- **OS / Driver / SDK:** `{dev['os']}` / `{dev['driver']}` / `{dev['sdk']}`
- **Graph Capture Safe:** `{rt['graph_capture_safe']}` {('— ' + rt['graph_capture_notes']) if rt.get('graph_capture_notes') else ''}
- **Measured Launch Overhead:** `{rt['launch_overhead_us']} us`

## 2. Memory Hierarchy (M1 & M5)
- **DRAM Spec vs Post-Soak Sustained:** `{mem['dram_spec_gbs']} GB/s` spec -> **`{mem['dram_sust_gbs']} GB/s` sustained** (`{mem['dram_efficiency_pct']}%`)
- **MALL / L2 Cache Cliff:** **`{mem['mall_cliff_mib']} MiB`** (peak `{mem.get('mall_peak_gbs', 0)} GB/s`)
  - *Rule:* Standalone kernel kill-tests MUST rotate working sets `>= {max(4.0 * mem['mall_cliff_mib'], 256.0):.0f} MiB` (`>= 4x` cache cliff) to avoid cache-resident mirages!
- **Copy Rates:** `D2D = {mem.get('d2d_gbs', 0)} GB/s`, `H2D = {mem.get('h2d_gbs', 0)} GB/s`, `D2H = {mem.get('d2h_gbs', 0)} GB/s`

## 3. Compute & Exact Verify Rooflines (M2 & M3)
- **Active Opcode:** `{comp['primary_opcode']}` — **`{comp['sustained_tops']} TOPS` post-soak sustained** (spec: `{comp.get('peak_spec_tops', 0)} TOPS`)
- **Exact Verify Ridge Formula (`divisor = {roof['formula_divisor']}`):**
  $$B_{{\\text{{ridge}}}}(b) = \\frac{{b \\cdot P_{{\\text{{sust}}}} \\cdot 1000}}{{16 \\cdot BW_{{\\text{{sust}}}}}}$$

| Weight Precision | Exact Verify Ridge (`B_ridge`) |
|---|---|
{ridge_rows}

## 4. Probes Logged
- {', '.join(f'`{p}`' for p in truth.get('probes_run', []))}
"""


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 0: Generate silicon_truth.json & SILICON_REPORT.md from measured M1-M5 probes."
    )
    parser.add_argument("--workdir", type=Path, required=True, help="Hill-climb workspace directory")
    parser.add_argument("--gpu-id", type=int, default=0, help="Target GPU index for probe metadata")
    parser.add_argument("--ingest", type=Path, default=None, help="JSON file with measured M1-M5 probe numbers")
    parser.add_argument("--name", default=None, help="Device name override")
    parser.add_argument("--vendor", default=None, choices=["amd", "nvidia", "apple", "intel", "other"])
    parser.add_argument("--arch", default="unknown")
    parser.add_argument("--vram-gib", type=float, default=32.0)
    parser.add_argument("--dram-spec-gbs", type=float, default=None)
    parser.add_argument("--dram-sust-gbs", type=float, default=None)
    parser.add_argument("--mall-cliff-mib", type=float, default=64.0)
    parser.add_argument("--primary-opcode", default="wmma_fp16")
    parser.add_argument("--sustained-tops", type=float, default=None)
    parser.add_argument("--peak-spec-tops", type=float, default=0.0)
    parser.add_argument("--graph-capture-safe", action="store_true", default=True)
    parser.add_argument("--no-graph-capture-safe", dest="graph_capture_safe", action="store_false")
    parser.add_argument("--launch-overhead-us", type=float, default=4.0)
    args = parser.parse_args(argv)

    args.workdir.mkdir(parents=True, exist_ok=True)
    detected = detect_gpu_summary(args.gpu_id)

    if args.ingest is not None:
        raw = json.loads(args.ingest.read_text(encoding="utf-8"))
        truth = build_silicon_truth(
            device_name=raw.get("device_name", detected["name"]),
            vendor=raw.get("vendor", detected["vendor"]),
            arch=raw.get("arch", detected["arch"]),
            vram_gib=float(raw["vram_gib"]),
            dram_spec_gbs=float(raw["dram_spec_gbs"]),
            dram_sust_gbs=float(raw["dram_sust_gbs"]),
            mall_cliff_mib=float(raw["mall_cliff_mib"]),
            primary_opcode=str(raw["primary_opcode"]),
            sustained_tops=float(raw["sustained_tops"]),
            peak_spec_tops=float(raw.get("peak_spec_tops", 0.0)),
            secondary_opcodes=raw.get("secondary_opcodes"),
            opcode_dtype_compat=raw.get("opcode_dtype_compat"),
            mall_peak_gbs=float(raw.get("mall_peak_gbs", 0.0)),
            d2d_gbs=float(raw.get("d2d_gbs", 0.0)),
            d2h_gbs=float(raw.get("d2h_gbs", 0.0)),
            h2d_gbs=float(raw.get("h2d_gbs", 0.0)),
            graph_capture_safe=bool(raw.get("graph_capture_safe", True)),
            graph_capture_notes=str(raw.get("graph_capture_notes", "")),
            launch_overhead_us=float(raw.get("launch_overhead_us", 4.0)),
            os_name=raw.get("os", detected["os"]),
            driver=raw.get("driver", detected["driver"]),
            sdk=raw.get("sdk", detected["sdk"]),
            probes_run=raw.get("probes_run"),
        )
    else:
        if args.dram_sust_gbs is None or args.sustained_tops is None:
            print(
                "[Phase 0] Refusing to invent silicon numbers! Provide measured post-soak "
                "--dram-sust-gbs and --sustained-tops (or --ingest <m1_m5_probes.json>).",
                file=sys.stderr,
            )
            return 2
        dram_spec = args.dram_spec_gbs
        truth = build_silicon_truth(
            device_name=args.name or detected["name"],
            vendor=args.vendor or detected["vendor"],
            arch=args.arch,
            vram_gib=args.vram_gib,
            dram_spec_gbs=dram_spec,
            dram_sust_gbs=args.dram_sust_gbs,
            mall_cliff_mib=args.mall_cliff_mib,
            primary_opcode=args.primary_opcode,
            sustained_tops=args.sustained_tops,
            peak_spec_tops=args.peak_spec_tops,
            graph_capture_safe=args.graph_capture_safe,
            launch_overhead_us=args.launch_overhead_us,
            os_name=detected["os"],
            driver=detected["driver"],
            sdk=detected["sdk"],
        )

    json_path = args.workdir / "silicon_truth.json"
    md_path = args.workdir / "SILICON_REPORT.md"
    json_path.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_silicon_report(truth), encoding="utf-8")

    print(f"[Phase 0 OK] Wrote {json_path} and {md_path}")
    print(f"  Sustained DRAM: {truth['memory']['dram_sust_gbs']} GB/s | MALL cliff: {truth['memory']['mall_cliff_mib']} MiB")
    print(f"  Verify Ridge (4.5 bpw): {truth['rooflines']['verify_ridge_by_bpw'].get('4.5')} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
