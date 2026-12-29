#!/usr/bin/env python3
"""check_elf_spills.py — Zero-Spill GPU Kernel ELF / PTXAS Enforcer (Gate E0).

Parses AMDGPU HSACO/ELF notes (`llvm-readelf --notes`) and NVIDIA `ptxas`/`cuobjdump`
register reports across 100% of compiled production kernels. Fails with non-zero exit
if ANY kernel exhibits VGPR spills, SGPR spills, or scratch/private memory spills, and
emits occupancy cliff warnings (e.g. RDNA4 VGPR >= 96/120/168/200 or LDS > 32 KiB).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


RDNA4_VGPR_CLIFFS = (96, 120, 168, 200)
DEFAULT_LDS_WARN_BYTES = 32768


@dataclass
class KernelRegisterReport:
    name: str
    backend: str  # "amdgpu" or "cuda"
    vgpr_count: int = 0
    sgpr_count: int = 0
    vgpr_spill_count: int = 0
    sgpr_spill_count: int = 0
    private_segment_bytes: int = 0
    lds_bytes: int = 0
    warnings: List[str] = field(default_factory=list)

    @property
    def has_spill(self) -> bool:
        return (
            self.vgpr_spill_count > 0
            or self.sgpr_spill_count > 0
            or self.private_segment_bytes > 0
        )


def _apply_cliff_warnings(
    rep: KernelRegisterReport,
    lds_warn_bytes: int = DEFAULT_LDS_WARN_BYTES,
    vgpr_cliffs: Tuple[int, ...] = RDNA4_VGPR_CLIFFS,
) -> None:
    if rep.backend == "amdgpu":
        crossed = [c for c in vgpr_cliffs if rep.vgpr_count >= c]
        if crossed:
            top = crossed[-1]
            rep.warnings.append(
                f"VGPR occupancy cliff crossed: {rep.vgpr_count} >= {top} VGPRs"
            )
    if rep.lds_bytes > lds_warn_bytes:
        rep.warnings.append(
            f"LDS/shared memory exceeds {lds_warn_bytes} B ({rep.lds_bytes} B)"
        )


def parse_amdgpu_notes(
    text: str,
    lds_warn_bytes: int = DEFAULT_LDS_WARN_BYTES,
) -> List[KernelRegisterReport]:
    """Parse AMDGPU MsgPack/YAML metadata output from `llvm-readelf --notes`."""
    reports: List[KernelRegisterReport] = []
    current: Optional[KernelRegisterReport] = None

    # Matches lines like:
    #   .name:           my_kernel
    #   .vgpr_count:     64
    #   .sgpr_count:     48
    #   .vgpr_spill_count: 0
    #   .sgpr_spill_count: 0
    #   .private_segment_fixed_size: 0
    #   .group_segment_fixed_size: 16384
    kv_re = re.compile(r"^\s*-?\s*\.([a-zA-Z0-9_]+)\s*:\s*(.+?)\s*$")

    for raw_line in text.splitlines():
        m = kv_re.match(raw_line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip().strip("'\"")
        if key == "name":
            if current is not None:
                _apply_cliff_warnings(current, lds_warn_bytes=lds_warn_bytes)
                reports.append(current)
            current = KernelRegisterReport(name=val, backend="amdgpu")
            continue
        if current is None:
            continue
        try:
            ival = int(val, 0)
        except ValueError:
            continue
        if key == "vgpr_count":
            current.vgpr_count = ival
        elif key == "sgpr_count":
            current.sgpr_count = ival
        elif key == "vgpr_spill_count":
            current.vgpr_spill_count = ival
        elif key == "sgpr_spill_count":
            current.sgpr_spill_count = ival
        elif key == "private_segment_fixed_size":
            current.private_segment_bytes = ival
        elif key == "group_segment_fixed_size":
            current.lds_bytes = ival

    if current is not None:
        _apply_cliff_warnings(current, lds_warn_bytes=lds_warn_bytes)
        reports.append(current)

    return reports


def parse_ptxas_output(
    text: str,
    lds_warn_bytes: int = DEFAULT_LDS_WARN_BYTES,
) -> List[KernelRegisterReport]:
    """Parse NVIDIA `ptxas -v` / `nvcc --ptxas-options=-v` compiler diagnostics."""
    reports: List[KernelRegisterReport] = []
    current: Optional[KernelRegisterReport] = None

    func_re = re.compile(r"Compiling entry function '([^']+)'")
    spill_re = re.compile(
        r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
    )
    reg_re = re.compile(r"Used\s+(\d+)\s+registers")
    smem_re = re.compile(r"(\d+)\s+bytes\s+smem")

    for line in text.splitlines():
        fm = func_re.search(line)
        if fm:
            if current is not None:
                _apply_cliff_warnings(current, lds_warn_bytes=lds_warn_bytes)
                reports.append(current)
            current = KernelRegisterReport(name=fm.group(1), backend="cuda")
            continue
        if current is None:
            continue
        sm = spill_re.search(line)
        if sm:
            stack_b, store_b, load_b = int(sm.group(1)), int(sm.group(2)), int(sm.group(3))
            current.private_segment_bytes = max(current.private_segment_bytes, stack_b)
            if store_b > 0 or load_b > 0:
                current.vgpr_spill_count = max(current.vgpr_spill_count, store_b + load_b)
        rm = reg_re.search(line)
        if rm:
            current.vgpr_count = int(rm.group(1))
        shm = smem_re.search(line)
        if shm:
            current.lds_bytes = int(shm.group(1))

    if current is not None:
        _apply_cliff_warnings(current, lds_warn_bytes=lds_warn_bytes)
        reports.append(current)

    return reports


def evaluate_reports(
    reports: Iterable[KernelRegisterReport],
    allow_private_bytes: int = 0,
    kernel_filter: Optional[str] = None,
) -> Dict[str, object]:
    """Evaluate parsed kernel reports against Gate E0 (zero spills)."""
    all_reps = list(reports)
    if kernel_filter:
        pat = re.compile(kernel_filter)
        selected = [r for r in all_reps if pat.search(r.name)]
    else:
        selected = all_reps

    failing = []
    warnings = []
    total_vgpr_spills = 0
    total_sgpr_spills = 0
    total_private_bytes = 0

    for rep in selected:
        total_vgpr_spills += rep.vgpr_spill_count
        total_sgpr_spills += rep.sgpr_spill_count
        total_private_bytes += rep.private_segment_bytes

        spills_bad = (
            rep.vgpr_spill_count > 0
            or rep.sgpr_spill_count > 0
            or rep.private_segment_bytes > allow_private_bytes
        )
        if spills_bad:
            failing.append(asdict(rep))
        if rep.warnings:
            warnings.append({"kernel": rep.name, "warnings": rep.warnings})

    passed = len(selected) > 0 and len(failing) == 0
    return {
        "gate": "E0_elf_zero_spills",
        "passed": passed,
        "kernels_checked": len(selected),
        "kernels_total_in_binary": len(all_reps),
        "total_vgpr_spills": total_vgpr_spills,
        "total_sgpr_spills": total_sgpr_spills,
        "total_private_segment_bytes": total_private_bytes,
        "failing_kernels": failing,
        "occupancy_warnings": warnings,
        "kernels": [asdict(r) for r in selected],
    }


def run_readelf(hsaco_path: Path, readelf_bin: str) -> str:
    proc = subprocess.run(
        [readelf_bin, "--notes", str(hsaco_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{readelf_bin} --notes {hsaco_path} failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate E0: Verify zero VGPR/SGPR/private spills across GPU kernels."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--hsaco", type=Path, help="Path to AMDGPU .hsaco / .co / ELF binary")
    src.add_argument("--notes-file", type=Path, help="Pre-dumped `llvm-readelf --notes` text file")
    src.add_argument("--ptxas-file", type=Path, help="Pre-dumped CUDA `ptxas -v` log file")

    parser.add_argument("--readelf", default="llvm-readelf", help="llvm-readelf executable path")
    parser.add_argument("--filter", default=None, help="Optional regex filter on kernel names")
    parser.add_argument("--lds-warn-bytes", type=int, default=DEFAULT_LDS_WARN_BYTES)
    parser.add_argument(
        "--allow-private-bytes",
        type=int,
        default=0,
        help="Max allowed private_segment_fixed_size bytes (default: 0, strict).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    if args.hsaco is not None:
        if not args.hsaco.exists():
            print(f"[E0 FAIL] HSACO binary not found: {args.hsaco}", file=sys.stderr)
            return 2
        text = run_readelf(args.hsaco, args.readelf)
        reports = parse_amdgpu_notes(text, lds_warn_bytes=args.lds_warn_bytes)
    elif args.notes_file is not None:
        text = args.notes_file.read_text(encoding="utf-8", errors="replace")
        reports = parse_amdgpu_notes(text, lds_warn_bytes=args.lds_warn_bytes)
    else:
        text = args.ptxas_file.read_text(encoding="utf-8", errors="replace")
        reports = parse_ptxas_output(text, lds_warn_bytes=args.lds_warn_bytes)

    result = evaluate_reports(
        reports,
        allow_private_bytes=args.allow_private_bytes,
        kernel_filter=args.filter,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if result["passed"]:
        print(
            f"[E0 PASS] {result['kernels_checked']} kernels verified: "
            f"0 VGPR spills, 0 SGPR spills, 0 illegal private bytes."
        )
        for w in result["occupancy_warnings"]:
            print(f"  [WARN] {w['kernel']}: {'; '.join(w['warnings'])}")
        return 0

    if result["kernels_checked"] == 0:
        print("[E0 FAIL] 0 kernels parsed from input. Refusing silent pass.", file=sys.stderr)
        return 1

    print(
        f"[E0 FAIL] {len(result['failing_kernels'])}/{result['kernels_checked']} kernels have spills!",
        file=sys.stderr,
    )
    for fk in result["failing_kernels"]:
        print(
            f"  - {fk['name']}: vgpr_spill={fk['vgpr_spill_count']}, "
            f"sgpr_spill={fk['sgpr_spill_count']}, "
            f"private_bytes={fk['private_segment_bytes']}",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
