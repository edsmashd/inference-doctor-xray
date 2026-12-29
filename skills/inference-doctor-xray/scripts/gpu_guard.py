#!/usr/bin/env python3
"""gpu_guard.py — Serialized GPU Lock Queue & Host RAM/VRAM Headroom Watchdog.

Prevents concurrent GPU benchmark corruption and host/VRAM OOM crashes during
autonomous multi-turn hill-climbing (adapted with credit from 0xSero's
`sybil-solutions/inference-optimisation-skill` `queue.sh` & `mem.sh`).

Pure Python 3.9+ stdlib only (works on Windows and Linux).
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MIN_FREE_VRAM_GIB = 1.5
DEFAULT_MIN_FREE_RAM_GIB = 2.0


def evaluate_memory_headroom(
    free_ram_gib: Optional[float],
    free_vram_gib: Optional[float],
    min_free_ram_gib: float = DEFAULT_MIN_FREE_RAM_GIB,
    min_free_vram_gib: float = DEFAULT_MIN_FREE_VRAM_GIB,
) -> Dict[str, Any]:
    """Pure headroom evaluator checking RAM and VRAM floors before a GPU job."""
    violations: List[str] = []
    if free_ram_gib is not None and free_ram_gib < min_free_ram_gib:
        violations.append(
            f"Host RAM headroom too low: {free_ram_gib:.2f} GiB free < {min_free_ram_gib:.2f} GiB required."
        )
    if free_vram_gib is not None and free_vram_gib < min_free_vram_gib:
        violations.append(
            f"GPU VRAM headroom too low: {free_vram_gib:.2f} GiB free < {min_free_vram_gib:.2f} GiB required."
        )
    return {
        "safe": len(violations) == 0,
        "free_ram_gib": round(free_ram_gib, 3) if free_ram_gib is not None else None,
        "min_free_ram_gib": min_free_ram_gib,
        "free_vram_gib": round(free_vram_gib, 3) if free_vram_gib is not None else None,
        "min_free_vram_gib": min_free_vram_gib,
        "violations": violations,
    }


def probe_host_free_ram_gib() -> Optional[float]:
    """Best-effort stdlib free host RAM probe across Windows and Linux."""
    if platform.system() == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return float(stat.ullAvailPhys) / (1024**3)
        return None

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = float(line.split()[1])
                return kb / (1024**2)
    return None


def probe_free_vram_gib(gpu_id: int = 0) -> Optional[float]:
    """Best-effort free VRAM probe via nvidia-smi when available."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu_id)],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            mb = float(proc.stdout.strip().splitlines()[0].strip())
            return mb / 1024.0
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return None


def acquire_lock(lock_path: Path, owner: str = "hillclimb") -> Tuple[bool, Dict[str, Any]]:
    """Atomically create a GPU lock file using O_CREAT | O_EXCL."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "owner": owner,
        "pid": os.getpid(),
        "acquired_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2) + "\n")
        return True, payload
    except FileExistsError:
        try:
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {"raw": "unreadable lock"}
        return False, existing


def release_lock(lock_path: Path) -> bool:
    if lock_path.exists():
        lock_path.unlink()
        return True
    return False


def cmd_acquire(args: argparse.Namespace) -> int:
    ok, info = acquire_lock(args.lock_file, owner=args.owner)
    if ok:
        print(f"[LOCK ACQUIRED] {args.lock_file} (owner={info['owner']}, pid={info['pid']})")
        return 0
    print(f"[LOCK BUSY] {args.lock_file} already held: {json.dumps(info)}", file=sys.stderr)
    return 1


def cmd_release(args: argparse.Namespace) -> int:
    if release_lock(args.lock_file):
        print(f"[LOCK RELEASED] {args.lock_file}")
    else:
        print(f"[LOCK ABSENT] {args.lock_file}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    if not args.lock_file.exists():
        print(json.dumps({"locked": False, "lock_file": str(args.lock_file)}, indent=2))
        return 0
    try:
        info = json.loads(args.lock_file.read_text(encoding="utf-8"))
    except Exception:
        info = {"raw": "unreadable lock"}
    print(json.dumps({"locked": True, "lock_file": str(args.lock_file), "holder": info}, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("[RUN FAIL] No command provided after '--'.", file=sys.stderr)
        return 2
    ok, info = acquire_lock(args.lock_file, owner=args.owner)
    if not ok:
        print(f"[LOCK BUSY] Refusing concurrent GPU run. Held by: {json.dumps(info)}", file=sys.stderr)
        return 1
    try:
        proc = subprocess.run(cmd, check=False)
        return int(proc.returncode)
    finally:
        release_lock(args.lock_file)


def cmd_check_mem(args: argparse.Namespace) -> int:
    free_ram = args.free_ram_gib if args.free_ram_gib is not None else probe_host_free_ram_gib()
    free_vram = args.free_vram_gib if args.free_vram_gib is not None else probe_free_vram_gib(args.gpu_id)
    res = evaluate_memory_headroom(
        free_ram_gib=free_ram,
        free_vram_gib=free_vram,
        min_free_ram_gib=args.min_free_ram_gib,
        min_free_vram_gib=args.min_free_vram_gib,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["safe"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Serialized GPU lock queue & RAM/VRAM headroom guard.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_acq = sub.add_parser("acquire", help="Acquire atomic GPU lockfile")
    p_acq.add_argument("--lock-file", type=Path, required=True)
    p_acq.add_argument("--owner", default="hillclimb")
    p_acq.set_defaults(func=cmd_acquire)

    p_rel = sub.add_parser("release", help="Release GPU lockfile")
    p_rel.add_argument("--lock-file", type=Path, required=True)
    p_rel.set_defaults(func=cmd_release)

    p_st = sub.add_parser("status", help="Inspect GPU lockfile state")
    p_st.add_argument("--lock-file", type=Path, required=True)
    p_st.set_defaults(func=cmd_status)

    p_run = sub.add_parser("run", help="Run a command under exclusive GPU lock")
    p_run.add_argument("--lock-file", type=Path, required=True)
    p_run.add_argument("--owner", default="hillclimb")
    p_run.add_argument("command", nargs=argparse.REMAINDER)
    p_run.set_defaults(func=cmd_run)

    p_mem = sub.add_parser("check-mem", help="Verify host RAM & GPU VRAM headroom before running")
    p_mem.add_argument("--gpu-id", type=int, default=0)
    p_mem.add_argument("--min-free-ram-gib", type=float, default=DEFAULT_MIN_FREE_RAM_GIB)
    p_mem.add_argument("--min-free-vram-gib", type=float, default=DEFAULT_MIN_FREE_VRAM_GIB)
    p_mem.add_argument("--free-ram-gib", type=float, default=None)
    p_mem.add_argument("--free-vram-gib", type=float, default=None)
    p_mem.set_defaults(func=cmd_check_mem)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
