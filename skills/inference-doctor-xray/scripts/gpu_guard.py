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

_WIN_PRIORITY_MAP = {
    0x00000040: "idle",
    0x00004000: "below_normal",
    0x00000020: "normal",
    0x00008000: "above_normal",
    0x00000080: "high",
    0x00000100: "realtime",
}
_WIN_PRIORITY_FLAG = {
    "idle": 0x00000040,
    "below_normal": 0x00004000,
    "normal": 0x00000020,
    "above_normal": 0x00008000,
    "high": 0x00000080,
    "realtime": 0x00000100,
}


def probe_process_priority() -> str:
    """Return normalized OS scheduling priority ('idle', 'below_normal', 'normal', 'above_normal', 'high', 'realtime')."""
    if platform.system() == "Windows":
        try:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.GetPriorityClass.argtypes = [ctypes.c_void_p]
            k32.GetPriorityClass.restype = ctypes.c_ulong
            cls = int(k32.GetPriorityClass(k32.GetCurrentProcess()))
            return _WIN_PRIORITY_MAP.get(cls, f"unknown_0x{cls:x}")
        except Exception:
            return "normal"
    try:
        niceness = int(os.nice(0))
        if niceness >= 10:
            return "idle"
        if niceness > 0:
            return "below_normal"
        if niceness == 0:
            return "normal"
        return "high"
    except Exception:
        return "normal"


def evaluate_process_priority(priority: str) -> Dict[str, Any]:
    """Validate that benchmark/serving processes are not starved at BelowNormal/Idle priority."""
    norm = str(priority or "").strip().lower()
    if norm in {"idle", "below_normal"}:
        return {
            "safe": False,
            "priority": norm,
            "violation": (
                f"Process priority is '{norm}': agent-shell-inherited BelowNormal/Idle priority "
                "causes 7-15% WDDM/launch latency drag. Elevate to 'normal' or 'high'!"
            ),
        }
    return {
        "safe": True,
        "priority": norm or "unknown",
        "violation": None,
    }


def set_process_priority(level: str = "high", pid: Optional[int] = None) -> Tuple[bool, str]:
    """Best-effort OS priority elevation for current process or target PID (gracefully falls back to 'normal')."""
    target = str(level or "high").strip().lower()
    if target not in {"high", "normal", "above_normal"}:
        target = "normal"

    if platform.system() == "Windows":
        k32 = ctypes.windll.kernel32
        PROCESS_SET_INFORMATION = 0x0200
        handle = None
        close_handle = False
        try:
            if pid is None:
                k32.GetCurrentProcess.restype = ctypes.c_void_p
                handle = k32.GetCurrentProcess()
            else:
                k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
                k32.OpenProcess.restype = ctypes.c_void_p
                handle = k32.OpenProcess(PROCESS_SET_INFORMATION, 0, int(pid))
                close_handle = bool(handle)
            if not handle:
                return False, "open_process_failed"
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            k32.SetPriorityClass.restype = ctypes.c_int
            if k32.SetPriorityClass(handle, _WIN_PRIORITY_FLAG[target]):
                return True, target
            if target != "normal" and k32.SetPriorityClass(handle, _WIN_PRIORITY_FLAG["normal"]):
                return True, "normal"
            return False, "set_priority_failed"
        finally:
            if close_handle and handle:
                k32.CloseHandle.argtypes = [ctypes.c_void_p]
                k32.CloseHandle(handle)
    else:
        try:
            cur = int(os.nice(0))
            if target == "high" and cur > -5:
                os.nice(-5 - cur)
                return True, "high"
            if target == "normal" and cur > 0:
                os.nice(-cur)
                return True, "normal"
            return True, probe_process_priority()
        except PermissionError:
            return False, probe_process_priority()
        except Exception:
            return False, probe_process_priority()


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
    prio_mode = str(getattr(args, "priority", "high") or "high").lower()
    cur_prio = probe_process_priority()
    if prio_mode != "inherit" and cur_prio in {"idle", "below_normal"}:
        print(
            f"[PRIORITY WARN] Caller shell is '{cur_prio}'; launching child at '{prio_mode}' to avoid 7-15% latency drag.",
            file=sys.stderr,
        )
    ok, info = acquire_lock(args.lock_file, owner=args.owner)
    if not ok:
        print(f"[LOCK BUSY] Refusing concurrent GPU run. Held by: {json.dumps(info)}", file=sys.stderr)
        return 1
    try:
        kwargs: Dict[str, Any] = {"check": False}
        if prio_mode != "inherit":
            if platform.system() == "Windows":
                kwargs["creationflags"] = _WIN_PRIORITY_FLAG.get(prio_mode, _WIN_PRIORITY_FLAG["normal"])
            else:
                def _posix_prio() -> None:
                    set_process_priority(prio_mode)
                kwargs["preexec_fn"] = _posix_prio
        proc = subprocess.run(cmd, **kwargs)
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


def cmd_check_env(args: argparse.Namespace) -> int:
    free_ram = args.free_ram_gib if args.free_ram_gib is not None else probe_host_free_ram_gib()
    free_vram = args.free_vram_gib if args.free_vram_gib is not None else probe_free_vram_gib(args.gpu_id)
    mem = evaluate_memory_headroom(
        free_ram_gib=free_ram,
        free_vram_gib=free_vram,
        min_free_ram_gib=args.min_free_ram_gib,
        min_free_vram_gib=args.min_free_vram_gib,
    )
    prio_val = args.priority if args.priority is not None else probe_process_priority()
    prio = evaluate_process_priority(prio_val)
    violations = list(mem["violations"])
    if prio["violation"]:
        violations.append(prio["violation"])
    out = {
        "safe": mem["safe"] and prio["safe"],
        "memory": mem,
        "process_priority": prio,
        "violations": violations,
    }
    print(json.dumps(out, indent=2))
    return 0 if out["safe"] else 1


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

    p_run = sub.add_parser("run", help="Run a command under exclusive GPU lock with elevated OS priority")
    p_run.add_argument("--lock-file", type=Path, required=True)
    p_run.add_argument("--owner", default="hillclimb")
    p_run.add_argument("--priority", choices=["high", "normal", "inherit"], default="high")
    p_run.add_argument("command", nargs=argparse.REMAINDER)
    p_run.set_defaults(func=cmd_run)

    p_mem = sub.add_parser("check-mem", help="Verify host RAM & GPU VRAM headroom before running")
    p_mem.add_argument("--gpu-id", type=int, default=0)
    p_mem.add_argument("--min-free-ram-gib", type=float, default=DEFAULT_MIN_FREE_RAM_GIB)
    p_mem.add_argument("--min-free-vram-gib", type=float, default=DEFAULT_MIN_FREE_VRAM_GIB)
    p_mem.add_argument("--free-ram-gib", type=float, default=None)
    p_mem.add_argument("--free-vram-gib", type=float, default=None)
    p_mem.set_defaults(func=cmd_check_mem)

    p_env = sub.add_parser("check-env", help="Verify RAM, VRAM, AND OS process priority (no BelowNormal/Idle drag)")
    p_env.add_argument("--gpu-id", type=int, default=0)
    p_env.add_argument("--min-free-ram-gib", type=float, default=DEFAULT_MIN_FREE_RAM_GIB)
    p_env.add_argument("--min-free-vram-gib", type=float, default=DEFAULT_MIN_FREE_VRAM_GIB)
    p_env.add_argument("--free-ram-gib", type=float, default=None)
    p_env.add_argument("--free-vram-gib", type=float, default=None)
    p_env.add_argument("--priority", default=None)
    p_env.set_defaults(func=cmd_check_env)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
