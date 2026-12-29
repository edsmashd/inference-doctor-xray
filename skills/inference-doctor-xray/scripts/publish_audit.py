#!/usr/bin/env python3
"""publish_audit.py — Clean-Build Launch Parity & Secret-Scrub Pre-Publish Gate.

Enforces two reproducible-publishing checks (adapted with credit from 0xSero's
`sybil-solutions/inference-optimisation-skill` `publishing.md`):
  1. `scan-secrets`: catches leaked API tokens, personal emails, and local home paths
     before pushing a recipe/benchmark bundle to GitHub or Hugging Face.
  2. `diff-launch`: mechanically diffs the exact benchmarked flags/env JSON against the
     shipped launch config JSON ("change nothing while you're there").

Pure Python 3.9+ stdlib only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv"}
TEXT_SUFFIXES = {
    ".md", ".txt", ".py", ".sh", ".ps1", ".bat", ".json", ".yaml", ".yml",
    ".toml", ".cfg", ".ini", ".hip", ".cu", ".cpp", ".h", ".c",
}

SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_or_api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\(?!<|Public|Default|username\b)[^\\\s\"'`]+", re.IGNORECASE)),
    ("unix_home_path", re.compile(r"(?<!\w)/(?:Users|home)/(?!<|username\b|user\b)[^/\s\"'`]+")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@(?!example\.com\b|users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]


def scan_text_for_leaks(
    text: str,
    allow_patterns: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Scan a text string for secrets, tokens, emails, or real local home paths."""
    allow_res = [re.compile(p) for p in (allow_patterns or [])]
    findings: List[Dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if any(ar.search(line) for ar in allow_res):
            continue
        for kind, pat in SECRET_PATTERNS:
            m = pat.search(line)
            if m:
                findings.append(
                    {
                        "line": lineno,
                        "kind": kind,
                        "match": m.group(0)[:60],
                    }
                )
    return findings


def scan_directory(
    root: Path,
    allow_patterns: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() not in TEXT_SUFFIXES and p.name not in ("LICENSE", "Dockerfile"):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for hit in scan_text_for_leaks(text, allow_patterns=allow_patterns):
            results.append({"file": str(p.relative_to(root)), **hit})
    return results


def diff_launch_configs(bench_cfg: Dict[str, Any], launch_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Mechanically compare benchmarked args/env against shipped launch args/env."""
    diffs: List[str] = []

    b_args = list(bench_cfg.get("args", []))
    l_args = list(launch_cfg.get("args", []))
    if b_args != l_args:
        diffs.append(f"args drift: benchmarked={b_args} != shipped={l_args}")

    b_env = dict(bench_cfg.get("env", {}))
    l_env = dict(launch_cfg.get("env", {}))
    all_keys = sorted(set(b_env.keys()) | set(l_env.keys()))
    for k in all_keys:
        bv, lv = b_env.get(k), l_env.get(k)
        if bv != lv:
            diffs.append(f"env drift '{k}': benchmarked={bv!r} != shipped={lv!r}")

    for meta_key in ("model", "quant", "ctx"):
        if meta_key in bench_cfg or meta_key in launch_cfg:
            if bench_cfg.get(meta_key) != launch_cfg.get(meta_key):
                diffs.append(
                    f"field drift '{meta_key}': benchmarked={bench_cfg.get(meta_key)!r} != shipped={launch_cfg.get(meta_key)!r}"
                )

    return {"match": len(diffs) == 0, "diffs": diffs}


def cmd_scan_secrets(args: argparse.Namespace) -> int:
    hits = scan_directory(args.root, allow_patterns=args.allow_pattern)
    if args.json:
        print(json.dumps({"clean": len(hits) == 0, "findings": hits}, indent=2))
    elif not hits:
        print(f"[PUBLISH AUDIT OK] No secrets, tokens, emails, or home paths found under {args.root}.")
    else:
        print(f"[PUBLISH AUDIT FAIL] {len(hits)} finding(s) under {args.root}:", file=sys.stderr)
        for h in hits:
            print(f"  {h['file']}:{h['line']} [{h['kind']}] {h['match']}", file=sys.stderr)
    return 0 if not hits else 1


def cmd_diff_launch(args: argparse.Namespace) -> int:
    b = json.loads(args.bench_config.read_text(encoding="utf-8"))
    l = json.loads(args.launch_config.read_text(encoding="utf-8"))
    res = diff_launch_configs(b, l)
    print(json.dumps(res, indent=2))
    return 0 if res["match"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Clean-build launch parity & secret-scrub pre-publish gate.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("scan-secrets", help="Scan a directory for leaked tokens, emails, or home paths")
    ps.add_argument("--root", type=Path, required=True)
    ps.add_argument("--allow-pattern", action="append", default=[], help="Regex to ignore matching lines")
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=cmd_scan_secrets)

    pd = sub.add_parser("diff-launch", help="Mechanically diff benchmarked vs shipped launch configs")
    pd.add_argument("--bench-config", type=Path, required=True)
    pd.add_argument("--launch-config", type=Path, required=True)
    pd.set_defaults(func=cmd_diff_launch)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
