#!/usr/bin/env python3
"""promote_atomic.py — Certified Atomic Blue-Green Production Promoter & Rollback Engine.

Hard-refuses promotion unless `cert_summary.json` declares `CERTIFIED == True`, EVERY
mandatory gate (`E0, D0, Q1–Q4, P0`) is True, and every staged artifact's SHA-256 matches.
Before touching `--live-dir`, creates a timestamped rollback snapshot with SHA-256 manifest
and executable `rollback.ps1` / `rollback.sh` recovery scripts, then atomically swaps each
file via temp-file + `os.replace` and verifies post-copy SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


REQUIRED_GATES = (
    "E0_elf_zero_spills",
    "D0_zero_kld",
    "Q1_coding",
    "Q2_math",
    "Q3_tool_calling",
    "Q4_long_context",
    "P0_sustained_decode",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_cert_summary(cert: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if cert.get("CERTIFIED") is not True:
        errors.append(f"CERTIFIED is not True (got {cert.get('CERTIFIED')!r}).")

    gates = cert.get("gates", {})
    for g in REQUIRED_GATES:
        if gates.get(g) is not True:
            errors.append(f"Mandatory gate '{g}' is not True (got {gates.get(g)!r}).")

    metrics = cert.get("metrics", {})
    if int(metrics.get("elf_vgpr_spills", 1)) != 0:
        errors.append(f"elf_vgpr_spills must be 0 (got {metrics.get('elf_vgpr_spills')}).")
    if int(metrics.get("runs_confirmed", 0)) < 2:
        errors.append(f"runs_confirmed must be >= 2 (got {metrics.get('runs_confirmed')}).")

    artifacts = cert.get("artifacts", [])
    if not artifacts:
        errors.append("No artifacts listed in cert_summary.json.")
    for art in artifacts:
        src = Path(art["src_path"])
        if not src.exists():
            errors.append(f"Artifact source missing: {src}")
            continue
        actual = sha256_file(src)
        expected = str(art["sha256"]).lower()
        if actual.lower() != expected:
            errors.append(f"SHA-256 mismatch for {src}: expected {expected}, got {actual}")

    return errors


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.staging.{os.getpid()}.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def promote_certified(
    cert_path: Path,
    live_dir: Path,
    backup_root: Path,
    dry_run: bool = False,
) -> Dict[str, Any]:
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    errors = validate_cert_summary(cert)
    if errors:
        raise RuntimeError("Promotion refused:\n  - " + "\n  - ".join(errors))

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = backup_root / f"rollback_{ts}_{cert.get('candidate_id', 'cand')}"
    live_dir.mkdir(parents=True, exist_ok=True)

    backed_up: List[Dict[str, Any]] = []
    promoted: List[Dict[str, Any]] = []

    if not dry_run:
        backup_dir.mkdir(parents=True, exist_ok=True)

    for art in cert["artifacts"]:
        src = Path(art["src_path"])
        dest_name = str(art["dest_name"])
        dst = live_dir / dest_name
        expected_sha = str(art["sha256"]).lower()

        if dst.exists():
            prev_sha = sha256_file(dst)
            bkp_file = backup_dir / dest_name
            if not dry_run:
                bkp_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, bkp_file)
            backed_up.append(
                {
                    "dest_name": dest_name,
                    "live_path": str(dst),
                    "backup_path": str(bkp_file),
                    "existed": True,
                    "sha256": prev_sha,
                }
            )
        else:
            backed_up.append(
                {
                    "dest_name": dest_name,
                    "live_path": str(dst),
                    "backup_path": None,
                    "existed": False,
                    "sha256": None,
                }
            )

        if not dry_run:
            _atomic_copy(src, dst)
            post_sha = sha256_file(dst)
            if post_sha.lower() != expected_sha:
                raise RuntimeError(
                    f"Post-copy SHA-256 verification FAILED for {dst}! "
                    f"Run rollback from {backup_dir} immediately."
                )
        promoted.append(
            {
                "name": art["name"],
                "dest_name": dest_name,
                "live_path": str(dst),
                "sha256": expected_sha,
            }
        )

    manifest = {
        "schema_version": "1.0",
        "timestamp_utc": ts,
        "candidate_id": cert.get("candidate_id"),
        "cert_path": str(cert_path),
        "live_dir": str(live_dir),
        "backup_dir": str(backup_dir),
        "dry_run": dry_run,
        "backed_up": backed_up,
        "promoted": promoted,
    }

    if not dry_run:
        (backup_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Auto-generate 1-command rollback scripts
        ps1 = (
            f"# Auto-generated atomic rollback for {cert.get('candidate_id')}\n"
            f"python \"{Path(__file__).resolve()}\" --rollback \"{backup_dir}\"\n"
        )
        sh = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f"python3 \"{Path(__file__).resolve()}\" --rollback \"{backup_dir}\"\n"
        )
        (backup_dir / "rollback.ps1").write_text(ps1, encoding="utf-8")
        (backup_dir / "rollback.sh").write_text(sh, encoding="utf-8")

    return manifest


def rollback_from_backup(backup_dir: Path) -> Dict[str, Any]:
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Rollback manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    restored: List[str] = []
    removed: List[str] = []

    for item in manifest["backed_up"]:
        live_path = Path(item["live_path"])
        if item["existed"]:
            bkp_path = Path(item["backup_path"])
            if not bkp_path.exists():
                raise FileNotFoundError(f"Backup artifact missing: {bkp_path}")
            _atomic_copy(bkp_path, live_path)
            actual = sha256_file(live_path)
            if actual.lower() != str(item["sha256"]).lower():
                raise RuntimeError(f"Rollback SHA-256 mismatch restoring {live_path}!")
            restored.append(str(live_path))
        else:
            if live_path.exists():
                live_path.unlink()
                removed.append(str(live_path))

    return {
        "rolled_back_from": str(backup_dir),
        "restored_files": restored,
        "removed_new_files": removed,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Atomic blue-green production promoter & instant rollback."
    )
    parser.add_argument("--cert", type=Path, help="Path to cert_summary.json")
    parser.add_argument("--live-dir", type=Path, help="Production destination directory")
    parser.add_argument("--backup-dir", type=Path, help="Directory to store timestamped rollback bundles")
    parser.add_argument("--dry-run", action="store_true", help="Validate & plan without modifying files")
    parser.add_argument("--rollback", type=Path, default=None, help="Restore a previously created rollback bundle")
    args = parser.parse_args(argv)

    try:
        if args.rollback is not None:
            res = rollback_from_backup(args.rollback)
            print(
                f"[ROLLBACK OK] Restored {len(res['restored_files'])} files, "
                f"removed {len(res['removed_new_files'])} newly added files."
            )
            return 0

        if not args.cert or not args.live_dir or not args.backup_dir:
            parser.error("--cert, --live-dir, and --backup-dir are required unless --rollback is set.")

        manifest = promote_certified(
            cert_path=args.cert,
            live_dir=args.live_dir,
            backup_root=args.backup_dir,
            dry_run=args.dry_run,
        )
        mode = "DRY-RUN" if args.dry_run else "PROMOTED"
        print(
            f"[{mode} OK] Candidate '{manifest['candidate_id']}': "
            f"{len(manifest['promoted'])} artifacts verified -> {manifest['live_dir']}"
        )
        if not args.dry_run:
            print(f"  Rollback bundle: {manifest['backup_dir']}")
        return 0
    except Exception as exc:
        print(f"[PROMOTE FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
