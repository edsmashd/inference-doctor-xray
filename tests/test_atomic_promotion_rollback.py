"""Offline unit tests for atomic blue-green promotion & rollback (`promote_atomic.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "skills" / "inference-doctor-xray" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import promote_atomic as pa  # noqa: E402


def _make_cert(src_bin: Path, src_new: Path, *, certified: bool = True, spills: int = 0) -> dict:
    return {
        "schema_version": "1.0",
        "timestamp_utc": "2026-12-29T00:00:00Z",
        "candidate_id": "wave83-cert3",
        "CERTIFIED": certified,
        "gates": {
            "E0_elf_zero_spills": spills == 0,
            "D0_zero_kld": True,
            "Q1_coding": True,
            "Q2_math": True,
            "Q3_tool_calling": True,
            "Q4_long_context": True,
            "P0_sustained_decode": True,
        },
        "metrics": {
            "kld_max": 0.0,
            "elf_vgpr_spills": spills,
            "normal_geomean_tps": 106.5,
            "runs_confirmed": 2,
        },
        "artifacts": [
            {
                "name": "engine_binary",
                "src_path": str(src_bin),
                "dest_name": "ie_server.exe",
                "sha256": pa.sha256_file(src_bin),
            },
            {
                "name": "new_map",
                "src_path": str(src_new),
                "dest_name": "mg-map-32768.bin",
                "sha256": pa.sha256_file(src_new),
            },
        ],
    }


class TestAtomicPromotionRollback(unittest.TestCase):
    def test_refuses_uncertified_or_spilling_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            staging = root / "staging"
            live = root / "live"
            bkp = root / "backups"
            staging.mkdir()
            live.mkdir()
            (live / "ie_server.exe").write_bytes(b"OLD_PROD_BINARY")

            cand_bin = staging / "ie_server.exe"
            cand_map = staging / "mg-map.bin"
            cand_bin.write_bytes(b"NEW_CERT3_BINARY")
            cand_map.write_bytes(b"NEW_MAP_DATA")

            cert_path = staging / "cert_summary.json"
            cert_path.write_text(json.dumps(_make_cert(cand_bin, cand_map, certified=False)), encoding="utf-8")

            with self.assertRaises(RuntimeError):
                pa.promote_certified(cert_path, live, bkp)

            # Live binary untouched
            self.assertEqual((live / "ie_server.exe").read_bytes(), b"OLD_PROD_BINARY")
            self.assertFalse((live / "mg-map-32768.bin").exists())

    def test_promote_dry_run_real_promote_and_exact_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            staging = root / "staging"
            live = root / "live"
            bkp = root / "backups"
            staging.mkdir()
            live.mkdir()

            orig_bytes = b"ORIGINAL_LIVE_BINARY_V1"
            new_bytes = b"PROMOTED_WAVE83_BINARY_V2"
            new_map_bytes = b"CERT3_SHORTLIST_MAP"

            (live / "ie_server.exe").write_bytes(orig_bytes)
            cand_bin = staging / "ie_server.exe"
            cand_map = staging / "mg-map.bin"
            cand_bin.write_bytes(new_bytes)
            cand_map.write_bytes(new_map_bytes)

            cert_path = staging / "cert_summary.json"
            cert_path.write_text(json.dumps(_make_cert(cand_bin, cand_map, certified=True)), encoding="utf-8")

            # 1. Dry run leaves live dir completely unchanged
            dry_manifest = pa.promote_certified(cert_path, live, bkp, dry_run=True)
            self.assertTrue(dry_manifest["dry_run"])
            self.assertEqual((live / "ie_server.exe").read_bytes(), orig_bytes)
            self.assertFalse((live / "mg-map-32768.bin").exists())

            # 2. Real atomic promotion updates live & writes rollback bundle
            manifest = pa.promote_certified(cert_path, live, bkp, dry_run=False)
            backup_dir = Path(manifest["backup_dir"])
            self.assertEqual((live / "ie_server.exe").read_bytes(), new_bytes)
            self.assertEqual((live / "mg-map-32768.bin").read_bytes(), new_map_bytes)
            self.assertTrue((backup_dir / "manifest.json").exists())
            self.assertTrue((backup_dir / "rollback.ps1").exists())
            self.assertTrue((backup_dir / "rollback.sh").exists())

            # 3. Atomic rollback restores exact original binary AND deletes newly introduced map
            rb = pa.rollback_from_backup(backup_dir)
            self.assertEqual(len(rb["restored_files"]), 1)
            self.assertEqual(len(rb["removed_new_files"]), 1)
            self.assertEqual((live / "ie_server.exe").read_bytes(), orig_bytes)
            self.assertFalse((live / "mg-map-32768.bin").exists())


if __name__ == "__main__":
    unittest.main()
