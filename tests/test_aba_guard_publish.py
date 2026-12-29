"""Offline unit tests for Phase 1.0/4 additions: A/B/A gate, gpu_guard, and publish_audit."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "skills" / "inference-doctor-xray" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gpu_guard as gg  # noqa: E402
import hillclimb_gate as hg  # noqa: E402
import publish_audit as pa  # noqa: E402


class TestAbaGuardPublish(unittest.TestCase):
    def test_aba_interleaved_passes_when_beating_both_controls(self) -> None:
        res = hg.evaluate_aba_interleaved(
            ctrl_before=[100.0, 101.0, 99.5, 100.2, 99.8, 100.5],
            candidate=[108.0, 109.2, 107.5, 108.5, 109.0, 108.1],
            ctrl_after=[101.0, 100.8, 100.2, 101.2, 100.6, 100.4],
            secondary_before={"prefill_1k": 3400.0},
            secondary_cand={"prefill_1k": 3350.0},  # -1.47% <= 3% cap
        )
        self.assertTrue(res["passed"])
        self.assertGreater(res["gain_vs_stronger_ctrl_pct"], 5.0)

    def test_aba_interleaved_rejects_drift_few_samples_and_regression(self) -> None:
        # Only beats ctrl_before, fails ctrl_after (clock/thermal drift mirage!)
        drift = hg.evaluate_aba_interleaved(
            ctrl_before=[95.0, 95.1, 94.9, 95.2, 95.0, 94.8],
            candidate=[100.0, 100.1, 99.9, 100.2, 100.0, 99.8],
            ctrl_after=[101.0, 101.2, 100.8, 101.1, 100.9, 101.0],
        )
        self.assertFalse(drift["passed"])

        # Too few samples (< 6)
        few = hg.evaluate_aba_interleaved([100.0, 101.0], [110.0, 111.0], [100.0, 100.5])
        self.assertFalse(few["passed"])

        # Secondary regression > 3%
        reg = hg.evaluate_aba_interleaved(
            ctrl_before=[100.0] * 6,
            candidate=[110.0] * 6,
            ctrl_after=[100.0] * 6,
            secondary_before={"prefill_1k": 3400.0},
            secondary_cand={"prefill_1k": 3100.0},  # -8.8% regression!
        )
        self.assertFalse(reg["passed"])
        self.assertTrue(any("regressed" in e for e in reg["errors"]))

    def test_gpu_guard_lock_and_memory_headroom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lk = Path(tmp) / "gpu1.lock"
            ok1, _ = gg.acquire_lock(lk, owner="worker-a")
            self.assertTrue(ok1)
            ok2, info2 = gg.acquire_lock(lk, owner="worker-b")
            self.assertFalse(ok2)
            self.assertEqual(info2["owner"], "worker-a")
            self.assertTrue(gg.release_lock(lk))
            ok3, _ = gg.acquire_lock(lk, owner="worker-b")
            self.assertTrue(ok3)
            gg.release_lock(lk)

        low_ram = gg.evaluate_memory_headroom(free_ram_gib=0.9, free_vram_gib=8.0)
        self.assertFalse(low_ram["safe"])
        low_vram = gg.evaluate_memory_headroom(free_ram_gib=12.0, free_vram_gib=0.5)
        self.assertFalse(low_vram["safe"])
        ok_mem = gg.evaluate_memory_headroom(free_ram_gib=12.0, free_vram_gib=8.0)
        self.assertTrue(ok_mem["safe"])

    def test_publish_audit_secret_scan_and_launch_diff(self) -> None:
        sample = (
            "GITHUB_TOKEN=ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2\n"
            r"PATH=C:\Users\edwar\secrets\key.txt" + "\n"
            "CONTACT=owner@private-domain.org\n"
        )
        hits = pa.scan_text_for_leaks(sample)
        kinds = {h["kind"] for h in hits}
        self.assertIn("github_token", kinds)
        self.assertIn("windows_user_path", kinds)
        self.assertIn("email_address", kinds)

        clean = "Export to C:\\Users\\<username>\\models\\ or /home/<user>/models/\n"
        self.assertEqual(pa.scan_text_for_leaks(clean), [])

        same = pa.diff_launch_configs(
            {"model": "m.gguf", "args": ["-fa", "on"], "env": {"HIP_VISIBLE_DEVICES": "1"}},
            {"model": "m.gguf", "args": ["-fa", "on"], "env": {"HIP_VISIBLE_DEVICES": "1"}},
        )
        self.assertTrue(same["match"])

        drifted = pa.diff_launch_configs(
            {"model": "m.gguf", "args": ["-fa", "on", "-ub", "1024"], "env": {"A": "1"}},
            {"model": "m.gguf", "args": ["-fa", "on", "-ub", "512"], "env": {"A": "2"}},
        )
        self.assertFalse(drifted["match"])
        self.assertEqual(len(drifted["diffs"]), 2)

    def test_saturation_3x_vs_base_and_already_optimized_flag(self) -> None:
        # 2.02x vs unmodified base model with DRAM saturated -> MUST NOT STOP!
        too_early = hg.evaluate_saturation(
            [
                {
                    "wave_id": "w07",
                    "category": "speculation",
                    "decision": "KEEP",
                    "remaining_clear_paths": 0,
                    "metrics": {"dram_pin_pct": 95.0, "avg_speedup_vs_base_x": 2.02},
                }
            ]
        )
        self.assertFalse(too_early["should_stop"])
        self.assertFalse(too_early["target_3x_met"])

        # 3.50x vs base BUT 2 clear paths still open -> MUST NOT STOP!
        open_paths = hg.evaluate_saturation(
            [
                {
                    "wave_id": "w08",
                    "category": "kernel",
                    "decision": "KEEP",
                    "remaining_clear_paths": 2,
                    "metrics": {"dram_pin_pct": 95.0, "avg_speedup_vs_base_x": 3.50},
                }
            ]
        )
        self.assertFalse(open_paths["should_stop"])
        self.assertTrue(open_paths["target_3x_met"])

        # 3.50x vs base AND 0 clear paths AND DRAM saturated -> MAY GRADUATE!
        ready = hg.evaluate_saturation(
            [
                {
                    "wave_id": "w10",
                    "category": "kernel",
                    "decision": "KEEP",
                    "remaining_clear_paths": 0,
                    "metrics": {"dram_pin_pct": 95.0, "avg_speedup_vs_base_x": 3.50},
                }
            ]
        )
        self.assertTrue(ready["should_stop"])
        self.assertTrue(ready["target_3x_met"])

        # Already-optimized starting stack at 1.15x -> MUST NOT demand 3x on top!
        already_opt = hg.evaluate_saturation(
            [
                {
                    "wave_id": "w03",
                    "category": "cache",
                    "decision": "KEEP",
                    "baseline_already_optimized": True,
                    "remaining_clear_paths": 0,
                    "metrics": {"dram_pin_pct": 95.0, "avg_speedup_vs_base_x": 1.15},
                }
            ]
        )
        self.assertTrue(already_opt["should_stop"])
        self.assertTrue(already_opt["baseline_already_optimized"])

    def test_dynamic_target_three_tiers_and_ccs_bands(self) -> None:
        t_high = hg.compute_dynamic_target(35.0, 140.0, current_speed=70.0)  # R=4.0 -> 3.2x, CCS=50%
        self.assertEqual(t_high["tier"], "high_headroom")
        self.assertAlmostEqual(t_high["target_ratio_x"], 3.2, places=3)
        self.assertEqual(t_high["band"], "UNDER_OPTIMIZED")

        t_high_floor = hg.compute_dynamic_target(35.0, 112.0, current_speed=87.0)  # R=3.2 -> max(3.0,2.56)=3.0x
        self.assertAlmostEqual(t_high_floor["target_ratio_x"], 3.0, places=3)
        self.assertEqual(t_high_floor["band"], "CLIMBING")

        t_med = hg.compute_dynamic_target(35.0, 70.0, current_speed=63.0)  # R=2.0 -> 1.70x, CCS=90%
        self.assertEqual(t_med["tier"], "medium_headroom")
        self.assertAlmostEqual(t_med["target_ratio_x"], 1.7, places=3)
        self.assertEqual(t_med["band"], "SILICON_SATURATED")

        t_tight = hg.compute_dynamic_target(14.0, 16.52, current_speed=15.0)  # R=1.18 -> 1.062x
        self.assertEqual(t_tight["tier"], "tight_or_optimized")
        self.assertAlmostEqual(t_tight["target_ratio_x"], 1.062, places=3)

    def test_ccs_blocks_underoptimized_and_allows_silicon_saturated(self) -> None:
        under = hg.evaluate_saturation(
            [{"wave_id": "w05", "category": "kernel", "decision": "KEEP", "remaining_clear_paths": 0, "metrics": {"dram_pin_pct": 95.0, "ccs_pct": 60.0}}]
        )
        self.assertFalse(under["should_stop"])
        self.assertTrue(any("UNDER_OPTIMIZED" in r for r in under["reasons"]))

        sat = hg.evaluate_saturation(
            [{"wave_id": "w10", "category": "kernel", "decision": "KEEP", "remaining_clear_paths": 0, "metrics": {"dram_pin_pct": 92.0, "ccs_pct": 88.0}}]
        )
        self.assertTrue(sat["should_stop"])

    def test_circuit_breakers_diminishing_returns_and_plateau_pivot(self) -> None:
        # Breaker 1: 2 consecutive KEEP waves < +3% at CCS >= 75%
        b1 = hg.evaluate_saturation(
            [
                {"wave_id": "w08", "category": "kernel", "decision": "KEEP", "metrics": {"wave_gain_pct": 2.1, "ccs_pct": 78.0}},
                {"wave_id": "w09", "category": "cache", "decision": "KEEP", "metrics": {"wave_gain_pct": 1.4, "ccs_pct": 79.0}},
            ]
        )
        self.assertTrue(b1["should_stop"])
        self.assertEqual(b1["breaker_tripped"], "diminishing_returns_velocity")

        # Breaker 3: 4 consecutive waves < +5% cumulative gain while CCS < 85% -> pivot required!
        b3 = hg.evaluate_saturation(
            [
                {"wave_id": "w06", "category": "a", "decision": "KEEP", "metrics": {"wave_gain_pct": 1.0, "ccs_pct": 60.0}},
                {"wave_id": "w07", "category": "b", "decision": "KILL", "metrics": {"wave_gain_pct": 0.0, "ccs_pct": 60.0}},
                {"wave_id": "w08", "category": "c", "decision": "KEEP", "metrics": {"wave_gain_pct": 1.5, "ccs_pct": 62.0}},
                {"wave_id": "w09", "category": "d", "decision": "KILL", "metrics": {"wave_gain_pct": 0.0, "ccs_pct": 62.0}},
            ]
        )
        self.assertFalse(b3["should_stop"])
        self.assertTrue(b3["pivot_required"])
        self.assertEqual(b3["breaker_tripped"], "plateau_blind_council_pivot")


if __name__ == "__main__":
    unittest.main()
