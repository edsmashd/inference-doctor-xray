"""Offline unit tests for Phase 0/1/2/3/4 gates (`hillclimb_gate.py`, `phase0_silicon_xray.py`, `eval_drafter_noleak.py`, `killtest_kernel_ab.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "skills" / "inference-doctor-xray" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_drafter_noleak as edn  # noqa: E402
import hillclimb_gate as hg  # noqa: E402
import killtest_kernel_ab as kka  # noqa: E402
import phase0_silicon_xray as p0  # noqa: E402


class TestGateStateMachine(unittest.TestCase):
    def test_verify_ridge_divisor_16_math(self) -> None:
        # b=4.5, P_sust=70 TOPS, BW_sust=576 GB/s -> 4.5 * 70000 / (16 * 576) = 34.1797
        ridge = p0.compute_verify_ridge(4.5, 70.0, 576.0)
        self.assertAlmostEqual(ridge, 34.1797, places=3)
        # Ensure we do NOT commit the 2x divisor-8 error (~68.36)
        self.assertLess(ridge, 40.0)

    def test_blocks_wave_without_phase0_and_phase1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp)
            ok, errs = hg.check_wave_authorization(wd, wave_id="w01", expected_hours=0.25)
            self.assertFalse(ok)
            self.assertTrue(any("silicon_truth.json" in e for e in errs))
            self.assertTrue(any("model_xray.json" in e for e in errs))

    def test_blocks_multihour_wave_without_killtest_then_passes_with_killtest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp)
            truth = p0.build_silicon_truth(
                device_name="R9700",
                vendor="amd",
                arch="gfx1201",
                vram_gib=32.0,
                dram_spec_gbs=640.0,
                dram_sust_gbs=576.0,
                mall_cliff_mib=64.0,
                primary_opcode="wmma_fp16",
                sustained_tops=70.0,
            )
            (wd / "silicon_truth.json").write_text(json.dumps(truth), encoding="utf-8")
            (wd / "model_xray.json").write_text(json.dumps({"schema_version": "1.0"}), encoding="utf-8")

            # Missing killtest for 4h wave -> BLOCKED
            ok, errs = hg.check_wave_authorization(wd, wave_id="w02", expected_hours=4.0, killtest_path=None)
            self.assertFalse(ok)
            self.assertTrue(any("kill-test" in e for e in errs))

            # Failing killtest -> BLOCKED
            kt_fail = wd / "kt_fail.json"
            kt_fail.write_text(json.dumps({"passed": False}), encoding="utf-8")
            ok_f, _ = hg.check_wave_authorization(wd, wave_id="w02", expected_hours=4.0, killtest_path=kt_fail)
            self.assertFalse(ok_f)

            # Passing killtest -> AUTHORIZED
            kt_ok = wd / "kt_ok.json"
            kt_ok.write_text(json.dumps({"passed": True}), encoding="utf-8")
            ok_p, errs_p = hg.check_wave_authorization(wd, wave_id="w02", expected_hours=4.0, killtest_path=kt_ok)
            self.assertTrue(ok_p)
            self.assertEqual(errs_p, [])

    def test_rejects_fake_accounting_kld_and_unconfirmed_stochastic(self) -> None:
        # 1. Blended tool-call + normal headline -> FAIL
        ok, errs = hg.validate_accounting(
            {"blended_tool_and_normal": True, "tool_call_tps": 380.0, "runs_confirmed": 2},
            lossless_required=True,
            kld=0.0,
            elf_vgpr_spills=0,
        )
        self.assertFalse(ok)
        self.assertTrue(any("blended" in e.lower() for e in errs))

        # 2. Lossless wave with non-zero KLD -> FAIL
        ok2, errs2 = hg.validate_accounting(
            {"normal_code_tps": 120.0, "normal_prose_tps": 110.0, "normal_reasoning_tps": 100.0, "runs_confirmed": 2},
            lossless_required=True,
            kld=0.002,
            elf_vgpr_spills=0,
        )
        self.assertFalse(ok2)
        self.assertTrue(any("kld" in e.lower() for e in errs2))

        # 3. Single-run stochastic T=1.0 claim -> FAIL
        ok3, errs3 = hg.validate_accounting(
            {"normal_code_tps": 120.0, "normal_prose_tps": 110.0, "normal_reasoning_tps": 100.0, "runs_confirmed": 1},
            lossless_required=True,
            kld=0.0,
            elf_vgpr_spills=0,
            stochastic_temp=1.0,
        )
        self.assertFalse(ok3)
        self.assertTrue(any("2 cold repeat" in e for e in errs3))

        # 4. Honest lossless confirmed metrics -> PASS
        ok4, errs4 = hg.validate_accounting(
            {
                "normal_code_tps": 113.9,
                "normal_prose_tps": 101.2,
                "normal_reasoning_tps": 94.0,
                "tool_call_tps": 361.4,
                "runs_confirmed": 2,
            },
            lossless_required=True,
            kld=0.0,
            elf_vgpr_spills=0,
        )
        self.assertTrue(ok4)
        self.assertEqual(errs4, [])

    def test_drafter_eval_rejects_pos_below_264_and_teacher_forcing(self) -> None:
        with self.assertRaises(ValueError):
            edn.evaluate_drafter_rollouts([{"anchor_pos": 128, "accepted_mask": [1, 1, 0]}])

        with self.assertRaises(ValueError):
            edn.evaluate_drafter_rollouts([{"anchor_pos": 300, "teacher_forced": True, "accepted_mask": [1, 1]}])

        res = edn.evaluate_drafter_rollouts(
            [
                {"anchor_pos": 264, "accepted_mask": [1, 1, 0, 1], "tv_distance": 0.12},
                {"anchor_pos": 512, "accepted_mask": [1, 0, 1, 0], "tv_distance": 0.18},
            ],
            step_time_ms=25.0,
        )
        self.assertTrue(res["passed"])
        # Coupled chain lengths: [2, 1] -> mean 1.5 -> E[C] = 2.5 tok/step -> 100.0 tok/s @ 25ms
        self.assertAlmostEqual(res["expected_commit_tokens"], 2.5, places=4)
        self.assertAlmostEqual(res["cost_calibrated_tps"], 100.0, places=2)

    def test_kernel_killtest_rejects_cache_resident_mirage(self) -> None:
        # MALL cliff = 64 MiB -> requires >= 256 MiB working set
        bad = kka.evaluate_kernel_killtest(
            {
                "wave_id": "w77",
                "kernel_name": "mmq_test",
                "working_set_mib": 32.0,
                "elf_vgpr_spills": 0,
                "max_abs_diff": 0.0,
                "baseline_median_ms": 10.0,
                "candidate_median_ms": 8.0,
            },
            mall_cliff_mib=64.0,
        )
        self.assertFalse(bad["passed"])
        self.assertTrue(any("mirage" in r for r in bad["reasons"]))

        good = kka.evaluate_kernel_killtest(
            {
                "wave_id": "w77",
                "kernel_name": "mmq_test",
                "working_set_mib": 512.0,
                "elf_vgpr_spills": 0,
                "max_abs_diff": 0.0,
                "baseline_median_ms": 10.0,
                "candidate_median_ms": 9.2,
            },
            mall_cliff_mib=64.0,
        )
        self.assertTrue(good["passed"])
        self.assertAlmostEqual(good["speedup_pct"], 8.0, places=2)

    def test_saturation_stop_triggers_on_3_orthogonal_kills_or_dram_wall(self) -> None:
        sat_kills = hg.evaluate_saturation(
            [
                {"wave_id": "w80", "category": "kernel", "decision": "KILL", "metrics": {"dram_pin_pct": 82.0}},
                {"wave_id": "w81", "category": "speculation", "decision": "KILL", "metrics": {"dram_pin_pct": 83.0}},
                {"wave_id": "w82", "category": "cache", "decision": "KILL", "metrics": {"dram_pin_pct": 83.0}},
            ],
            enforce_campaign_floor=False,
        )
        self.assertTrue(sat_kills["should_stop"])

        sat_dram = hg.evaluate_saturation(
            [{"wave_id": "w83", "category": "memory", "decision": "KEEP", "metrics": {"dram_pin_pct": 93.4}}],
            enforce_campaign_floor=False,
        )
        self.assertTrue(sat_dram["should_stop"])

        # Default strict floor blocks premature stop on 3 kills before 12 waves / 2.5 GPU hrs
        blocked_early = hg.evaluate_saturation(
            [
                {"wave_id": "w01", "category": "kernel", "decision": "KILL", "metrics": {"dram_pin_pct": 82.0, "wave_active_gpu_hours": 0.2}},
                {"wave_id": "w02", "category": "speculation", "decision": "KILL", "metrics": {"dram_pin_pct": 83.0, "wave_active_gpu_hours": 0.2}},
                {"wave_id": "w03", "category": "cache", "decision": "KILL", "metrics": {"dram_pin_pct": 83.0, "wave_active_gpu_hours": 0.2}},
            ]
        )
        self.assertFalse(blocked_early["should_stop"])
        self.assertTrue(blocked_early["pivot_required"])
        self.assertFalse(blocked_early["campaign_floor_met"])


if __name__ == "__main__":
    unittest.main()
