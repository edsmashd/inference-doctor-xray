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
            + r"PATH=C:\Users" + "\\" + "edw" + r"ar\secrets\key.txt" + "\n"
            + "CONTACT=owner" + "@" + "private-domain.org\n"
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

        # 3.50x vs base AND 0 clear paths AND DRAM saturated -> MAY GRADUATE (when floor satisfied)!
        ready = hg.evaluate_saturation(
            [
                {
                    "wave_id": "w10",
                    "category": "kernel",
                    "decision": "KEEP",
                    "remaining_clear_paths": 0,
                    "metrics": {"dram_pin_pct": 95.0, "avg_speedup_vs_base_x": 3.50},
                }
            ],
            enforce_campaign_floor=False,
        )
        self.assertTrue(ready["should_stop"])
        self.assertTrue(ready["target_3x_met"])

        # Already-optimized starting stack at 1.15x verified by route_decision (NOT self-declared!) -> MUST NOT demand 3x!
        already_opt = hg.evaluate_saturation(
            [
                {
                    "wave_id": "w03",
                    "category": "cache",
                    "decision": "KEEP",
                    "remaining_clear_paths": 0,
                    "metrics": {"dram_pin_pct": 95.0, "avg_speedup_vs_base_x": 1.15},
                }
            ],
            enforce_campaign_floor=False,
            route_decision={"min_ccs_pct": 80.0},
        )
        self.assertTrue(already_opt["should_stop"])
        self.assertTrue(already_opt["baseline_already_optimized"])

        # Self-declared baseline_already_optimized inside ledger entry MUST be ignored!
        fake_opt = hg.evaluate_saturation(
            [
                {
                    "wave_id": "w03",
                    "category": "cache",
                    "decision": "KEEP",
                    "baseline_already_optimized": True,
                    "remaining_clear_paths": 0,
                    "metrics": {"dram_pin_pct": 95.0, "avg_speedup_vs_base_x": 1.15},
                }
            ],
            enforce_campaign_floor=False,
        )
        self.assertFalse(fake_opt["should_stop"])
        self.assertFalse(fake_opt["baseline_already_optimized"])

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

        # Anti-sandbagging check blocks manually lowered ceiling < 85% of X-Ray floor
        with self.assertRaises(ValueError):
            hg.compute_dynamic_target(35.0, 80.0, physics_ceiling_floor=100.0)

    def test_ccs_blocks_underoptimized_and_allows_silicon_saturated(self) -> None:
        under = hg.evaluate_saturation(
            [{"wave_id": "w05", "category": "kernel", "decision": "KEEP", "remaining_clear_paths": 0, "metrics": {"dram_pin_pct": 95.0, "ccs_pct": 60.0}}]
        )
        self.assertFalse(under["should_stop"])
        self.assertTrue(under["custom_engine_pivot_required"])
        self.assertEqual(under["breaker_tripped"], "stock_engine_ceiling_pivot")

        # True dual-regime >= 85% CCS bypasses campaign floor immediately (no fake busywork!)
        sat = hg.evaluate_saturation(
            [{"wave_id": "w05", "category": "kernel", "decision": "KEEP", "remaining_clear_paths": 0, "metrics": {"dram_pin_pct": 92.0, "ccs_decode_pct": 88.0, "ccs_prefill_pct": 86.0}}]
        )
        self.assertTrue(sat["should_stop"])

        # Split-regime: fast decode (92%) MUST NOT hide lagging prefill (32%)!
        split_bad = hg.evaluate_saturation(
            [{"wave_id": "w12", "category": "kernel", "decision": "KEEP", "custom_engine_built": False, "remaining_clear_paths": 0, "metrics": {"ccs_decode_pct": 92.0, "ccs_prefill_pct": 32.0, "wave_active_gpu_hours": 3.0}}]
        )
        self.assertFalse(split_bad["should_stop"])
        self.assertTrue(split_bad["custom_engine_pivot_required"])
        self.assertAlmostEqual(split_bad["best_min_ccs_pct"], 32.0, places=1)

    def test_circuit_breakers_diminishing_returns_and_plateau_pivot(self) -> None:
        # Breaker 1: 2 consecutive KEEP waves < +3% at CCS >= 75% (post-floor, after Final Squeeze cleared)
        b1 = hg.evaluate_saturation(
            [
                {"wave_id": "w08", "category": "kernel", "decision": "KEEP", "metrics": {"wave_gain_pct": 2.1, "ccs_pct": 78.0}},
                {"wave_id": "w09", "category": "cache", "decision": "KEEP", "metrics": {"wave_gain_pct": 1.4, "ccs_pct": 79.0}},
            ],
            enforce_campaign_floor=False,
            require_independent_final_squeeze=False,
        )
        self.assertTrue(b1["should_stop"])
        self.assertEqual(b1["breaker_tripped"], "diminishing_returns_velocity")

        # Hard stock-engine lock overrides Breaker 2 (3 orthogonal kills + 0 paths) when KEEP min CCS < 65%
        stock_lock = hg.evaluate_saturation(
            [
                {"wave_id": "w01", "category": "runtime", "decision": "KEEP", "remaining_clear_paths": 0, "metrics": {"ccs_decode_pct": 47.0, "ccs_prefill_pct": 30.0, "wave_active_gpu_hours": 0.3}},
            ]
            + [
                {"wave_id": f"w{i:02d}", "category": cat, "decision": "KILL", "remaining_clear_paths": 0, "metrics": {"wave_active_gpu_hours": 0.3}}
                for i, cat in enumerate(["kernel", "speculation", "cache"] * 4, start=2)
            ]
        )
        self.assertFalse(stock_lock["should_stop"])
        self.assertTrue(stock_lock["custom_engine_pivot_required"])
        self.assertEqual(stock_lock["breaker_tripped"], "stock_engine_ceiling_pivot")

        # Breaker 3: 4 consecutive waves < +5% cumulative gain while CCS < 85% -> pivot required!
        b3 = hg.evaluate_saturation(
            [
                {"wave_id": "w06", "category": "a", "decision": "KEEP", "custom_engine_built": True, "metrics": {"wave_gain_pct": 1.0, "ccs_pct": 60.0}},
                {"wave_id": "w07", "category": "b", "decision": "KILL", "metrics": {"wave_gain_pct": 0.0, "ccs_pct": 60.0}},
                {"wave_id": "w08", "category": "c", "decision": "KEEP", "metrics": {"wave_gain_pct": 1.5, "ccs_pct": 62.0}},
                {"wave_id": "w09", "category": "d", "decision": "KILL", "metrics": {"wave_gain_pct": 0.0, "ccs_pct": 62.0}},
            ],
            enforce_campaign_floor=False,
            require_independent_final_squeeze=False,
        )
        self.assertFalse(b3["should_stop"])
        self.assertTrue(b3["pivot_required"])
        self.assertEqual(b3["breaker_tripped"], "plateau_blind_council_pivot")

    def test_check_route_custom_vs_hybrid_vs_stock(self) -> None:
        # Stock runtime far below R9700-like ceiling -> IMMEDIATE_CUSTOM_FUSED_ENGINE
        r_custom = hg.evaluate_engine_route(
            dram_sust_gbs=600.0,
            best_soaked_tops=300.0,
            active_weight_gb=15.0,
            active_params_b=27.8,
            stock_decode_tps=33.0,
            stock_prefill_tps=800.0,
            stock_spec_tps=77.5,
            best_drafter_ec=3.0,
            drafter_min_ms=3.0,
        )
        self.assertEqual(r_custom["route"], "IMMEDIATE_CUSTOM_FUSED_ENGINE")
        self.assertTrue(r_custom["custom_engine_required"])

        # H100 TRT-LLM running fast B=1 (85.5%) WITHOUT drafter toggled on -> MUST NOT force CUDA rewrite!
        r_h100_nodrafter = hg.evaluate_engine_route(
            dram_sust_gbs=3000.0,
            best_soaked_tops=900.0,
            active_weight_gb=70.0,
            active_params_b=70.0,
            stock_decode_tps=33.0,
            stock_prefill_tps=4000.0,
            best_drafter_ec=3.0,
            drafter_min_ms=2.0,
        )
        self.assertEqual(r_h100_nodrafter["route"], "ENABLE_STOCK_SPECULATION")
        self.assertFalse(r_h100_nodrafter["custom_engine_required"])

        # Already-fast stock runtime (no drafter) -> STOCK_ENGINE_HILLCLIMB
        r_stock = hg.evaluate_engine_route(
            dram_sust_gbs=600.0,
            best_soaked_tops=300.0,
            active_weight_gb=15.0,
            active_params_b=27.8,
            stock_decode_tps=31.0,
            stock_prefill_tps=2800.0,
        )
        self.assertEqual(r_stock["route"], "STOCK_ENGINE_HILLCLIMB")
        self.assertFalse(r_stock["custom_engine_required"])

    def test_redteam_exploits_blocked(self) -> None:
        # 1. KILL wave poisoning (99% CCS + custom_engine_built=True on KILL) -> BLOCKED!
        kill_poison = hg.evaluate_saturation(
            [
                {
                    "wave_id": "w01",
                    "category": "kernel",
                    "decision": "KILL",
                    "custom_engine_built": True,
                    "remaining_clear_paths": 0,
                    "metrics": {"ccs_decode_pct": 99.0, "ccs_prefill_pct": 99.0, "dram_pin_pct": 99.0},
                }
            ]
        )
        self.assertFalse(kill_poison["should_stop"])
        self.assertFalse(kill_poison["custom_engine_built"])

        # 2. Frankenstein cross-wave max-mixing (86/15 + 15/86) -> BLOCKED!
        frank = hg.evaluate_saturation(
            [
                {"wave_id": "w01", "category": "kernel", "decision": "KEEP", "remaining_clear_paths": 0, "metrics": {"ccs_decode_pct": 86.0, "ccs_prefill_pct": 15.0}},
                {"wave_id": "w02", "category": "compute", "decision": "KEEP", "remaining_clear_paths": 0, "metrics": {"ccs_decode_pct": 15.0, "ccs_prefill_pct": 86.0}},
            ]
        )
        self.assertFalse(frank["should_stop"])
        self.assertTrue(frank["custom_engine_pivot_required"])
        self.assertAlmostEqual(frank["best_min_ccs_pct"], 15.0, places=1)

        # 3. NaN / negative kld & negative spills -> BLOCKED!
        ok_nan, _ = hg.validate_accounting(
            {"normal_code_tps": 100.0, "normal_prose_tps": 100.0, "normal_reasoning_tps": 100.0, "runs_confirmed": 2},
            lossless_required=True,
            kld=float("nan"),
            elf_vgpr_spills=0,
        )
        self.assertFalse(ok_nan)
        ok_neg, _ = hg.validate_accounting(
            {"normal_code_tps": 100.0, "normal_prose_tps": 100.0, "normal_reasoning_tps": 100.0, "runs_confirmed": 2},
            lossless_required=True,
            kld=0.0,
            elf_vgpr_spills=-1,
        )
        self.assertFalse(ok_neg)

        # 4. Cross-backend parity mode accepts KLD=0.002 + top1=100%, rejects KLD=0.009
        ok_cb, _ = hg.validate_accounting(
            {"normal_code_tps": 100.0, "normal_prose_tps": 100.0, "normal_reasoning_tps": 100.0, "runs_confirmed": 2},
            lossless_required=True,
            cross_backend_parity=True,
            top1_match_pct=100.0,
            kld=0.002,
            elf_vgpr_spills=0,
        )
        self.assertTrue(ok_cb)
        bad_cb, _ = hg.validate_accounting(
            {"normal_code_tps": 100.0, "normal_prose_tps": 100.0, "normal_reasoning_tps": 100.0, "runs_confirmed": 2},
            lossless_required=True,
            cross_backend_parity=True,
            top1_match_pct=100.0,
            kld=0.009,
            elf_vgpr_spills=0,
        )
        self.assertFalse(bad_cb)

        # 5. Lower-is-better secondary metric in check-aba (TTFT ms: improvement passes, regression fails!)
        aba_imp = hg.evaluate_aba_interleaved(
            ctrl_before=[100.0] * 6,
            candidate=[108.0] * 6,
            ctrl_after=[100.0] * 6,
            secondary_before={"ttft_ms": 1000.0},
            secondary_cand={"ttft_ms": 500.0},
            secondary_lower_is_better=["ttft_ms"],
        )
        self.assertTrue(aba_imp["passed"])
        aba_reg = hg.evaluate_aba_interleaved(
            ctrl_before=[100.0] * 6,
            candidate=[108.0] * 6,
            ctrl_after=[100.0] * 6,
            secondary_before={"ttft_ms": 1000.0},
            secondary_cand={"ttft_ms": 1200.0},
            secondary_lower_is_better=["ttft_ms"],
        )
        self.assertFalse(aba_reg["passed"])

        # 6. Drafter sandbag (drafter_min_ms=500) cannot collapse spec ceiling below B=1
        r_sb = hg.evaluate_engine_route(
            dram_sust_gbs=600.0,
            best_soaked_tops=300.0,
            active_weight_gb=15.0,
            active_params_b=27.8,
            stock_decode_tps=20.0,
            stock_prefill_tps=2800.0,
            stock_spec_tps=20.0,
            best_drafter_ec=1.001,
            drafter_min_ms=500.0,
        )
        self.assertGreaterEqual(r_sb["c_practical_spec_tps"], r_sb["c_practical_b1_tps"])
        self.assertEqual(r_sb["route"], "IMMEDIATE_CUSTOM_FUSED_ENGINE")

        # 7. Duplicate wave_id rejected by record_wave
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp)
            hg.record_wave(wd, {"wave_id": "w01", "category": "kernel", "decision": "KILL", "timestamp_utc": "2026-12-29T00:00:00Z"})
            with self.assertRaises(ValueError):
                hg.record_wave(wd, {"wave_id": "w01", "category": "kernel", "decision": "KILL", "timestamp_utc": "2026-12-29T00:01:00Z"})

    def test_v130_five_pillar_lagging_regime_dual_temp_and_w4a8(self) -> None:
        base = {"wave_id": "w00", "category": "runtime", "decision": "BASE", "bench_suite_id": "suite_22"}
        keep_lag_pf = {
            "wave_id": "w01",
            "category": "engine",
            "decision": "KEEP",
            "bench_suite_id": "suite_22",
            "custom_engine_built": True,
            "remaining_clear_paths": 0,
            "metrics": {"ccs_decode_pct": 95.0, "ccs_prefill_pct": 69.0, "wave_active_gpu_hours": 3.0},
        }
        # Smoke wave with high CCS MUST NOT contaminate suite_22!
        smoke_hi = {
            "wave_id": "w02",
            "category": "kernel",
            "decision": "KEEP",
            "bench_suite_id": "smoke_4p",
            "remaining_clear_paths": 0,
            "metrics": {"ccs_decode_pct": 99.0, "ccs_prefill_pct": 99.0, "wave_active_gpu_hours": 0.1},
        }
        five = ["decode_kernel", "prefill_compute", "drafter_asset", "spec_geometry", "kv_serving"]

        # 1. Self-signed -> BLOCKED!
        self_signed = {
            "wave_id": "w03",
            "category": "engine",
            "decision": "DEFER",
            "worker_id": "worker-1",
            "remaining_clear_paths": 0,
            "blind_council_exhausted_receipt": {
                "council_doc": "SELF_AUDIT.md",
                "independent_auditor_ids": ["self"],
                "audited_pillars": five,
                "auditor_verdict": "EXHAUSTED",
                "estimated_remaining_alpha_decode_pct": 2.0,
                "estimated_remaining_alpha_prefill_pct": 2.0,
                "audit_round": 1,
                "failed_killtests": 3,
                "failed_killtests_by_regime": {"decode": 2, "prefill": 1},
            },
            "metrics": {"wave_active_gpu_hours": 0.0},
        }
        res_bad = hg.evaluate_saturation([base, keep_lag_pf, smoke_hi, self_signed], enforce_campaign_floor=False)
        self.assertFalse(res_bad["should_stop"])
        self.assertEqual(res_bad["final_squeeze_status"], "self_signed_rejected")
        self.assertEqual(res_bad["lagging_regime"], "prefill")
        self.assertAlmostEqual(res_bad["best_ccs_prefill_pct"], 69.0, places=1)

        # 2. Old 4-pillar kernel_isa receipt -> BLOCKED (missing decode_kernel & prefill_compute)!
        old_4p = dict(self_signed)
        old_4p["blind_council_exhausted_receipt"] = {
            "council_doc": "OLD_4P.md",
            "independent_auditor_ids": ["auditor-a"],
            "audited_pillars": ["kernel_isa", "drafter_asset", "spec_geometry", "kv_serving"],
            "auditor_verdict": "EXHAUSTED",
            "estimated_remaining_alpha_decode_pct": 2.0,
            "estimated_remaining_alpha_prefill_pct": 2.0,
            "audit_round": 1,
            "failed_killtests": 3,
            "failed_killtests_by_regime": {"decode": 2, "prefill": 1},
        }
        res_4p = hg.evaluate_saturation([base, keep_lag_pf, old_4p], enforce_campaign_floor=False)
        self.assertFalse(res_4p["should_stop"])
        self.assertEqual(res_4p["final_squeeze_status"], "missing_pillars")

        # 3. High prefill alpha (12%) masked by low decode alpha (2%) -> BLOCKED!
        hi_pf = dict(self_signed)
        hi_pf["blind_council_exhausted_receipt"] = {
            "council_doc": "HI_PF.md",
            "independent_auditor_ids": ["auditor-a", "auditor-b"],
            "audited_pillars": five,
            "auditor_verdict": "EXHAUSTED",
            "estimated_remaining_alpha_decode_pct": 2.0,
            "estimated_remaining_alpha_prefill_pct": 12.0,
            "audit_round": 1,
            "failed_killtests": 2,
            "failed_killtests_by_regime": {"decode": 1, "prefill": 1},
        }
        res_hi = hg.evaluate_saturation([base, keep_lag_pf, hi_pf], enforce_campaign_floor=False)
        self.assertFalse(res_hi["should_stop"])
        self.assertEqual(res_hi["final_squeeze_status"], "alpha_remaining_too_high")

        # 4. Lagging prefill with 4 decode kill-tests & 0 prefill kill-tests -> empirical escape BLOCKED!
        no_pf_kt = dict(self_signed)
        no_pf_kt["blind_council_exhausted_receipt"] = {
            "council_doc": "NO_PF_KT.md",
            "independent_auditor_ids": ["auditor-c", "auditor-d"],
            "audited_pillars": five,
            "auditor_verdict": "CONTINUE",
            "estimated_remaining_alpha_decode_pct": 2.0,
            "estimated_remaining_alpha_prefill_pct": 15.0,
            "audit_round": 6,
            "consecutive_zero_gain_audit_rounds": 2,
            "failed_killtests": 4,
            "failed_killtests_by_regime": {"decode": 4, "prefill": 0},
        }
        res_nopf = hg.evaluate_saturation([base, keep_lag_pf, no_pf_kt], enforce_campaign_floor=False)
        self.assertFalse(res_nopf["should_stop"])
        self.assertEqual(res_nopf["final_squeeze_status"], "lagging_regime_untested")

        # 5. Adding >= 1 prefill kill-test + real failed_killtest_wave_ids -> empirical escape PASSES!
        ok_esc = dict(self_signed)
        ok_esc["blind_council_exhausted_receipt"] = dict(no_pf_kt["blind_council_exhausted_receipt"])
        ok_esc["blind_council_exhausted_receipt"]["failed_killtests_by_regime"] = {"decode": 4, "prefill": 1}
        ok_esc["blind_council_exhausted_receipt"]["failed_killtest_wave_ids"] = ["kt1", "kt2", "kt3", "kt4", "kt5"]
        res_esc = hg.evaluate_saturation([base, keep_lag_pf, ok_esc], enforce_campaign_floor=False)
        self.assertTrue(res_esc["should_stop"])
        self.assertEqual(res_esc["final_squeeze_status"], "empirical_exhaustion_escape")

        # 6. Dual-temp certification: greedy-only blocked, greedy + T=1.0 passes!
        bad_dt, _ = hg.validate_accounting(
            {"is_certification_wave": True, "normal_code_tps": 130.0, "normal_prose_tps": 120.0, "normal_reasoning_tps": 150.0, "runs_confirmed": 2},
            lossless_required=True,
            kld=0.0,
            elf_vgpr_spills=0,
            stochastic_temp=0.0,
        )
        self.assertFalse(bad_dt)
        ok_dt, _ = hg.validate_accounting(
            {"is_certification_wave": True, "normal_code_tps": 130.0, "normal_prose_tps": 120.0, "normal_reasoning_tps": 150.0, "stochastic_t1_normal_geomean_tps": 105.0, "runs_confirmed": 2},
            lossless_required=True,
            kld=0.0,
            elf_vgpr_spills=0,
            stochastic_temp=0.0,
        )
        self.assertTrue(ok_dt)

        # 7. W4A8 excludes lossy iu4; int4_w4a4_lossy explicitly includes iu4
        comp = {"primary_opcode": "wmma_fp16", "sustained_tops": 155.0, "secondary_opcodes": {"iu8": 307.0, "fp8": 318.0, "iu4": 364.0}}
        op_w4a8, tops_w4a8 = hg._select_compatible_tops(comp, precision_mode="auto", model_bpw=4.5)
        self.assertEqual(op_w4a8, "fp8")
        self.assertAlmostEqual(tops_w4a8, 318.0, places=1)
        op_w4a4, tops_w4a4 = hg._select_compatible_tops(comp, precision_mode="int4_w4a4_lossy", model_bpw=4.5)
        self.assertEqual(op_w4a4, "iu4")
        self.assertAlmostEqual(tops_w4a4, 364.0, places=1)

    def test_v140_dram_floor_priority_regime_quotas_and_antigaming(self) -> None:
        # 1. OS process priority hygiene
        self.assertFalse(gg.evaluate_process_priority("below_normal")["safe"])
        self.assertFalse(gg.evaluate_process_priority("idle")["safe"])
        self.assertTrue(gg.evaluate_process_priority("normal")["safe"])
        self.assertTrue(gg.evaluate_process_priority("high")["safe"])
        self.assertIsInstance(gg.probe_process_priority(), str)

        # 2. verify_dram_floor_ms_by_b emitted for dense & MoE (MoE grows with B!)
        r_dense = hg.evaluate_engine_route(
            dram_sust_gbs=600.0, best_soaked_tops=300.0, active_weight_gb=15.0, active_params_b=27.8,
            stock_decode_tps=33.0, stock_prefill_tps=800.0,
        )
        self.assertIn("1", r_dense["verify_dram_floor_ms_by_b"])
        self.assertIn("64", r_dense["verify_dram_floor_ms_by_b"])
        self.assertAlmostEqual(r_dense["verify_dram_floor_ms_by_b"]["1"], 25.0, places=1)
        self.assertAlmostEqual(r_dense["verify_dram_floor_ms_by_b"]["64"], 25.0, places=1)

        r_moe = hg.evaluate_engine_route(
            dram_sust_gbs=600.0, best_soaked_tops=300.0, active_weight_gb=4.0, active_params_b=3.0,
            stock_decode_tps=60.0, stock_prefill_tps=1500.0, is_moe=True, expert_count=128,
            expert_used_count=8, moe_routed_weight_gb_b1=2.0,
        )
        self.assertGreater(r_moe["verify_dram_floor_ms_by_b"]["16"], r_moe["verify_dram_floor_ms_by_b"]["1"])

        # 3. DRAM ms/step hard-stop (< 75% blocks stop even if CCS >= 85%!)
        base = {"wave_id": "w00", "decision": "BASE", "bench_suite_id": "s1", "metrics": {}}
        slow_step = {
            "wave_id": "w01", "decision": "KEEP", "category": "kernel", "regime": "both",
            "bench_suite_id": "s1", "custom_engine_built": True, "remaining_clear_paths": 0,
            "metrics": {"ccs_decode_pct": 88.0, "ccs_prefill_pct": 88.0, "measured_step_ms": 20.0, "dram_step_floor_ms": 12.0},
        }
        res_bw_bad = hg.evaluate_saturation([base, slow_step], enforce_campaign_floor=False)
        self.assertFalse(res_bw_bad["should_stop"])
        self.assertTrue(res_bw_bad["decode_step_bw_underutilized"])
        self.assertEqual(res_bw_bad["breaker_tripped"], "decode_step_bw_hard_floor")
        self.assertEqual(res_bw_bad["lagging_regime"], "decode")

        fast_step = dict(slow_step)
        fast_step["metrics"] = {"ccs_decode_pct": 88.0, "ccs_prefill_pct": 88.0, "measured_step_ms": 13.5, "dram_step_floor_ms": 12.0}
        res_bw_ok = hg.evaluate_saturation([base, fast_step], enforce_campaign_floor=False)
        self.assertTrue(res_bw_ok["should_stop"])
        self.assertFalse(res_bw_ok["decode_step_bw_underutilized"])

        # 4. Option 3 regime-balanced wave quotas + infra exclusion + imbalance alert
        imb_entries = [base] + [
            {"wave_id": f"wp{i}", "decision": "KEEP", "category": "kernel", "regime": "prefill", "bench_suite_id": "s1",
             "custom_engine_built": True, "metrics": {"ccs_decode_pct": 55.0, "ccs_prefill_pct": 78.0, "wave_active_gpu_hours": 0.3}}
            for i in range(10)
        ] + [
            {"wave_id": f"wd{i}", "decision": "KEEP", "category": "speculation", "regime": "decode", "bench_suite_id": "s1",
             "custom_engine_built": True, "metrics": {"ccs_decode_pct": 55.0, "ccs_prefill_pct": 78.0, "wave_active_gpu_hours": 0.3}}
            for i in range(2)
        ] + [
            {"wave_id": "wi1", "decision": "KEEP", "category": "runtime", "regime": "infra", "bench_suite_id": "s1",
             "metrics": {"wave_active_gpu_hours": 0.1}}
        ]
        res_imb = hg.evaluate_saturation(imb_entries, enforce_campaign_floor=True)
        self.assertEqual(res_imb["qualifying_waves_completed"], 12)
        self.assertEqual(res_imb["decode_waves_completed"], 2)
        self.assertEqual(res_imb["prefill_waves_completed"], 10)
        self.assertFalse(res_imb["campaign_floor_met"])

        # 4 consecutive prefill waves at end while decode < 75% -> regime_imbalance_alert
        pf_tunnel = [base] + [
            {"wave_id": f"wt{i}", "decision": "KEEP", "category": "kernel", "regime": "prefill", "bench_suite_id": "s1",
             "custom_engine_built": True, "metrics": {"ccs_decode_pct": 60.0, "ccs_prefill_pct": 78.0, "wave_active_gpu_hours": 0.3}}
            for i in range(4)
        ]
        self.assertEqual(hg.evaluate_saturation(pf_tunnel)["regime_imbalance_alert"], "prefill_tunnel_vision_decode_lagging")

        # Balanced 4 decode + 4 prefill + 4 both -> campaign_floor_met=True
        bal = [base] + [
            {"wave_id": f"d{i}", "decision": "KEEP", "category": "speculation", "regime": "decode", "bench_suite_id": "s1",
             "custom_engine_built": True, "metrics": {"ccs_decode_pct": 70.0, "ccs_prefill_pct": 70.0, "wave_active_gpu_hours": 0.25}}
            for i in range(4)
        ] + [
            {"wave_id": f"p{i}", "decision": "KEEP", "category": "kernel", "regime": "prefill", "bench_suite_id": "s1",
             "custom_engine_built": True, "metrics": {"ccs_decode_pct": 70.0, "ccs_prefill_pct": 70.0, "wave_active_gpu_hours": 0.25}}
            for i in range(4)
        ] + [
            {"wave_id": f"b{i}", "decision": "KEEP", "category": "engine", "regime": "both", "bench_suite_id": "s1",
             "custom_engine_built": True, "metrics": {"ccs_decode_pct": 70.0, "ccs_prefill_pct": 70.0, "wave_active_gpu_hours": 0.25}}
            for i in range(4)
        ]
        self.assertTrue(hg.evaluate_saturation(bal, enforce_campaign_floor=True)["campaign_floor_met"])

        # Auto-waive decode quota when decode CCS >= 85%
        waive_d = [base] + [
            {"wave_id": f"pw{i}", "decision": "KEEP", "category": "kernel", "regime": "prefill", "bench_suite_id": "s1",
             "custom_engine_built": True, "metrics": {"ccs_decode_pct": 88.0, "ccs_prefill_pct": 70.0, "wave_active_gpu_hours": 0.25}}
            for i in range(12)
        ]
        rw = hg.evaluate_saturation(waive_d, enforce_campaign_floor=True)
        self.assertEqual(rw["min_decode_waves_required"], 0)
        self.assertTrue(rw["campaign_floor_met"])

        # 5. validate_accounting blocks tool_invalid_json, tool_raw_leaks, below_normal, and chained kld_reference_wave
        good_m = {"normal_code_tps": 100.0, "normal_prose_tps": 100.0, "normal_reasoning_tps": 100.0, "runs_confirmed": 2}
        self.assertFalse(hg.validate_accounting({**good_m, "tool_invalid_json": 1}, lossless_required=False, kld=0.005, elf_vgpr_spills=0)[0])
        self.assertFalse(hg.validate_accounting({**good_m, "tool_raw_leaks": 1}, lossless_required=False, kld=0.005, elf_vgpr_spills=0)[0])
        self.assertFalse(hg.validate_accounting({**good_m, "process_priority": "below_normal"}, lossless_required=False, kld=0.005, elf_vgpr_spills=0)[0])
        self.assertFalse(hg.validate_accounting({**good_m, "kld_reference_wave": "w38"}, lossless_required=False, kld=0.005, elf_vgpr_spills=0)[0])
        self.assertTrue(hg.validate_accounting({**good_m, "process_priority": "high", "kld_reference_wave": "w00"}, lossless_required=False, kld=0.005, elf_vgpr_spills=0)[0])

        # 6. phase10_winner_unwired & unverified empirical escape blocked
        five = ["decode_kernel", "prefill_compute", "drafter_asset", "spec_geometry", "kv_serving"]
        unwired = {
            "wave_id": "w_fs", "decision": "KEEP", "category": "engine", "custom_engine_built": True,
            "remaining_clear_paths": 0,
            "blind_council_exhausted_receipt": {
                "council_doc": "FS.md", "independent_auditor_ids": ["a1", "a2"], "audited_pillars": five,
                "auditor_verdict": "EXHAUSTED", "estimated_remaining_alpha_decode_pct": 2.0,
                "estimated_remaining_alpha_prefill_pct": 2.0, "audit_round": 2, "failed_killtests": 2,
                "phase10_winner_unwired": True,
            },
        }
        ok_u, st_u, _ = hg._validate_final_squeeze_receipt(unwired, logged_kill_waves=2)
        self.assertFalse(ok_u)
        self.assertEqual(st_u, "phase10_winner_unwired")
        unwired["blind_council_exhausted_receipt"]["phase10_winner_killtest_or_exclusion"] = "Different arch excluded by user scope."
        self.assertTrue(hg._validate_final_squeeze_receipt(unwired, logged_kill_waves=2)[0])

        fake_esc = {
            "wave_id": "w_fe", "decision": "KEEP", "category": "engine", "custom_engine_built": True,
            "remaining_clear_paths": 0,
            "blind_council_exhausted_receipt": {
                "council_doc": "FE.md", "independent_auditor_ids": ["a1", "a2"], "audited_pillars": five,
                "auditor_verdict": "CONTINUE", "estimated_remaining_alpha_decode_pct": 2.0,
                "estimated_remaining_alpha_prefill_pct": 2.0, "audit_round": 6,
                "consecutive_zero_gain_audit_rounds": 2, "failed_killtests": 5,
            },
        }
        ok_f, st_f, _ = hg._validate_final_squeeze_receipt(fake_esc, logged_kill_waves=0)
        self.assertFalse(ok_f)
        self.assertEqual(st_f, "unverified_killtest_count")

        # 7. Hash-chain tamper detection & wall-clock anti-inflation
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            hg.record_wave(wd, {"wave_id": "w00", "decision": "BASE", "timestamp_utc": "2026-12-30T00:00:00Z", "metrics": {}})
            hg.record_wave(wd, {"wave_id": "w01", "decision": "KEEP", "category": "kernel", "regime": "both",
                                "timestamp_utc": "2026-12-30T00:05:00Z", "metrics": {"wave_active_gpu_hours": 3.5}})
            rows = hg.load_ledger(wd)
            self.assertTrue(hg.verify_ledger_chain(rows)[0])
            self.assertTrue(hg.evaluate_saturation(rows, enforce_campaign_floor=True)["gpu_hours_tamper_suspected"])
            rows[1]["metrics"]["wave_active_gpu_hours"] = 99.0
            self.assertFalse(hg.verify_ledger_chain(rows)[0])


if __name__ == "__main__":
    unittest.main()
