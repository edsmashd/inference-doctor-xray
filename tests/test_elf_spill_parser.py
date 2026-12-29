"""Offline unit tests for Gate E0 (`check_elf_spills.py`)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "skills" / "inference-doctor-xray" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_elf_spills as ces  # noqa: E402


CLEAN_AMDGPU_NOTES = """
amdhsa.kernels:
  - .name:           flash_attn_swa_q4k
    .vgpr_count:     88
    .sgpr_count:     56
    .vgpr_spill_count: 0
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 0
    .group_segment_fixed_size: 24576
  - .name:           mmvq_q4k_fused_gate_up
    .vgpr_count:     128
    .sgpr_count:     64
    .vgpr_spill_count: 0
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 0
    .group_segment_fixed_size: 40960
"""

SPILLING_AMDGPU_NOTES = """
amdhsa.kernels:
  - .name:           target_kernel_clean
    .vgpr_count:     72
    .sgpr_count:     40
    .vgpr_spill_count: 0
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 0
    .group_segment_fixed_size: 16384
  - .name:           collateral_spilling_kernel
    .vgpr_count:     204
    .sgpr_count:     72
    .vgpr_spill_count: 4
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 32
    .group_segment_fixed_size: 16384
"""

PRIVATE_ONLY_AMDGPU_NOTES = """
amdhsa.kernels:
  - .name:           hidden_scratch_kernel
    .vgpr_count:     96
    .sgpr_count:     48
    .vgpr_spill_count: 0
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 64
    .group_segment_fixed_size: 8192
"""

CUDA_PTXAS_LOG = """
ptxas info    : Compiling entry function 'clean_mmq_kernel' for 'sm_90'
ptxas info    : Function properties for clean_mmq_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, 16384 bytes smem
ptxas info    : Compiling entry function 'spilling_attn_kernel' for 'sm_90'
ptxas info    : Function properties for spilling_attn_kernel
    16 bytes stack frame, 24 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 128 registers, 49152 bytes smem
"""


class TestElfSpillParser(unittest.TestCase):
    def test_clean_amdgpu_passes_with_occupancy_warnings(self) -> None:
        reps = ces.parse_amdgpu_notes(CLEAN_AMDGPU_NOTES)
        self.assertEqual(len(reps), 2)
        res = ces.evaluate_reports(reps)
        self.assertTrue(res["passed"])
        self.assertEqual(res["total_vgpr_spills"], 0)
        self.assertEqual(res["total_private_segment_bytes"], 0)
        # Second kernel crosses 120 VGPR cliff AND > 32768 B LDS cliff
        self.assertEqual(len(res["occupancy_warnings"]), 1)
        wlist = res["occupancy_warnings"][0]["warnings"]
        self.assertTrue(any("120" in w for w in wlist))
        self.assertTrue(any("32768" in w for w in wlist))

    def test_collateral_vgpr_spill_fails_gate_e0(self) -> None:
        reps = ces.parse_amdgpu_notes(SPILLING_AMDGPU_NOTES)
        res = ces.evaluate_reports(reps)
        self.assertFalse(res["passed"])
        self.assertEqual(len(res["failing_kernels"]), 1)
        self.assertEqual(res["failing_kernels"][0]["name"], "collateral_spilling_kernel")
        self.assertEqual(res["total_vgpr_spills"], 4)

    def test_private_segment_nonzero_fails_gate_e0(self) -> None:
        reps = ces.parse_amdgpu_notes(PRIVATE_ONLY_AMDGPU_NOTES)
        res = ces.evaluate_reports(reps)
        self.assertFalse(res["passed"])
        self.assertEqual(res["total_private_segment_bytes"], 64)

    def test_cuda_ptxas_catches_spills_and_filter_isolates_clean(self) -> None:
        reps = ces.parse_ptxas_output(CUDA_PTXAS_LOG)
        self.assertEqual(len(reps), 2)
        full = ces.evaluate_reports(reps)
        self.assertFalse(full["passed"])
        filtered = ces.evaluate_reports(reps, kernel_filter="^clean_")
        self.assertTrue(filtered["passed"])
        self.assertEqual(filtered["kernels_checked"], 1)

    def test_empty_input_never_silently_passes(self) -> None:
        res = ces.evaluate_reports([])
        self.assertFalse(res["passed"])


if __name__ == "__main__":
    unittest.main()
