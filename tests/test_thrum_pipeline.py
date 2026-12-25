"""Unit tests for the clean Day-0 thrum_pipeline foundation."""

from __future__ import annotations

import ast
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from thrum_pipeline.capture import (
    CaptureRequest,
    PolicyRejectionError,
    build_default_registry,
    execute_with_fallback,
    plan_capture,
)
from thrum_pipeline.contract import (
    assert_not_holdout,
    load_contract,
    validate_provenance_manifest,
    validate_stage_manifest,
)
from thrum_pipeline.receipts import atomic_write_json, sha256_file
from thrum_pipeline.verify import (
    build_proof116_regression_fixture,
    evaluate_deformation_gate,
    evaluate_reload_gate,
    principal_stretch,
    rigid_joint_error_mm,
)

ROOT = Path(__file__).resolve().parents[1]


class TestImportBoundary(unittest.TestCase):
    def test_no_quarantined_legacy_imports(self):
        contract = load_contract()
        banned = tuple(contract["quarantined_legacy_prefixes"])
        pkg_root = ROOT / "thrum_pipeline"
        py_files = sorted(pkg_root.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 5)

        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                else:
                    continue
                for name in names:
                    for prefix in banned:
                        if name == prefix or name.startswith(prefix + "."):
                            self.fail(
                                f"Quarantined legacy import '{name}' found in {path.relative_to(ROOT)}"
                            )


class TestContractAndHoldouts(unittest.TestCase):
    def test_contract_loads_and_enforces_rules(self):
        cfg = load_contract()
        self.assertEqual(cfg["units"]["length"], "metre")
        self.assertEqual(cfg["units"]["animation_fps"], 60)
        self.assertFalse(cfg["runtime_uv_rules"]["udims_allowed_in_gltf"])
        self.assertEqual(len(cfg["anatomy_layers"]["body_layers"]), 4)
        self.assertEqual(len(cfg["anatomy_layers"]["face_layers"]), 3)
        self.assertEqual(cfg["capture_providers"]["primary"], "nano_banana_pigment")

    def test_holdout_guardrail_blocks_sanaa_and_lev_in_dev(self):
        for subject in ("sanaa", "Sanaa", "lev", "LEV"):
            with self.assertRaises(PermissionError):
                assert_not_holdout(subject)
            assert_not_holdout(subject, allow_frozen_holdout=True)
        assert_not_holdout("dev_actor_01")

    def test_stage_and_provenance_validation(self):
        digest = "a" * 64
        validate_stage_manifest(
            {
                "character_id": "dev_actor_01",
                "stage": "01_design",
                "topology_version": "m0-trial-v0",
                "inputs": {"brief.txt": digest},
                "outputs": {"front.png": digest},
            }
        )
        validate_provenance_manifest(
            {
                "character_id": "dev_actor_01",
                "release_tier": "MIT-Open-Compatible",
                "base_licenses": ["MIT (USC ICT-FaceKit)", "CC0-1.0 (Blender Studio)"],
                "assets": [
                    {
                        "path": "hero_master.blend",
                        "source": "thrum_pipeline",
                        "license": "MIT+CC0",
                        "sha256": digest,
                    }
                ],
            }
        )


class TestModularCaptureAndReceipts(unittest.TestCase):
    def test_dry_run_plan_and_offline_block(self):
        req = CaptureRequest("dev_actor_01", "front_bare_pigment", "prompt", 2048, 3072)
        plan = plan_capture([req])
        self.assertEqual(plan["primary_provider"], "nano_banana_pigment")
        self.assertEqual(plan["fallback_order"][:2], ["nano_banana_pigment", "minimax_h3"])

        registry = build_default_registry({"nano_banana_pigment": lambda _: b"png"})
        with mock.patch.dict(os.environ, {"THRUM_OFFLINE": "1"}):
            with self.assertRaises(RuntimeError):
                execute_with_fallback(req, registry)

    def test_nano_banana_rejection_falls_back_to_h3(self):
        req = CaptureRequest("dev_actor_01", "front_bare_pigment", "prompt", 2048, 3072)

        def reject_nb(_: CaptureRequest) -> bytes:
            raise PolicyRejectionError("safety filter blocked bare torso prompt")

        registry = build_default_registry(
            {
                "nano_banana_pigment": reject_nb,
                "minimax_h3": lambda _: b"h3-16mp-png",
            }
        )
        with mock.patch.dict(os.environ, {"THRUM_OFFLINE": "0"}):
            result = execute_with_fallback(req, registry, max_rejections_per_provider=2)
        self.assertEqual(result.provider, "minimax_h3")
        self.assertEqual(result.release_tier, "Conditional-Territory-Waiver-Required")
        self.assertEqual(len(result.metadata["prior_rejections"]), 2)

    def test_atomic_write_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "stage.json"
            digest = atomic_write_json(p, {"ok": True})
            self.assertEqual(digest, sha256_file(p))


class TestGeometryAndProof116Regression(unittest.TestCase):
    def test_rigid_rotation_is_invariant_and_zero_error(self):
        rest = np.array(
            [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.01, 0.02, 0.0]], dtype=float
        )
        tri = np.array([[0, 1, 2]], dtype=int)
        theta = np.deg2rad(25.0)
        rot = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(theta), -np.sin(theta)],
                [0.0, np.sin(theta), np.cos(theta)],
            ]
        )
        pivot = np.array([0.0, 0.05, -0.04])
        posed = (rest - pivot) @ rot.T + pivot

        s = principal_stretch(rest, posed, tri)
        np.testing.assert_allclose(s, [[1.0, 1.0, 1.0]], atol=1.0e-12)
        self.assertAlmostEqual(rigid_joint_error_mm(rest, posed, pivot, rot), 0.0, places=9)
        report = evaluate_deformation_gate(
            rest, posed, tri, region="face_lip", rigid_rotation=rot
        )
        self.assertTrue(report.passed)

    def test_proof116_band1_regression_is_rejected(self):
        rest, deformed, tri = build_proof116_regression_fixture()
        report = evaluate_deformation_gate(rest, deformed, tri, region="lip_cage", stage="cage")
        self.assertFalse(report.passed)
        self.assertGreaterEqual(report.max_stretch, 2.95)
        self.assertGreaterEqual(report.inverted_triangles, 1)
        self.assertLess(report.min_normal_dot, 0.0)

    def test_dense_reload_gate(self):
        ref = np.zeros((1000, 3), dtype=float)
        good = ref.copy()
        good[:, 0] = 0.0002  # 0.2 mm
        self.assertTrue(evaluate_reload_gate(ref, good)["passed"])

        bad = good.copy()
        bad[0, 0] = 0.0025  # 2.5 mm peak > 2.0 mm limit
        res = evaluate_reload_gate(ref, bad)
        self.assertFalse(res["passed"])
        self.assertAlmostEqual(res["peak_mm"], 2.5, places=6)


if __name__ == "__main__":
    unittest.main()
