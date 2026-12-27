"""Unit and adversarial regression tests for the clean M0-A thrum_pipeline foundation."""

from __future__ import annotations

import ast
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.sparse import eye as sparse_eye

from thrum_pipeline.appearance import (
    generate_calibrated_eye_texture,
    generate_micro_skin_tiles,
)
from thrum_pipeline.body import BODY_VERTEX_COUNT, base_vertices, rig_data
from thrum_pipeline.capture import (
    CaptureRequest,
    PolicyRejectionError,
    TransientProviderError,
    build_default_registry,
    execute_capture,
    plan_capture,
)
from thrum_pipeline.contract import (
    assert_not_holdout,
    load_contract,
    validate_provenance_manifest,
    validate_stage_manifest,
)
from thrum_pipeline.controls.known_geometry import camera_matrices_from_orbit
from thrum_pipeline.export import hierarchy, reduced, skin
from thrum_pipeline.receipts import atomic_write_json, sha256_file
from thrum_pipeline.verify import (
    audit_blend_file,
    audit_glb,
    audit_glb_structure,
    audit_godot_glb,
    build_proof116_regression_fixture,
    evaluate_deformation_gate,
    evaluate_reload_gate,
    find_godot_binary,
    is_proof116_cache_available,
    principal_stretch,
    replay_proof116_candidate,
    resolve_region_class,
    rigid_joint_error_mm,
)

ROOT = Path(__file__).resolve().parents[1]


class TestImportBoundary(unittest.TestCase):
    def test_no_quarantined_legacy_imports(self):
        contract = load_contract()
        banned = tuple(contract["quarantined_legacy_prefixes"])
        pkg_root = ROOT / "thrum_pipeline"
        py_files = sorted(pkg_root.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 8)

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


class TestContractAndManifestSecurity(unittest.TestCase):
    def test_contract_loads_and_enforces_rules(self):
        cfg = load_contract()
        self.assertEqual(cfg["units"]["length"], "metre")
        self.assertEqual(cfg["units"]["animation_fps"], 60)
        self.assertFalse(cfg["runtime_uv_rules"]["udims_allowed_in_gltf"])
        self.assertEqual(len(cfg["portability_tiers"]), 4)
        self.assertFalse(cfg["capture_providers"]["providers"]["minimax_h3"]["eligible_for_production"])

    def test_holdout_guardrail_blocks_sanaa_and_lev_in_dev(self):
        for subject in ("sanaa", "Sanaa", "lev", "LEV"):
            with self.assertRaises(PermissionError):
                assert_not_holdout(subject)
            assert_not_holdout(subject, allow_frozen_holdout=True)
        assert_not_holdout("dev_actor_01")

    def test_stage_manifest_rejects_traversal_and_non_hex_sha(self):
        good_sha = "0123456789abcdef" * 4
        validate_stage_manifest(
            {
                "contract_version": "0.2.0",
                "character_id": "dev_actor_01",
                "stage": "01_design",
                "topology_version": "m0b-v0",
                "inputs": {"brief.txt": good_sha},
                "outputs": {"views/front.png": good_sha},
            }
        )
        # Path traversal must fail
        with self.assertRaises(ValueError):
            validate_stage_manifest(
                {
                    "contract_version": "0.2.0",
                    "character_id": "dev_actor_01",
                    "stage": "01_design",
                    "topology_version": "m0b-v0",
                    "inputs": {"../escape.txt": good_sha},
                    "outputs": {},
                }
            )
        # Non-hex 64-char string must fail
        with self.assertRaises(ValueError):
            validate_stage_manifest(
                {
                    "contract_version": "0.2.0",
                    "character_id": "dev_actor_01",
                    "stage": "01_design",
                    "topology_version": "m0b-v0",
                    "inputs": {"brief.txt": "z" * 64},
                    "outputs": {},
                }
            )

    def test_provenance_manifest_rejects_short_sha_and_missing_rights(self):
        good_sha = "abcdef0123456789" * 4
        base_manifest = {
            "contract_version": "0.2.0",
            "character_id": "dev_actor_01",
            "release_tier": "Apache-2.0-Open-Compatible",
            "rights": {
                "development": "allowed",
                "editable_delivery": "Apache-2.0+CC0",
                "runtime_delivery": "Apache-2.0+CC0",
                "replay_distribution": "private_inputs_excluded",
            },
            "base_licenses": ["Apache-2.0 (Meta MHR)", "CC0-1.0 (Blender Studio)"],
            "assets": [
                {
                    "path": "hero_master.blend",
                    "source": "thrum_pipeline",
                    "license": "Apache-2.0+CC0",
                    "sha256": good_sha,
                }
            ],
        }
        validate_provenance_manifest(base_manifest)

        bad = dict(base_manifest)
        bad["assets"] = [{**base_manifest["assets"][0], "sha256": "x"}]
        with self.assertRaises(ValueError):
            validate_provenance_manifest(bad)


class TestCaptureGuardrails(unittest.TestCase):
    def test_holdout_blocked_in_plan_and_execute(self):
        req = CaptureRequest("sanaa", "front", "prompt", 1024, 1536)
        with self.assertRaises(PermissionError):
            plan_capture([req])
        reg = build_default_registry({"nano_banana_pigment": lambda _: b"png"})
        with mock.patch.dict(os.environ, {"THRUM_OFFLINE": "0"}):
            with self.assertRaises(PermissionError):
                execute_capture(req, reg)

    def test_minimax_h3_blocked_without_written_grant_and_policy_refusal_halts(self):
        req = CaptureRequest("dev_actor_01", "front", "prompt", 1024, 1536)
        with self.assertRaises(PermissionError):
            plan_capture([req], provider="minimax_h3")

        # Policy refusal must halt rather than auto-routing to restricted H3
        h3_called = False

        def h3_runner(_: CaptureRequest) -> bytes:
            nonlocal h3_called
            h3_called = True
            return b"h3-bytes"

        def reject_nb(_: CaptureRequest) -> bytes:
            raise PolicyRejectionError("safety filter rejected prompt")

        reg = build_default_registry(
            {"nano_banana_pigment": reject_nb, "minimax_h3": h3_runner}
        )
        with mock.patch.dict(os.environ, {"THRUM_OFFLINE": "0"}):
            with self.assertRaises(PolicyRejectionError):
                execute_capture(req, reg, provider="nano_banana_pigment")
        self.assertFalse(h3_called)

    def test_transient_retry_cache_write_and_offline_replay(self):
        req = CaptureRequest("dev_actor_01", "front", "prompt", 1024, 1536, seed=7)
        attempts = {"n": 0}

        def flaky(_: CaptureRequest) -> bytes:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise TransientProviderError("503 temporary")
            return b"fake-png-bytes"

        reg = build_default_registry({"openai_imagegen": flaky})
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            with mock.patch.dict(os.environ, {"THRUM_OFFLINE": "0"}):
                live = execute_capture(req, reg, provider="openai_imagegen", cache_dir=cache_dir)
            self.assertFalse(live.replayed_from_cache)
            self.assertEqual(attempts["n"], 2)

            # Now offline replay must succeed from verified cache without calling runner
            with mock.patch.dict(os.environ, {"THRUM_OFFLINE": "1"}):
                replayed = execute_capture(req, reg, provider="openai_imagegen", cache_dir=cache_dir)
            self.assertTrue(replayed.replayed_from_cache)
            self.assertEqual(replayed.digest, live.digest)
            self.assertEqual(attempts["n"], 2)

    def test_atomic_write_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "stage.json"
            digest = atomic_write_json(p, {"ok": True})
            self.assertEqual(digest, sha256_file(p))


class TestGeometryAdversarialGates(unittest.TestCase):
    def setUp(self):
        self.rest = np.array(
            [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.01, 0.02, 0.0]], dtype=float
        )
        self.tri = np.array([[0, 1, 2]], dtype=int)

    def test_nan_and_inf_rejected_in_deformation_and_reload(self):
        nan_mesh = self.rest.copy()
        nan_mesh[0, 0] = np.nan
        with self.assertRaises(ValueError):
            evaluate_deformation_gate(self.rest, nan_mesh, self.tri, region="lip")
        with self.assertRaises(ValueError):
            evaluate_reload_gate(self.rest, nan_mesh)

        inf_mesh = self.rest.copy()
        inf_mesh[1, 2] = np.inf
        with self.assertRaises(ValueError):
            evaluate_deformation_gate(self.rest, inf_mesh, self.tri, region="body")

    def test_extreme_one_axis_compression_rejected(self):
        squashed = self.rest.copy()
        squashed[:, 1] *= 0.0001
        report = evaluate_deformation_gate(self.rest, squashed, self.tri, region="face")
        self.assertFalse(report.passed)
        self.assertLess(report.min_stretch, 0.001)

    def test_explicit_region_ids_prevent_mouth_leak(self):
        self.assertEqual(resolve_region_class("mouth"), "facial")
        self.assertEqual(resolve_region_class("lip"), "facial")
        with self.assertRaises(ValueError):
            resolve_region_class("unknown_region_xyz")

        stretched = self.rest.copy()
        stretched[:, 0] *= 2.0  # > 1.8 facial limit, < 2.5 body limit
        self.assertFalse(
            evaluate_deformation_gate(self.rest, stretched, self.tri, region="mouth").passed
        )
        self.assertFalse(
            evaluate_deformation_gate(self.rest, stretched, self.tri, region="lip").passed
        )
        self.assertTrue(
            evaluate_deformation_gate(self.rest, stretched, self.tri, region="shoulder").passed
        )

    def test_improper_rotation_rejected(self):
        reflection = np.diag([-1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            rigid_joint_error_mm(self.rest, self.rest, np.zeros(3), reflection)

    def test_rigid_rotation_and_local_rotations_pass(self):
        theta = np.deg2rad(25.0)
        rot = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(theta), -np.sin(theta)],
                [0.0, np.sin(theta), np.cos(theta)],
            ]
        )
        pivot = np.array([0.0, 0.05, -0.04])
        posed = (self.rest - pivot) @ rot.T + pivot

        s = principal_stretch(self.rest, posed, self.tri)
        np.testing.assert_allclose(s, [[1.0, 1.0, 1.0]], atol=1.0e-12)
        self.assertAlmostEqual(rigid_joint_error_mm(self.rest, posed, pivot, rot), 0.0, places=9)
        self.assertTrue(
            evaluate_deformation_gate(
                self.rest, posed, self.tri, region="lip", local_rotations=rot[None]
            ).passed
        )

    def test_proof116_band1_regression_is_rejected(self):
        rest, deformed, tri = build_proof116_regression_fixture()
        report = evaluate_deformation_gate(rest, deformed, tri, region="lip", stage="cage")
        self.assertFalse(report.passed)
        self.assertGreaterEqual(report.max_stretch, 2.95)
        self.assertGreaterEqual(report.inverted_triangles, 1)
        self.assertLess(report.min_normal_dot, 0.0)

    def test_dense_reload_gate(self):
        ref = np.zeros((1000, 3), dtype=float)
        good = ref.copy()
        good[:, 0] = 0.0002
        self.assertTrue(evaluate_reload_gate(ref, good)["passed"])

        bad = good.copy()
        bad[0, 0] = 0.0025
        res = evaluate_reload_gate(ref, bad)
        self.assertFalse(res["passed"])
        self.assertAlmostEqual(res["peak_mm"], 2.5, places=6)


class TestExtractedBodyAndReduction(unittest.TestCase):
    def test_mpfb_rig_and_base_vertices_load_cleanly(self):
        v = base_vertices()
        self.assertEqual(v.shape[1], 3)
        self.assertGreaterEqual(len(v), BODY_VERTEX_COUNT)
        names, parent, reg, skin_w, faces = rig_data()
        self.assertEqual(len(names), 54)
        self.assertEqual(skin_w.shape, (BODY_VERTEX_COUNT, 52))
        np.testing.assert_allclose(skin_w.sum(axis=1), 1.0, atol=1.0e-6)
        self.assertGreater(len(faces), 20000)

    def test_reduction_preserves_4_weight_budget_and_identity(self):
        v = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0],
                [0.0, 0.1, 0.0],
                [0.1, 0.1, 0.0],
            ],
            dtype=float,
        )
        parent = [-1, 0, 1, 2, 3]
        h = hierarchy(parent)
        self.assertEqual(h.shape, (5, 5))
        cage = np.full((4, 5), 0.2, dtype=float)
        pivot = np.array(
            [[0, 0, 0], [0.02, 0, 0], [0.05, 0, 0], [0.08, 0, 0], [0.1, 0, 0]],
            dtype=float,
        )
        op = sparse_eye(4, format="csr")
        out = reduced(op, v, cage, v, pivot, parent, budget=4)
        self.assertEqual(out.shape, (4, 5))
        np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1.0e-6)
        self.assertTrue(np.all((out > 0).sum(axis=1) <= 4))
        ident = np.broadcast_to(np.hstack([np.eye(3), np.zeros((3, 1))]), (5, 3, 4)).copy()
        np.testing.assert_allclose(skin(v, out, ident), v, atol=1.0e-12)


class TestControlsAndAudits(unittest.TestCase):
    def test_camera_matrices_projection_and_gltf_frame(self):
        cfg = load_contract()
        b2g = np.asarray(cfg["coordinates"]["blender_to_gltf_matrix_3x3"], dtype=float)
        target = np.array([0.0, 0.0, 0.85], dtype=float)
        cam = camera_matrices_from_orbit(
            target=target,
            azimuth_deg=45.0,
            elevation_deg=15.0,
            distance_m=3.2,
            focal_mm=85.0,
            sensor_width_mm=36.0,
            width=384,
            height=576,
            blender_to_gltf_3x3=b2g,
        )
        c2w_bl = np.asarray(cam["cam_to_world_blender_4x4"])
        w2c_bl = np.asarray(cam["world_to_cam_blender_4x4"])
        c2w_gl = np.asarray(cam["cam_to_world_gltf_4x4"])
        np.testing.assert_allclose(c2w_bl @ w2c_bl, np.eye(4), atol=1.0e-9)
        self.assertAlmostEqual(float(np.linalg.det(c2w_bl[:3, :3])), 1.0, places=6)
        self.assertAlmostEqual(float(np.linalg.det(c2w_gl[:3, :3])), 1.0, places=6)
        # Target must lie on the -Z optical axis at distance -3.2 m in camera space.
        t_cam = (w2c_bl @ np.array([*target, 1.0]))[:3]
        np.testing.assert_allclose(t_cam, [0.0, 0.0, -3.2], atol=1.0e-9)

    def test_archived_proof116_band1_replay_rejected(self):
        if not is_proof116_cache_available():
            self.skipTest("Local .cache/review116/band1 archive not present")
        reports = replay_proof116_candidate("band1")
        self.assertIn("aa", reports)
        self.assertFalse(reports["aa"].passed)
        self.assertGreaterEqual(reports["aa"].max_stretch, 2.9)
        self.assertLess(reports["aa"].min_normal_dot, 0.0)
        for act, rep in reports.items():
            self.assertFalse(rep.passed, f"Expected archived band1/{act} to fail gate")

    def test_blend_hygiene_audit_catches_gpl_negative_scale_and_bendy_bones(self):
        import bpy

        with tempfile.TemporaryDirectory() as tmp:
            clean_blend = Path(tmp) / "clean.blend"
            dirty_blend = Path(tmp) / "dirty.blend"

            # Clean .blend with 1-segment deform bone and positive scale mesh.
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add()
            arm_data = bpy.data.armatures.new("DeformRig")
            arm_obj = bpy.data.objects.new("DeformRig", arm_data)
            bpy.context.scene.collection.objects.link(arm_obj)
            bpy.context.view_layer.objects.active = arm_obj
            bpy.ops.object.mode_set(mode="EDIT")
            b = arm_data.edit_bones.new("Hips")
            b.head = (0.0, 0.0, 0.9)
            b.tail = (0.0, 0.0, 1.0)
            b.use_deform = True
            b.bbone_segments = 1
            bpy.ops.object.mode_set(mode="OBJECT")
            bpy.ops.wm.save_as_mainfile(filepath=str(clean_blend))

            clean_rep = audit_blend_file(clean_blend)
            self.assertTrue(clean_rep["passed"], clean_rep)

            # Dirty .blend adding GPL rig_ui script, negative scale, and 8-segment Bendy Bone.
            bpy.ops.wm.open_mainfile(filepath=str(clean_blend), load_ui=False)
            cube = [o for o in bpy.data.objects if o.type == "MESH"][0]
            cube.scale = (-1.0, 1.0, 1.0)
            arm_obj = bpy.data.objects["DeformRig"]
            arm_obj.data.bones["Hips"].bbone_segments = 8
            txt = bpy.data.texts.new("rig_ui.py")
            txt.write("# GNU General Public License\n")
            bpy.ops.wm.save_as_mainfile(filepath=str(dirty_blend))

            dirty_rep = audit_blend_file(dirty_blend)
            self.assertFalse(dirty_rep["passed"])
            self.assertEqual(dirty_rep["gpl_text_datablocks"], ["rig_ui.py"])
            self.assertEqual(len(dirty_rep["negative_scale_objects"]), 1)
            self.assertEqual(len(dirty_rep["bendy_deform_bones"]), 1)

    def test_glb_audit_passes_clean_uv_and_rejects_udim(self):
        import bpy

        with tempfile.TemporaryDirectory() as tmp:
            clean_glb = Path(tmp) / "clean.glb"
            udim_glb = Path(tmp) / "udim.glb"

            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=0.4)
            bpy.ops.export_scene.gltf(
                filepath=str(clean_glb),
                export_format="GLB",
                export_yup=True,
            )
            rep_clean = audit_glb(clean_glb, check_blender_three_reload=True)
            self.assertTrue(rep_clean["passed"], rep_clean)
            self.assertTrue(rep_clean["validator"]["passed"])
            self.assertTrue(rep_clean["reload"]["passed"])
            self.assertLess(rep_clean["reload"]["peak_mm"], 0.01)

            # Shift cube UVs to UDIM tile 1002 (u in [1, 2]) and verify audit rejects it.
            cube = [o for o in bpy.data.objects if o.type == "MESH"][0]
            for loop_uv in cube.data.uv_layers.active.data:
                loop_uv.uv.x += 1.5
            bpy.ops.export_scene.gltf(
                filepath=str(udim_glb),
                export_format="GLB",
                export_yup=True,
            )
            rep_udim = audit_glb_structure(udim_glb)
            self.assertFalse(rep_udim["passed"])
            self.assertEqual(len(rep_udim["uv_violations"]), 1)

    def test_m0c_schema_and_appearance_generators(self):
        import json
        from PIL import Image

        schema = json.loads((ROOT / "assets" / "contract" / "m0c_schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema["skeleton"]["joint_count"], 78)
        self.assertEqual(len(schema["skeleton"]["joint_names"]), 78)
        self.assertEqual(len(schema["skeleton"]["parents"]), 78)
        self.assertEqual(schema["foundations"]["head"]["license"], "MIT")
        self.assertEqual(schema["foundations"]["body"]["license"], "Apache-2.0")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            tiles = generate_micro_skin_tiles(out, size=128, seed=1)
            for key in ("normal", "cavity", "roughness"):
                self.assertTrue(tiles[key].is_file())
            n_img = np.asarray(Image.open(tiles["normal"]), dtype=float) / 255.0 * 2.0 - 1.0
            lens = np.linalg.norm(n_img, axis=-1)
            self.assertTrue(np.all((lens > 0.94) & (lens < 1.06)))
            self.assertGreater(float(n_img[:, :, 2].min()), 0.5)

            eye_p = generate_calibrated_eye_texture(out, size=256, seed=1)
            self.assertTrue(eye_p.is_file())
            eye_arr = np.asarray(Image.open(eye_p), dtype=float)
            self.assertEqual(eye_arr.shape, (256, 256, 3))
            # Pupil at anterior pole (u=0.7476, v=0.2512 -> x~191, y~192) should be much darker than sclera (x~191, y~140).
            self.assertLess(float(eye_arr[192, 191].mean()), float(eye_arr[140, 191].mean()) - 80.0)

    def test_godot_headless_audit_when_installed(self):
        if find_godot_binary() is None:
            self.skipTest("Local Godot 4.8 binary not installed")
        import bpy

        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "cube.glb"
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=0.3)
            bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", export_yup=True)
            rep = audit_godot_glb(glb)
            self.assertTrue(rep["passed"], rep)
            self.assertEqual(rep["mesh_count"], 1)


class TestGNMPipelineAndAppearance(unittest.TestCase):
    def test_gnm_schema_contract_and_holdout_guard(self):
        from thrum_pipeline.gnm import fit_multiview_gnm_head_to_body, load_gnm_schema

        schema = load_gnm_schema()
        self.assertEqual(schema["skeleton"]["joint_count"], 89)
        self.assertEqual(len(schema["skeleton"]["joint_names"]), 89)
        self.assertEqual(len(schema["skeleton"]["parents"]), 89)
        self.assertEqual(schema["skeleton"]["joint_names"][-1], "jaw")
        self.assertEqual(schema["foundation"]["license"], "Apache-2.0")

        # Holdout guard must fire immediately before loading any models or images.
        with self.assertRaises(PermissionError):
            fit_multiview_gnm_head_to_body("sanaa", [Path("nonexistent.jpg")])
        with self.assertRaises(PermissionError):
            fit_multiview_gnm_head_to_body("lev", [Path("nonexistent.jpg")])

    def test_gnm_body_adapter_rig89_jaw_factorization_and_parts(self):
        from thrum_pipeline.gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, DEFAULT_GNM_HEAD_NPZ, GNMBodyAdapter

        if not DEFAULT_GNM_BODY_NPZ.is_file():
            self.skipTest("Cached gnm_body_v4.npz not available")
        ad = GNMBodyAdapter()
        rig = ad.build_89_joint_rig()
        self.assertEqual(len(rig.joint_names), 89)
        self.assertEqual(rig.joint_names[rig.jaw_index], "jaw")
        self.assertLessEqual(rig.max_influences, 4)
        self.assertTrue(np.allclose(rig.weights.sum(axis=1), 1.0, atol=1e-6))

        # Rigid lower and upper dental arches
        lower_m = ad.vertex_groups["lower_teeth_and_gums"] > 0.5
        upper_m = ad.vertex_groups["upper_teeth_and_gums"] > 0.5
        head_idx = ad.control_joint_names.index("head")
        self.assertTrue(np.allclose(rig.weights[lower_m, rig.jaw_index], 1.0))
        self.assertTrue(np.allclose(rig.weights[upper_m, head_idx], 1.0))

        # Jaw factorization leaves 0.000 mm residual on rigid lower teeth
        drops = ad.expression_basis[:, lower_m, 1].mean(axis=1)
        jaw_mode = int(np.argmin(drops))
        psi = np.zeros(ad.expression_dim, dtype=np.float64)
        psi[jaw_mode] = 2.5
        jf = ad.factorize_jaw_from_expression(psi, rig=rig)
        self.assertGreater(float(np.linalg.norm(np.degrees(jf.jaw_rotvec_rad))), 5.0)
        self.assertEqual(float(np.max(np.abs(jf.residual_deltas[lower_m]))), 0.0)
        self.assertEqual(float(np.max(np.abs(jf.residual_deltas[upper_m]))), 0.0)

        # Contract part split covers all 37,000 quads with strict [0,1]^2 UVs
        parts = ad.split_parts(rig=rig)
        self.assertEqual(set(parts.keys()), {
            "Body", "EyeLeft", "EyeRight", "CorneaLeft", "CorneaRight",
            "UpperTeethGums", "LowerTeethGums", "Tongue",
        })
        self.assertEqual(sum(len(p.quads) for p in parts.values()), 37000)
        for p in parts.values():
            self.assertGreaterEqual(float(p.quad_uvs.min()), 0.0)
            self.assertLessEqual(float(p.quad_uvs.max()), 1.0)

        # Exact micron-level Head -> Body correspondence when gnm_head_v4.npz is cached
        if DEFAULT_GNM_HEAD_NPZ.is_file():
            hm, bm = ad.compute_head_correspondence(DEFAULT_GNM_HEAD_NPZ)
            self.assertGreater(len(hm), 14500)
            self.assertEqual(len(hm), len(np.unique(bm)))

    def test_openxr_driver_and_gnm_appearance_generators(self):
        from thrum_pipeline.appearance.gnm_appearance import (
            generate_gnm_eye_texture,
            generate_gnm_oral_textures,
            generate_gnm_regional_skin_maps,
        )
        from thrum_pipeline.gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter
        from thrum_pipeline.gnm.openxr_drive import DEFAULT_OPENXR_MAPPER_DIR, OpenXRBodyDriver

        # Eye texture centered strictly at (0.5, 0.5)
        eye_rgb, eye_r = generate_gnm_eye_texture(size=256, seed=1)
        self.assertEqual(eye_rgb.shape, (256, 256, 3))
        self.assertEqual(eye_r.shape, (256, 256))
        # Center pupil (128, 128) is dark; peripheral sclera (128, 30) is bright off-white
        self.assertLess(float(eye_rgb[128, 128].mean()), 20.0)
        self.assertGreater(float(eye_rgb[128, 30].mean()), 175.0)

        if DEFAULT_GNM_BODY_NPZ.is_file():
            ad = GNMBodyAdapter()
            parts = ad.split_parts()
            skin_maps = generate_gnm_regional_skin_maps(ad, parts["Body"], size=256, seed=1)
            self.assertEqual(skin_maps["normal"].shape, (256, 256, 3))
            self.assertEqual(skin_maps["roughness"].shape, (256, 256))
            oral = generate_gnm_oral_textures(
                ad, parts["UpperTeethGums"], parts["LowerTeethGums"], parts["Tongue"], size=256, seed=1
            )
            self.assertEqual(oral["teeth_gums_albedo"].shape, (256, 256, 3))
            self.assertEqual(oral["tongue_albedo"].shape, (256, 256, 3))

            if (DEFAULT_OPENXR_MAPPER_DIR / "model.tflite").is_file():
                drv = OpenXRBodyDriver()
                self.assertEqual(len(drv.openxr_names), 68)
                vec = drv.make_openxr_vector({"jaw_drop": 0.8, "tongue_out": 0.6})
                frame = drv.openxr_to_body_frame(vec, ad)
                rt = drv.pca_to_openxr(frame["pca_expression"])
                self.assertEqual(rt.shape, (68,))
                self.assertGreater(float(rt[drv.openxr_names.index("jaw_drop")]), 0.5)
                self.assertGreater(float(rt[drv.openxr_names.index("tongue_out")]), 0.4)

    def test_package_audit_companions_and_budget(self):
        from thrum_pipeline.verify.package_audit import (
            validate_garment_physics_companion,
            validate_hair_roots_npz,
            validate_soft_tissue_companion,
        )

        good_gp = {
            "garments": [
                {
                    "name": "KnitTop",
                    "layer_index": 2,
                    "coupling_mode": "loose_draped",
                    "density_kg_m2": 0.24,
                    "stretch_stiffness": 180.0,
                    "poisson_ratio": 0.28,
                    "bend_stiffness": 0.04,
                    "thickness_mm": 1.2,
                    "friction": 0.35,
                }
            ]
        }
        self.assertTrue(validate_garment_physics_companion(good_gp)["passed"])

        bad_gp = {"garments": [{"name": "Broken", "layer_index": 0, "coupling_mode": "invalid", "poisson_ratio": 0.7}]}
        self.assertFalse(validate_garment_physics_companion(bad_gp)["passed"])

        good_st = {
            "watertight_body": True,
            "regions": {
                "cheek": {"thickness": 0.012, "stiffness": 1200.0, "damping": 0.15, "sliding": 0.25},
                "thigh": {"thickness": 0.032, "stiffness": 900.0, "damping": 0.20, "sliding": 0.15},
            },
        }
        self.assertTrue(validate_soft_tissue_companion(good_st)["passed"])
        self.assertFalse(validate_soft_tissue_companion({"watertight_body": False})["passed"])

        with tempfile.TemporaryDirectory() as tmp:
            hr = Path(tmp) / "hair_roots.npz"
            np.savez(
                hr,
                tri_indices=np.array([10, 70000, 120000], dtype=np.uint32),
                barycentric=np.array([[0.3, 0.3, 0.4], [0.5, 0.25, 0.25], [1.0, 0.0, 0.0]], dtype=np.float32),
            )
            rep = validate_hair_roots_npz(hr)
            self.assertTrue(rep["passed"], rep)
            self.assertEqual(rep["root_count"], 3)

            hr_bad = Path(tmp) / "hair_roots_u16.npz"
            np.savez(hr_bad, tri_indices=np.array([1, 2], dtype=np.uint16))
            self.assertFalse(validate_hair_roots_npz(hr_bad)["passed"])

    def test_m3_lod_packager_and_clean_project_verifier(self):
        import bpy
        from thrum_pipeline.export.lod_packager import (
            build_m3_runtime_package,
            verify_clean_project_package,
        )

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src"
            out_dir = Path(tmp) / "pkg"
            src_dir.mkdir()
            src_glb = src_dir / "hero.glb"

            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.4)
            bpy.context.active_object.name = "Body"
            bpy.ops.export_scene.gltf(
                filepath=str(src_glb), export_format="GLB", export_yup=True, export_tangents=True
            )
            (src_dir / "NOTICE.txt").write_text("Apache-2.0\n", encoding="utf-8")

            pkg = build_m3_runtime_package(
                "test_subject",
                src_dir=src_dir,
                src_glb_name="hero.glb",
                out_dir=out_dir,
            )
            self.assertEqual(set(pkg["asset"]["lods"].keys()), {"lod0", "lod1", "lod2"})
            self.assertTrue((out_dir / "provenance.json").is_file())
            rep = verify_clean_project_package(out_dir)
            self.assertTrue(rep["passed"], rep)
            self.assertLessEqual(
                rep["lods"]["lod2"]["triangles"], rep["lods"]["lod0"]["triangles"]
            )


class TestLikenessVerificationSuite(unittest.TestCase):
    def test_foreground_mask_and_silhouette_contour(self):
        from thrum_pipeline.verify.likeness import extract_foreground_mask, measure_silhouette_contour

        img = np.full((256, 256, 3), 230, dtype=np.uint8)
        yy, xx = np.ogrid[:256, :256]
        circle = (xx - 128) ** 2 + (yy - 128) ** 2 <= 64**2
        img[circle] = [145, 105, 85]
        mask = extract_foreground_mask(img)
        self.assertGreater(float(np.logical_and(mask, circle).sum() / circle.sum()), 0.96)

        perfect = measure_silhouette_contour(circle, circle, reference_height_mm=240.0)
        self.assertAlmostEqual(perfect["iou"], 1.0, places=4)
        self.assertAlmostEqual(perfect["contour_p90_mm"], 0.0, places=4)

        shifted = (xx - 140) ** 2 + (yy - 128) ** 2 <= 64**2
        off = measure_silhouette_contour(circle, shifted, reference_height_mm=240.0)
        self.assertLess(off["iou"], 0.85)
        self.assertGreater(off["contour_p90_mm"], 10.0)

    def test_ray_lock_wiggle_room_and_drift_rejection(self):
        from thrum_pipeline.verify.likeness import evaluate_ray_lock_step

        before = {
            "front": {"silhouette": {"contour_median_mm": 0.4, "contour_p95_mm": 1.2}},
            "obliqueLeft": {"silhouette": {"contour_p90_mm": 8.5}},
        }
        # Small drift within calibrated wiggle room (<= 1.0 mm med, <= 2.5 mm p95) + real new-view gain passes
        after_good = {
            "front": {"silhouette": {"contour_median_mm": 0.9, "contour_p95_mm": 2.4}},
            "obliqueLeft": {"silhouette": {"contour_p90_mm": 3.2}},
        }
        good = evaluate_ray_lock_step(before, after_good, locked_views=["front"], new_view="obliqueLeft")
        self.assertTrue(good["passed"], good)
        self.assertGreater(good["new_view_p90_gain"], 5.0)

        # Breaking a locked front view beyond wiggle room (> 1.0 mm med or > 2.5 mm p95) fails
        after_broken = {
            "front": {"silhouette": {"contour_median_mm": 2.4, "contour_p95_mm": 5.9}},
            "obliqueLeft": {"silhouette": {"contour_p90_mm": 2.0}},
        }
        broken = evaluate_ray_lock_step(before, after_broken, locked_views=["front"], new_view="obliqueLeft")
        self.assertFalse(broken["passed"])
        self.assertGreaterEqual(len(broken["reasons"]), 2)

    def test_compare_against_poc_floor_catches_regression(self):
        from thrum_pipeline.verify.likeness import compare_against_floor

        poc = {
            "texel_density": {"face_px_per_mm_median": 7.09},
            "views": {
                "front": {
                    "landmarks": {"overall_shape_median_mm": 1.20},
                    "ear": {"glr_ear_shape_median_mm": 13.08},
                    "surface": {"fine_sharpness_ratio_median": 1.10},
                    "identity": {"perceptual_score": 0.82},
                }
            },
        }
        good_cand = {
            "texel_density": {"face_px_per_mm_median": 5.50},
            "views": {
                "front": {
                    "landmarks": {"overall_shape_median_mm": 1.45},
                    "ear": {"glr_ear_shape_median_mm": 13.20},
                    "surface": {"fine_sharpness_ratio_median": 1.02},
                    "identity": {"perceptual_score": 0.80},
                }
            },
        }
        bad_cand = {
            "texel_density": {"face_px_per_mm_median": 2.15},
            "views": {
                "front": {
                    "landmarks": {"overall_shape_median_mm": 2.43},
                    "ear": {"glr_ear_shape_median_mm": 14.50},
                    "surface": {"fine_sharpness_ratio_median": 0.85},
                    "identity": {"perceptual_score": 0.71},
                }
            },
        }
        self.assertTrue(compare_against_floor(good_cand, poc)["passed_poc_floor"])
        bad_res = compare_against_floor(bad_cand, poc)
        self.assertFalse(bad_res["passed_poc_floor"])
        self.assertGreaterEqual(len(bad_res["reasons"]), 3)

    def test_glb_texel_density_distinguishes_poc_and_m2(self):
        from thrum_pipeline.verify.likeness import measure_glb_texel_density

        poc_glb = ROOT / "web" / "public" / "characters" / "mara" / "lod0.glb"
        m2_glb = ROOT / "workspace" / "m2-full" / "mara" / "mara_m2.glb"
        if not (poc_glb.is_file() and m2_glb.is_file()):
            self.skipTest("Local POC or M2 Mara GLB not present")
        poc_td = measure_glb_texel_density(poc_glb)
        m2_td = measure_glb_texel_density(m2_glb)
        self.assertGreater(poc_td["face_px_per_mm_median"], 6.0)
        self.assertLess(m2_td["face_px_per_mm_median"], 2.5)


class TestRayLockedSculptPrimitives(unittest.TestCase):
    def test_differentiable_gnm_lbs_identity_diffusion_and_camera_parity(self):
        import torch
        from thrum_pipeline.sculpt.lbs_torch import (
            DifferentiableGNMBody,
            orbit_camera_basis,
            orbit_camera_basis_torch,
            rodrigues_batch,
        )

        # Rodrigues smooth near zero and orthogonal at large angles
        rv = torch.tensor([[0.0, 0.0, 0.0], [0.3, -0.5, 0.2]], dtype=torch.float32)
        R = rodrigues_batch(rv)
        np.testing.assert_allclose(R[0].numpy(), np.eye(3), atol=1e-6)
        np.testing.assert_allclose((R[1] @ R[1].T).numpy(), np.eye(3), atol=1e-5)

        # Differentiable torch orbit camera matches NumPy Blender orbit camera exactly
        tgt = np.array([0.02, -0.04, 1.55])
        np_cam = orbit_camera_basis(tgt, 45.0, 5.0, 0.80, 85.0, 384, 384)
        cpos, rv_c, uv_c, fv_c, fx, cx, cy = orbit_camera_basis_torch(
            torch.tensor(tgt, dtype=torch.float32),
            torch.tensor(np.deg2rad(45.0), dtype=torch.float32),
            torch.tensor(np.deg2rad(5.0), dtype=torch.float32),
            torch.tensor(0.80, dtype=torch.float32),
            85.0,
            384,
            384,
        )
        np.testing.assert_allclose(cpos.numpy(), np_cam["cam_pos"], atol=1e-5)
        np.testing.assert_allclose(rv_c.numpy(), np_cam["right"], atol=1e-5)
        np.testing.assert_allclose(uv_c.numpy(), np_cam["up"], atol=1e-5)
        np.testing.assert_allclose(fv_c.numpy(), np_cam["fwd"], atol=1e-5)

        # Differentiable GNMBody identity LBS + brush diffusion
        db = DifferentiableGNMBody()
        beta0 = torch.zeros(db.adapter.identity_dim, dtype=torch.float32)
        v0, j0 = db.evaluate_neutral(beta0)
        rv0 = torch.zeros((db.num_joints, 3), dtype=torch.float32)
        vp = db.pose_lbs(v0, j0, rv0)
        np.testing.assert_allclose(vp.numpy(), v0.numpy(), atol=1e-5)

        # Impulse diffusion reduces peak amplitude smoothly (cannot spike)
        imp = torch.zeros_like(v0)
        skin_idx = int(np.flatnonzero(db.skin_mask_np)[0])
        imp[skin_idx, 0] = 1.0
        sm = db.diffuse(imp, steps=8)
        self.assertLess(float(sm[skin_idx, 0].item()), 0.35)
        self.assertGreater(float(sm[:, 0].sum().item()), 0.5)

    def test_normal_depth_decoders_and_irls_calibration(self):
        from thrum_pipeline.sculpt.normal_depth import (
            calibrate_depth_irls,
            decode_depth_map,
            decode_normal_map,
        )

        # Flat front-facing normal map in Nano Banana convention (128, 128, 255) -> (0, 0, +1)
        flat_rgb = np.full((32, 32, 3), [128, 128, 255], dtype=np.uint8)
        n_flat = decode_normal_map(flat_rgb, blur_sigma=0.0)
        np.testing.assert_allclose(n_flat[16, 16], [0.0, 0.0, 1.0], atol=0.02)

        # Left-facing surface in Nano Banana convention (255, 128, 128) -> (-1, 0, 0)
        left_rgb = np.full((32, 32, 3), [255, 128, 128], dtype=np.uint8)
        n_left = decode_normal_map(left_rgb, blur_sigma=0.0)
        np.testing.assert_allclose(n_left[16, 16], [-1.0, 0.0, 0.0], atol=0.02)

        # Rainbow depth decode: red (0.8 m) is closer (larger value) than green (3.23 m)
        rain = np.zeros((16, 16, 3), dtype=np.uint8)
        rain[:, :8] = [255, 0, 0]
        rain[:, 8:] = [0, 255, 0]
        d_rain, is_gray = decode_depth_map(rain, blur_sigma=0.0)
        self.assertFalse(is_gray)
        self.assertGreater(float(d_rain[8, 4]), float(d_rain[8, 12]) + 2.0)

        # Grayscale depth decode + IRLS calibration recovers exact affine relation despite outliers
        rng = np.random.default_rng(42)
        d_obs = np.linspace(-2.0, -0.5, 400)
        z_true = 0.08 * d_obs - 0.72
        z_noisy = z_true.copy()
        z_noisy[:15] += 0.25  # 15 gross outliers
        a, b, q = calibrate_depth_irls(d_obs, z_noisy)
        self.assertGreater(q, 0.90)
        self.assertAlmostEqual(a, 0.08, delta=0.005)
        self.assertAlmostEqual(b, -0.72, delta=0.01)

        # Inverted depth map rejected when allow_negative_slope=False
        _, _, q_inv = calibrate_depth_irls(-d_obs, z_true, allow_negative_slope=False)
        self.assertEqual(q_inv, 0.0)


class TestSculptFidelitySuite(unittest.TestCase):
    def test_contour_normal_depth_metrics_and_regression_diff(self):
        from thrum_pipeline.verify.sculpt_fidelity import (
            compare_scorecards,
            measure_contour_fidelity,
            measure_depth_fidelity,
            measure_normal_fidelity,
        )

        # 1. Sub-pixel contour fidelity (px_per_mm = 2.0 => 10 px shift = 5.0 mm)
        yy, xx = np.ogrid[:200, :200]
        m_ref = ((xx - 100) ** 2 + (yy - 100) ** 2) <= 60**2
        m_shift = ((xx - 110) ** 2 + (yy - 100) ** 2) <= 60**2
        c_ok = measure_contour_fidelity(m_ref, m_ref, px_per_mm=2.0)
        self.assertAlmostEqual(c_ok["sil_iou"], 1.0, places=4)
        self.assertEqual(c_ok["contour_med_mm"], 0.0)

        c_bad = measure_contour_fidelity(m_ref, m_shift, px_per_mm=2.0)
        self.assertLess(c_bad["sil_iou"], 0.85)
        self.assertGreater(c_bad["contour_med_mm"], 2.5)

        # 2. Surface normal fidelity + auto-sign detection on a synthetic hemisphere
        nx = np.where(m_ref, (xx - 100) / 60.0, 0.0).astype(np.float32)
        ny = np.where(m_ref, -(yy - 100) / 60.0, 0.0).astype(np.float32)
        nz = np.where(m_ref, np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0)), 0.0).astype(np.float32)
        ren_norm = np.stack([nx, ny, nz], axis=-1)
        # Encode ref normal in Nano Banana (1-nx, 1+ny, 1+nz) convention
        ref_n_rgb = np.clip(
            np.stack([(1.0 - nx) * 127.5, (1.0 + ny) * 127.5, (1.0 + nz) * 127.5], axis=-1),
            0,
            255,
        ).astype(np.uint8)
        n_res, n_heat = measure_normal_fidelity(ref_n_rgb, ren_norm, m_ref, m_ref)
        self.assertLess(n_res["calibrated_normal_deg"], 1.5)
        self.assertEqual(n_heat.shape, (200, 200, 3))

        # 3. Calibrated relative depth fidelity on synthetic hemisphere
        ren_depth_m = np.where(m_ref, 1.0 - 0.08 * nz, np.nan).astype(np.float32)
        ref_d_gray = np.clip((nz * 220.0 + 20.0), 0, 255).astype(np.uint8)
        ref_d_rgb = np.stack([ref_d_gray, ref_d_gray, ref_d_gray], axis=-1)
        d_res, d_heat = measure_depth_fidelity(ref_d_rgb, ren_depth_m, ren_norm, m_ref, m_ref)
        self.assertGreater(d_res["depth_confidence"], 0.90)
        self.assertLess(d_res["depth_med_mm"], 0.8)
        self.assertEqual(d_heat.shape, (200, 200, 3))

        # 4. Scorecard regression diff catches contour/normal/GLR regressions cleanly
        base_sc = {
            "views": {
                "front": {
                    "contour": {"contour_med_mm": 0.30},
                    "normal": {"calibrated_normal_deg": 12.0},
                    "depth": {"depth_med_mm": 3.0},
                    "people": {"glr729_med_mm": 0.90},
                }
            }
        }
        good_sc = {
            "views": {
                "front": {
                    "contour": {"contour_med_mm": 0.40},
                    "normal": {"calibrated_normal_deg": 12.5},
                    "depth": {"depth_med_mm": 3.2},
                    "people": {"glr729_med_mm": 1.05},
                }
            }
        }
        bad_sc = {
            "views": {
                "front": {
                    "contour": {"contour_med_mm": 1.80},
                    "normal": {"calibrated_normal_deg": 18.0},
                    "depth": {"depth_med_mm": 6.5},
                    "people": {"glr729_med_mm": 2.40},
                }
            }
        }
        self.assertTrue(compare_scorecards(good_sc, base_sc)["passed_vs_baseline"])
        diff_bad = compare_scorecards(bad_sc, base_sc)
        self.assertFalse(diff_bad["passed_vs_baseline"])
        self.assertEqual(len(diff_bad["regressions"]), 4)

    def test_body_detail_aliasing_paint_edge_and_hotspot_diagnostics(self):
        import cv2
        from thrum_pipeline.verify.sculpt_fidelity import (
            audit_reference_normals,
            measure_detail_and_artifact_fidelity,
        )

        # Synthetic 300x500 full-body torso/knees silhouette (px_per_mm = 0.30)
        h, w = 500, 300
        yy, xx = np.indices((h, w), dtype=np.float32)
        mask = (yy >= 20) & (yy <= 480) & (np.abs(xx - 150.0) <= 65.0)
        # Smooth cylindrical normal + sharp anatomical patella bump in knee band (y in [320..380])
        nx = np.clip((xx - 150.0) / 80.0, -0.8, 0.8)
        bump = 0.38 * np.exp(-(((xx - 130.0) / 4.5) ** 2 + ((yy - 350.0) / 4.5) ** 2))
        nx_k = np.clip(nx + bump * (xx - 130.0) / 4.5, -0.95, 0.95)
        ny_k = np.clip(bump * (yy - 350.0) / 4.5, -0.95, 0.95)
        nz_k = np.sqrt(np.maximum(0.05, 1.0 - nx_k**2 - ny_k**2))
        n_ref = np.stack([nx_k, ny_k, nz_k], axis=-1)
        n_ref_rgb = np.clip(
            np.stack([(1.0 - n_ref[..., 0]) * 127.5, (1.0 + n_ref[..., 1]) * 127.5, (1.0 + n_ref[..., 2]) * 127.5], axis=-1),
            0,
            255,
        ).astype(np.uint8)
        n_ref_rgb[~mask] = 0

        # Reference RGB with cobalt-blue pelvic patch (y in [245..295]) and a sharp normal crease on its top edge
        ref_rgb = np.full((h, w, 3), [175, 130, 100], dtype=np.uint8)
        blue_zone = mask & (yy >= 245) & (yy <= 295)
        ref_rgb[blue_zone] = [55, 85, 210]
        n_contam = n_ref.copy()
        n_contam[mask & (yy >= 243) & (yy <= 247), 1] += 0.45
        n_contam /= np.maximum(1e-6, np.linalg.norm(n_contam, axis=-1, keepdims=True))
        n_contam_rgb = np.clip(
            np.stack([(1.0 - n_contam[..., 0]) * 127.5, (1.0 + n_contam[..., 1]) * 127.5, (1.0 + n_contam[..., 2]) * 127.5], axis=-1),
            0,
            255,
        ).astype(np.uint8)
        audit_bad = audit_reference_normals(ref_rgb, n_contam_rgb, mask, px_per_mm=0.30)
        self.assertTrue(audit_bad["pigment_audit"]["blue_pigment_detected"])
        self.assertTrue(audit_bad["pigment_audit"]["pelvic_crease_contaminated"])

        clay = np.full((h, w, 3), 160, dtype=np.uint8)

        # Case 1: Soapy washed-out mesh (no knee patella bump) -> caught as UNDER_CARVED on knees!
        n_soapy = np.stack([nx, np.zeros_like(nx), np.sqrt(np.maximum(0.05, 1.0 - nx**2))], axis=-1).astype(np.float32)
        det_soapy, _ = measure_detail_and_artifact_fidelity(
            ref_rgb, n_ref_rgb, clay, n_soapy, mask, mask, px_per_mm=0.30, scope="whole_body"
        )
        self.assertLess(det_soapy["regions"]["knees"]["relief_retention_ratio"], 0.62)
        self.assertTrue(any("UNDER_CARVED" in fl for fl in det_soapy["regions"]["knees"]["flags"]))

        # Case 2: Sawtooth aliasing ripple on bust + extra contour flap in axilla -> both caught immediately!
        n_saw = n_ref.copy().astype(np.float32)
        bust_strip = mask & (yy >= 145) & (yy <= 165) & (np.abs(xx - 150.0) < 40)
        checker = (((xx.astype(np.int32) + yy.astype(np.int32)) % 2) * 2 - 1).astype(np.float32)
        n_saw[bust_strip, 1] += 0.35 * checker[bust_strip]
        n_saw /= np.maximum(1e-6, np.linalg.norm(n_saw, axis=-1, keepdims=True))
        mask_flap = mask.copy()
        mask_flap[(yy >= 135) & (yy <= 170) & (xx >= 215) & (xx <= 228)] = True  # ~43 mm extra axilla flap
        det_saw, _ = measure_detail_and_artifact_fidelity(
            ref_rgb, n_ref_rgb, clay, n_saw, mask, mask_flap, px_per_mm=0.30, scope="whole_body"
        )
        self.assertTrue(any("SAWTOOTH_ALIASING" in fl for fl in det_saw["regions"]["bust"]["flags"]))
        self.assertGreater(det_saw["contour_max_spill_mm"], 20.0)
        self.assertTrue(any(h_["kind"] == "contour_extra_flap" for h_ in det_saw["top_contour_hotspots"]))


class TestSparseMultiresAndEyeLocks(unittest.TestCase):
    def test_catmull_clark_multires_uv_and_synthetic_bump_recovery(self):
        from thrum_pipeline.sculpt.multires_transfer import (
            match_multires_vertex_order,
            quad_corner_uv_grid,
        )
        from thrum_pipeline.sculpt.sparse_multires import (
            CameraModel,
            ViewSensor,
            catmull_clark_limit,
            catmull_clark_operator,
            compute_vertex_normals,
            quads_to_triangles,
            rasterize_triangle_id_and_depth,
            run_progressive_multires_sculpt,
            unit_vectors,
        )
        from thrum_pipeline.verify.likeness.camera_solve import extract_foreground_mask

        # 1. Closed quad sphere via 3x Catmull-Clark
        v = np.array(
            [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
            dtype=np.float64,
        )
        q = np.array(
            [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]],
            dtype=np.int32,
        )
        for _ in range(3):
            S, q = catmull_clark_operator(len(v), q, smooth=True)
            v = S @ v
        v = unit_vectors(v) * 0.12
        self.assertEqual(len(v), 386)
        self.assertEqual(len(q), 384)

        # Catmull-Clark limit preserves radial symmetry on sphere
        v_lim = catmull_clark_limit(v, q)
        self.assertEqual(v_lim.shape, v.shape)
        self.assertTrue(np.isfinite(v_lim).all())

        # Multires quad-corner UV roundtrip matches exact subdivided vertex IDs
        S1, q1 = catmull_clark_operator(len(v), q, smooth=True)
        uv_l1 = quad_corner_uv_grid(len(q), 1, cols=32).reshape(-1, 2).astype(np.float64) / 2.0
        mapped = match_multires_vertex_order(q, q1, 1, q1.ravel(), uv_l1, S1.shape[0], cols=32)
        np.testing.assert_array_equal(mapped, np.arange(S1.shape[0], dtype=np.int32))

        # 2. Synthetic 3D bump recovery with 0 inverted triangles
        n_sp = unit_vectors(v)
        bump = 0.012 * np.exp(-((v[:, 0] / 0.045) ** 2 + ((v[:, 2] - 0.01) / 0.045) ** 2)) * (v[:, 1] < -0.02)
        v_gt = v + n_sp * bump[:, None]
        sensors = []
        tris = quads_to_triangles(q)
        vn_gt = compute_vertex_normals(v_gt, q)
        for name, az in (("front", 0.0), ("right", -90.0), ("left", 90.0)):
            cam = CameraModel.from_orbit_dict(
                {"target_blender_m": [0, 0, 0], "azimuth_deg": az, "elevation_deg": 0.0, "distance_m": 0.9, "focal_mm": 85.0},
                width=192,
                height=192,
            )
            tbuf, zbuf = rasterize_triangle_id_and_depth(v_gt, tris, cam)
            mask = tbuf >= 0
            n_img = np.zeros((192, 192, 3), dtype=np.float64)
            n_img[..., 2] = 1.0
            ys, xs = np.nonzero(mask)
            tv = tris[tbuf[ys, xs]]
            nw = unit_vectors(vn_gt[tv[:, 0]] + vn_gt[tv[:, 1]] + vn_gt[tv[:, 2]])
            n_img[ys, xs] = unit_vectors(cam.world_normals_to_cam(nw))
            sensors.append(ViewSensor(name, cam, mask, normal_cam=n_img, depth_near=np.where(mask, -zbuf, -2.0)))

        bump_mask = bump > 0.002
        err_before = float(np.median(np.linalg.norm(v[bump_mask] - v_gt[bump_mask], axis=1) * 1000.0))
        res = run_progressive_multires_sculpt(v, q, sensors, levels=1)
        err_after = float(np.median(np.linalg.norm(res[0].vertices[bump_mask] - v_gt[bump_mask], axis=1) * 1000.0))
        self.assertLess(err_after, err_before * 0.70)
        self.assertEqual(res[0].inverted_tris, 0)
        self.assertEqual(res[1].inverted_tris, 0)
        self.assertGreater(res[0].view_metrics["front"]["iou"], 0.97)
        self.assertLess(res[0].view_metrics["front"]["normal_deg_p50"], 4.0)

        # 3. Semantic multi-class mask extraction (non-binary class IDs on black background)
        sem_mask = np.zeros((64, 64), dtype=np.uint8)
        sem_mask[12:52, 16:48] = 80  # class ID < 127!
        sem_mask[20:30, 24:40] = 110
        dummy_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        fg = extract_foreground_mask(dummy_rgb, explicit_mask=sem_mask)
        self.assertGreater(float(fg.mean()), 0.25)

    def test_sequential_perspective_lock_never_breaks_front_view(self):
        from thrum_pipeline.sculpt.sparse_multires import (
            CameraModel,
            ViewSensor,
            catmull_clark_operator,
            compute_vertex_normals,
            quads_to_triangles,
            rasterize_triangle_id_and_depth,
            run_sequential_perspective_lock_sculpt,
            unit_vectors,
        )

        # Build closed quad sphere (386 verts)
        v = np.array(
            [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
            dtype=np.float64,
        )
        q = np.array(
            [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]],
            dtype=np.int32,
        )
        for _ in range(3):
            S, q = catmull_clark_operator(len(v), q, smooth=True)
            v = S @ v
        v = unit_vectors(v) * 0.12
        tris = quads_to_triangles(q)

        # Ground truth for FRONT view (front bump) vs deliberately conflicting BACK/SIDE bumps
        n_sp = unit_vectors(v)
        v_front_gt = v + n_sp * (0.014 * np.exp(-((v[:, 0] / 0.04) ** 2 + (v[:, 2] / 0.04) ** 2)) * (v[:, 1] < -0.02))[:, None]
        v_side_gt = v_front_gt + np.array([[0.0, -0.008, 0.0]]) * (v[:, 1] < 0.0)[:, None]  # deeper profile
        v_back_gt = v + n_sp * (0.015 * np.exp(-((v[:, 0] / 0.05) ** 2 + (v[:, 2] / 0.05) ** 2)) * (v[:, 1] > 0.02))[:, None]

        def _make_sensor(name: str, az: float, v_tgt: np.ndarray) -> ViewSensor:
            cam = CameraModel.from_orbit_dict(
                {"camera_mode": "ortho", "target_blender_m": [0, 0, 0], "azimuth_deg": az, "elevation_deg": 0.0, "distance_m": 1.2, "ortho_scale_m": 0.34},
                width=160,
                height=160,
            )
            vn = compute_vertex_normals(v_tgt, q)
            tbuf, zbuf = rasterize_triangle_id_and_depth(v_tgt, tris, cam)
            mask = tbuf >= 0
            n_img = np.zeros((160, 160, 3), dtype=np.float64)
            n_img[..., 2] = 1.0
            ys, xs = np.nonzero(mask)
            tv = tris[tbuf[ys, xs]]
            nw = unit_vectors(vn[tv[:, 0]] + vn[tv[:, 1]] + vn[tv[:, 2]])
            n_img[ys, xs] = unit_vectors(cam.world_normals_to_cam(nw))
            return ViewSensor(name, cam, mask, normal_cam=n_img, depth_near=np.where(mask, -zbuf, -2.0))

        s_front = _make_sensor("front", 0.0, v_front_gt)
        s_west = _make_sensor("west", 90.0, v_side_gt)
        s_back = _make_sensor("back", 180.0, v_back_gt)

        res, audit = run_sequential_perspective_lock_sculpt(v, q, [s_front], [s_west], [s_back], levels=0)
        self.assertEqual(res[0].inverted_tris, 0)
        self.assertEqual(audit["mode"], "sequential_perspective_lock")
        # Adding west & back MUST NOT break the locked front silhouette or front normals!
        self.assertLessEqual(audit["front_normal_drift_deg"], 1.5)
        self.assertGreaterEqual(audit["front_iou_drift"], -0.015)
        self.assertTrue(audit["lock_preserved"])

    def test_eye_globe_sphere_fit_and_wet_edge_strip_on_gnm(self):
        from thrum_pipeline.gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter
        from thrum_pipeline.sculpt.eye_locks import (
            build_lacrimal_wet_edge_strip,
            extract_ordered_eyelid_rim,
            fit_eye_globe_sphere,
        )
        from thrum_pipeline.sculpt.people_locks import extract_gnm_skin_submesh, gnm_yup_to_blender_zup_np

        if not DEFAULT_GNM_BODY_NPZ.is_file():
            self.skipTest("GNM Body v4 NPZ not cached")
        adapter = GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)
        full_bl = gnm_yup_to_blender_zup_np(adapter.template_vertices)
        sub = extract_gnm_skin_submesh(adapter, adapter.template_vertices)

        e_mask = (adapter.vertex_groups["left_eye"] > 0.5) & (adapter.vertex_groups["eye_interiors"] > 0.5)
        center, radius = fit_eye_globe_sphere(full_bl[e_mask])
        self.assertGreater(radius, 0.009)
        self.assertLess(radius, 0.015)

        rim = extract_ordered_eyelid_rim(sub.verts_bl, sub.quads, sub.groups, center, side="left")
        self.assertGreaterEqual(len(rim), 16)

        strip = build_lacrimal_wet_edge_strip(sub.verts_bl[rim], center, radius, side="left")
        self.assertEqual(strip["vertices_bl"].shape, (4 * len(rim), 3))
        self.assertEqual(strip["quads"].shape, (3 * len(rim), 4))
        self.assertTrue(np.isfinite(strip["vertices_bl"]).all())
        self.assertGreaterEqual(float(strip["uvs"].min()), 0.0)
        self.assertLessEqual(float(strip["uvs"].max()), 1.0)

    def test_dec18_multiview_shell_sculpt_recovers_3d_shape_without_foldovers(self):
        from thrum_pipeline.sculpt.multiview_shell import run_dec18_multiview_shell_sculpt
        from thrum_pipeline.sculpt.sparse_multires import (
            CameraModel,
            ViewSensor,
            catmull_clark_operator,
            compute_vertex_normals,
            quads_to_triangles,
            rasterize_triangle_id_and_depth,
            unit_vectors,
        )

        # Closed quad sphere (386 verts)
        v = np.array(
            [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
            dtype=np.float64,
        )
        q = np.array(
            [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]],
            dtype=np.int32,
        )
        for _ in range(3):
            S, q = catmull_clark_operator(len(v), q, smooth=True)
            v = S @ v
        v = unit_vectors(v) * 0.12
        tris = quads_to_triangles(q)

        # Ground truth: sphere shifted +8mm along Y (depth) + front bump + back bump
        n_sp = unit_vectors(v)
        v_gt = v + np.array([[0.0, 0.008, 0.0]])
        v_gt = v_gt + n_sp * (0.007 * np.exp(-((v[:, 0] / 0.04) ** 2 + (v[:, 2] / 0.04) ** 2)) * (v[:, 1] < -0.02))[:, None]
        vn_gt = compute_vertex_normals(v_gt, q)

        sensors = []
        for name, az in (("front", 0.0), ("west", 90.0), ("east", -90.0), ("back", 180.0)):
            cam = CameraModel.from_orbit_dict(
                {"camera_mode": "ortho", "target_blender_m": [0, 0, 0], "azimuth_deg": az, "elevation_deg": 0.0, "distance_m": 1.2, "ortho_scale_m": 0.34},
                width=160,
                height=160,
            )
            tbuf, zbuf = rasterize_triangle_id_and_depth(v_gt, tris, cam)
            mask = tbuf >= 0
            n_img = np.zeros((160, 160, 3), dtype=np.float64)
            n_img[..., 2] = 1.0
            ys, xs = np.nonzero(mask)
            tv = tris[tbuf[ys, xs]]
            nw = unit_vectors(vn_gt[tv[:, 0]] + vn_gt[tv[:, 1]] + vn_gt[tv[:, 2]])
            n_img[ys, xs] = unit_vectors(cam.world_normals_to_cam(nw))
            sensors.append(ViewSensor(name, cam, mask, normal_cam=n_img, depth_near=np.where(mask, -zbuf, -2.0)))

        err_before = float(np.median(np.linalg.norm(v - v_gt, axis=1) * 1000.0))
        res, audit = run_dec18_multiview_shell_sculpt(
            v, q, sensors, front_sensor=sensors[0], levels=1
        )
        err_after = float(np.median(np.linalg.norm(res[0].vertices - v_gt, axis=1) * 1000.0))
        self.assertEqual(audit["mode"], "dec18_multiview")
        self.assertEqual(res[0].inverted_tris, 0)
        self.assertEqual(res[1].inverted_tris, 0)
        self.assertLess(err_after, err_before * 0.55)

    def test_audit_360_surface_damage_catches_back_crater_and_passes_clean_mesh(self):
        import tempfile
        import trimesh
        from PIL import Image
        from thrum_pipeline.sculpt.people_locks import blender_zup_to_gnm_yup_np
        from thrum_pipeline.sculpt.sparse_multires import (
            CameraModel,
            catmull_clark_operator,
            compute_vertex_normals,
            quads_to_triangles,
            rasterize_triangle_id_and_depth,
            unit_vectors,
        )
        from thrum_pipeline.verify.sculpt_fidelity.body_diagnostics import audit_360_surface_damage

        # High-res closed sphere (~1.5k verts) scaled to torso size
        v = np.array(
            [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
            dtype=np.float64,
        )
        q = np.array(
            [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]],
            dtype=np.int32,
        )
        for _ in range(4):
            S, q = catmull_clark_operator(len(v), q, smooth=True)
            v = S @ v
        v = unit_vectors(v) * 0.35 + np.array([[0.0, 0.0, 1.0]])
        tris = quads_to_triangles(q)

        # Damaged sphere: severe high-frequency melting-wax craters ONLY on the BACK (+Y > 0.15)
        n_sp = unit_vectors(v - np.array([[0.0, 0.0, 1.0]]))
        back_patch = (v[:, 1] > 0.12) & (np.abs(v[:, 0]) < 0.22) & (np.abs(v[:, 2] - 1.0) < 0.22)
        crater = np.where(
            back_patch,
            0.038 * np.sin(v[:, 0] * 32.0) * np.cos((v[:, 2] - 1.0) * 32.0),
            0.0,
        )
        v_dmg = v + n_sp * crater[:, None]

        # Also build a smooth regional tilt sphere on FRONT (low high-frequency roughness, ~15deg smooth normal tilt)
        front_tilt_w = np.exp(-(((v[:, 0] - 0.08) / 0.10) ** 2 + ((v[:, 2] - 1.05) / 0.10) ** 2)) * (v[:, 1] < -0.10)
        v_tilt = v + n_sp * (0.032 * front_tilt_w)[:, None]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_glb = td_p / "base.glb"
            dmg_glb = td_p / "dmg.glb"
            tilt_glb = td_p / "tilt.glb"
            trimesh.Trimesh(vertices=blender_zup_to_gnm_yup_np(v), faces=tris, process=False).export(str(base_glb))
            trimesh.Trimesh(vertices=blender_zup_to_gnm_yup_np(v_dmg), faces=tris, process=False).export(str(dmg_glb))
            trimesh.Trimesh(vertices=blender_zup_to_gnm_yup_np(v_tilt), faces=tris, process=False).export(str(tilt_glb))

            views = []
            vn_clean = compute_vertex_normals(v, q)
            for name, az in (("front", 0.0), ("back", 180.0)):
                cam_d = {
                    "camera_mode": "ortho",
                    "target_blender_m": [0.0, 0.0, 1.0],
                    "azimuth_deg": az,
                    "elevation_deg": 0.0,
                    "distance_m": 2.5,
                    "ortho_scale_m": 0.95,
                }
                cam = CameraModel.from_orbit_dict(cam_d, width=256, height=256)
                tbuf, _ = rasterize_triangle_id_and_depth(v, tris, cam)
                mask = tbuf >= 0
                n_img = np.zeros((256, 256, 3), dtype=np.float64)
                n_img[..., 2] = 1.0
                ys, xs = np.nonzero(mask)
                tv = tris[tbuf[ys, xs]]
                nw = unit_vectors(vn_clean[tv[:, 0]] + vn_clean[tv[:, 1]] + vn_clean[tv[:, 2]])
                n_img[ys, xs] = unit_vectors(cam.world_normals_to_cam(nw))
                n_rgb = np.clip((n_img + 1.0) * 127.5, 0, 255).astype(np.uint8)
                n_rgb[~mask] = 0
                p_img = np.where(mask[..., None], np.array([180, 180, 180], dtype=np.uint8), np.array([255, 255, 255], dtype=np.uint8))
                ip, npth, mpth = td_p / f"{name}.png", td_p / f"{name}_n.png", td_p / f"{name}_m.png"
                Image.fromarray(p_img).save(ip)
                Image.fromarray(n_rgb).save(npth)
                Image.fromarray((mask.astype(np.uint8) * 255)).save(mpth)
                views.append({
                    "view_name": name,
                    "camera": cam_d,
                    "image_path": str(ip),
                    "normal_path": str(npth),
                    "mask_path": str(mpth),
                })

            clean_rep = audit_360_surface_damage(base_glb, base_glb, views, work_res=256)
            self.assertTrue(clean_rep["passed"], clean_rep)

            # 1. Back craters caught cleanly
            dmg_rep = audit_360_surface_damage(
                base_glb, dmg_glb, views, work_res=256, out_hotspot_sheet_path=td_p / "hs.png"
            )
            self.assertFalse(dmg_rep["passed"])
            self.assertTrue(dmg_rep["per_view_damage"]["back"]["flagged"])
            self.assertFalse(dmg_rep["per_view_damage"]["front"]["flagged"])
            self.assertTrue((td_p / "hs.png").is_file())

            # 2. Smooth low-frequency Front tilt caught by spatially blind worst-patch scan (even with base_glb=None!)
            tilt_rep = audit_360_surface_damage(None, tilt_glb, [views[0]], work_res=256)
            self.assertFalse(tilt_rep["passed"], tilt_rep)
            self.assertTrue(tilt_rep["per_view_damage"]["front"]["flagged"])
            self.assertGreater(tilt_rep["per_view_damage"]["front"]["worst_patch_deg"], 6.5)

    def test_extract_foreground_mask_preserves_finger_gaps_and_webbing_gate_catches_webbed_mask(self):
        from thrum_pipeline.verify.likeness.camera_solve import extract_foreground_mask
        from thrum_pipeline.verify.sculpt_fidelity.body_diagnostics import audit_mask_webbing

        # Synthetic studio white photo with a palm + 4 fingers separated by narrow 4px gaps
        # (including a 1px soft grey anti-aliased pinch near the fingertip of gap #1!)
        img = np.full((240, 240, 3), 252, dtype=np.uint8)
        skin = np.array([175, 128, 102], dtype=np.uint8)
        # Palm
        img[130:210, 70:170] = skin
        # 4 fingers separated by 4px white gaps
        for x0 in (74, 98, 122, 146):
            img[45:135, x0 : x0 + 20] = skin
        # Anti-aliased light neutral shadow pinch (luma=228, chroma=0) across gap 1 near fingertip
        img[52:54, 94:98] = np.array([228, 228, 228], dtype=np.uint8)
        # Tiny 2x2 white catchlight inside palm (should stay filled as foreground)
        img[165:167, 118:120] = np.array([250, 250, 250], dtype=np.uint8)

        clean_mask = extract_foreground_mask(img)
        # All 3 inter-finger white gaps must remain open background (False)!
        self.assertFalse(bool(clean_mask[90, 96]), "Gap between finger 1 & 2 was webbed!")
        self.assertFalse(bool(clean_mask[90, 120]), "Gap between finger 2 & 3 was webbed!")
        self.assertFalse(bool(clean_mask[90, 144]), "Gap between finger 3 & 4 was webbed!")
        # Tiny 2x2 specular inside palm must remain filled foreground (True)
        self.assertTrue(bool(clean_mask[166, 119]))

        # Clean mask passes the webbed-gap diagnostic gate
        rep_clean = audit_mask_webbing(img, clean_mask, min_pocket_px=12)
        self.assertTrue(rep_clean["passed"], rep_clean)

        # Artificially webbed mask (closing the gaps between fingers) must FAIL loudly!
        webbed_mask = clean_mask.copy()
        webbed_mask[70:132, 94:98] = True
        webbed_mask[70:132, 118:122] = True
        rep_web = audit_mask_webbing(img, webbed_mask, min_pocket_px=12)
        self.assertFalse(rep_web["passed"], rep_web)
        self.assertGreaterEqual(rep_web["pocket_count"], 2)
        self.assertGreater(rep_web["largest_pocket_px"], 100)


if __name__ == "__main__":
    unittest.main()
