"""Unit tests for the unified empirical sculpt audit & forensics CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from thrum_pipeline.sculpt.people_locks import gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    compute_vertex_normals,
    rasterize_triangle_id_and_depth,
    unit_vectors,
)
from thrum_pipeline.verify.sculpt_fidelity.audit_cli import (
    audit_mesh_health_and_nyquist,
    main as audit_cli_main,
    run_sculpt_audit,
)


def _make_sphere_fixture(tmpdir: Path, *, subdivisions: int = 4, ridge_amp_m: float = 0.0) -> tuple[Path, Path, Path, Path]:
    """Create a clean sphere GLB (optionally with an injected horizontal scar ridge) + exact front reference maps."""
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=0.12)
    verts = np.asarray(sphere.vertices, dtype=np.float64).copy()
    faces = np.asarray(sphere.faces, dtype=np.int32)

    # Render clean reference maps from the un-scarred sphere
    v_bl_ref = gnm_yup_to_blender_zup_np(verts)
    vn_ref = compute_vertex_normals(v_bl_ref, faces)
    cam_d = {
        "camera_mode": "ortho",
        "azimuth_deg": 0.0,
        "elevation_deg": 0.0,
        "distance_m": 2.0,
        "ortho_scale_m": 0.32,
        "target_blender_m": [0.0, 0.0, 0.0],
        "width": 320,
        "height": 320,
    }
    cam = CameraModel.from_orbit_dict(cam_d, width=320, height=320)
    tb, z = rasterize_triangle_id_and_depth(v_bl_ref, faces, cam)
    hit = tb >= 0
    sn = np.zeros((320, 320, 3), dtype=np.float32)
    ys, xs = np.nonzero(hit)
    from thrum_pipeline.verify.sculpt_fidelity.audit_cli import _barycentric_phong_normals_cam
    sn[ys, xs] = _barycentric_phong_normals_cam(v_bl_ref, faces, vn_ref, cam, tb[ys, xs], ys, xs)

    views_dir = tmpdir / "views"
    maps_dir = tmpdir / "maps"
    views_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)

    # Fake photo (shaded grey sphere on white studio background)
    l_dir = unit_vectors(np.array([[0.3, 0.4, 0.85]]))[0]
    lit = np.clip(np.sum(sn * l_dir[None, None, :], axis=-1) * 0.75 + 0.2, 0.05, 1.0)
    rgb = np.where(hit[..., None], (lit[..., None] * np.array([210, 205, 200])).astype(np.uint8), 255).astype(np.uint8)
    Image.fromarray(rgb).save(views_dir / "front.png")
    Image.fromarray((hit.astype(np.uint8) * 255)).save(maps_dir / "front_mask.png")
    n_rgb = np.clip((sn + 1.0) * 127.5, 0, 255).astype(np.uint8)
    n_rgb[~hit] = 0
    Image.fromarray(n_rgb).save(maps_dir / "front_normal.png")

    cams_path = tmpdir / "solved_cameras.json"
    cams_path.write_text(json.dumps({"views": {"front": {"camera": cam_d}}}, indent=2))

    # Apply optional sharp scar ridge across lower front of sphere (mimics throat/chin scar)
    if ridge_amp_m != 0.0:
        # glTF Y-up: front is +Z, chin/lower face is Y in [-0.075, -0.025]
        front_band = (verts[:, 2] > 0.03) & (np.abs(verts[:, 1] + 0.045) < 0.012)
        wave = np.sin((verts[front_band, 1] + 0.045) / 0.003 * np.pi)
        verts[front_band, 2] += ridge_amp_m * wave

    mesh_out = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh_path = tmpdir / f"sphere_r{int(round(ridge_amp_m * 1e5))}.glb"
    mesh_out.export(mesh_path)
    return mesh_path, cams_path, views_dir, maps_dir


class TestSculptAuditCLI(unittest.TestCase):
    def test_nyquist_fails_coarse_mesh(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # subdivisions=2 on r=0.12m gives ~30mm edges -> must fail max_head_edge_mm=1.35
            coarse_glb, _, _, _ = _make_sphere_fixture(p, subdivisions=2)
            res = audit_mesh_health_and_nyquist(coarse_glb, scope="head", check_contacts=False)
            self.assertFalse(res["passed"])
            self.assertTrue(any("head_face_edge_med" in c for c in res["failed_checks"]))

    def test_clean_passes_and_scar_ridge_fails_and_traces(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            clean_glb, cams, views_dir, maps_dir = _make_sphere_fixture(p, subdivisions=4, ridge_amp_m=0.0)
            scar_glb, _, _, _ = _make_sphere_fixture(p, subdivisions=4, ridge_amp_m=0.008)

            # Relax Nyquist slightly for fast icosphere(subdiv=4) (~9mm edges) so we isolate surface/turn gates
            thr = {"max_head_edge_mm": 12.0}
            rep_clean = run_sculpt_audit(
                clean_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                out_dir=p / "out_clean",
                scope="head",
                work_res=320,
                check_contacts=False,
                thresholds=thr,
            )
            self.assertTrue(rep_clean["passed"], f"Expected clean sphere to pass, got {rep_clean['failed_checks']}")
            self.assertTrue((p / "out_clean" / "audit_regions_zoom.png").is_file())

            # Now audit scarred sphere + trace across [clean_glb -> scar_glb]
            rep_scar = run_sculpt_audit(
                scar_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                locked_mesh=clean_glb,
                locked_views=["front"],
                trace_steps=[clean_glb, scar_glb],
                out_dir=p / "out_scar",
                scope="head",
                work_res=320,
                check_contacts=False,
                thresholds=thr,
            )
            self.assertFalse(rep_scar["passed"])
            # Must catch BOTH abrupt turn / striping / regional error AND locked-view drift
            self.assertFalse(rep_scar["locked_views"]["passed"])
            chin_r = rep_scar["regional_turns"]["front"]["regions"]["lips_chin_throat"]
            self.assertFalse(chin_r["passed"])
            self.assertGreater(chin_r["abrupt_flat_gt20_pct"], 2.5)
            # Sub-step tracer must blame the exact scarred step!
            trace_patches = rep_scar["substep_trace"]["patches"]
            self.assertTrue(any(tp["largest_regression_step"] == scar_glb.stem for tp in trace_patches))
            self.assertTrue((p / "out_scar" / "audit_substep_trace.png").is_file())

    def test_corduroy_striping_fails_hf_excess(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            clean_glb, cams, views_dir, maps_dir = _make_sphere_fixture(p, subdivisions=5, ridge_amp_m=0.0)
            mesh = trimesh.load(clean_glb, force="mesh")
            verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
            faces = np.asarray(mesh.faces, dtype=np.int32)
            # Inject fine marching-cubes-like vertical corduroy striping across the front face
            front = verts[:, 2] > 0.02
            verts[front, 2] += 0.0008 * np.sin(verts[front, 0] * (2.0 * np.pi / 0.009))
            stripe_glb = p / "sphere_striped.glb"
            trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(stripe_glb)

            rep = run_sculpt_audit(
                stripe_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                out_dir=p / "out_striped",
                scope="head",
                work_res=320,
                check_contacts=False,
                thresholds={"max_head_edge_mm": 12.0},
            )
            self.assertFalse(rep["passed"])
            face_r = rep["regional_turns"]["front"]["regions"]["full_face"]
            self.assertFalse(face_r["passed"])
            self.assertGreater(face_r["hf_excess_deg"], 1.6)
            self.assertGreater(face_r["hf_ripple_pct"], 4.0)

    def test_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            scar_glb, cams, views_dir, maps_dir = _make_sphere_fixture(p, subdivisions=4, ridge_amp_m=0.008)
            # Gate failure returns exit code 2
            rc_fail = audit_cli_main(
                [
                    "--mesh", str(scar_glb),
                    "--cameras", str(cams),
                    "--views-dir", str(views_dir),
                    "--maps-dir", str(maps_dir),
                    "--views", "front",
                    "--scope", "head",
                    "--work-res", "320",
                    "--skip-contacts",
                ]
            )
            self.assertEqual(rc_fail, 2)
            # --no-gate returns exit code 0
            rc_diag = audit_cli_main(
                [
                    "--mesh", str(scar_glb),
                    "--cameras", str(cams),
                    "--views-dir", str(views_dir),
                    "--maps-dir", str(maps_dir),
                    "--views", "front",
                    "--scope", "head",
                    "--work-res", "320",
                    "--skip-contacts",
                    "--no-gate",
                ]
            )
            self.assertEqual(rc_diag, 0)
            # Missing mesh returns exit code 1
            rc_err = audit_cli_main(
                [
                    "--mesh", str(p / "does_not_exist.glb"),
                    "--cameras", str(cams),
                    "--views-dir", str(views_dir),
                    "--maps-dir", str(maps_dir),
                ]
            )
            self.assertEqual(rc_err, 1)


if __name__ == "__main__":
    unittest.main()
