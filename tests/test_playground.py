"""Offline unit & API tests for the Thrum Character Creation Playground."""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

os.environ["THRUM_OFFLINE"] = "1"

from thrum_pipeline.playground.models import VIEWS_10
from thrum_pipeline.playground.prompt_engine import ReferenceBinding, compile_prompt
from thrum_pipeline.playground.providers import MiniMaxH3RunPodProvider
from thrum_pipeline.playground.server import create_app
from thrum_pipeline.playground.storage import PlaygroundStore


def _make_png_bytes(size=(128, 128), color=(140, 95, 75)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class PlaygroundTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = PlaygroundStore(Path(self.tmp.name) / "playground")
        self.app = create_app(store=self.store)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _wait_job(self, job_id: str, timeout: float = 15.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            r = self.client.get(f"/api/jobs/{job_id}")
            self.assertEqual(r.status_code, 200)
            job = r.json()["job"]
            if job["status"] in ("done", "error"):
                return job
            time.sleep(0.05)
        self.fail(f"Job {job_id} timed out")

    def test_holdout_protection(self) -> None:
        for holdout in ("sanaa", "lev"):
            r = self.client.post("/api/projects", json={"title": holdout.title(), "char_id": holdout})
            self.assertEqual(r.status_code, 400)
            self.assertIn("holdout", r.json()["detail"].lower())

    def test_prompt_compiler_h3_vs_nano_banana(self) -> None:
        proj = self.store.create("Nadia", preset_id="mara_inspired")
        bindings = [
            ReferenceBinding(role="pose_guide", label="Front-L Guide", path="/tmp/mono_front_west.png"),
            ReferenceBinding(role="anchor_front", label="Front Anchor", path="/tmp/front.png"),
            ReferenceBinding(role="anchor_west", label="West Anchor", path="/tmp/west.png"),
            ReferenceBinding(role="face", label="Portrait Ref", path="/tmp/face.png"),
        ]
        h3 = compile_prompt(
            proj,
            stage="turnaround",
            view_id="front_west",
            provider_id="minimax_h3",
            coverage_mode="unobstructed_anatomy",
            reference_bindings=bindings,
            supports_native_negative=False,
        )
        self.assertEqual(h3.provider_style, "minimax_h3")
        self.assertIn("<Picture 1>", h3.positive)
        self.assertIn("<Subject 1>", h3.positive)
        self.assertIn("halfway between the two anchor angles (front and west)", h3.positive)
        self.assertIn("bald hairless scalp", h3.positive)

        nb = compile_prompt(
            proj,
            stage="turnaround",
            view_id="front_west",
            provider_id="nano_banana",
            coverage_mode="feathered_blue_pigment",
            reference_bindings=bindings,
            supports_native_negative=False,
        )
        self.assertEqual(nb.provider_style, "nano_banana")
        self.assertIn("Image 1", nb.positive)
        self.assertIn("cobalt-blue feathered", nb.positive)
        self.assertIn("Strictly avoid:", nb.positive)

        custom = compile_prompt(
            proj,
            stage="explore",
            framing="portrait",
            provider_id="custom_http",
            supports_native_negative=True,
        )
        self.assertTrue(bool(custom.negative))
        self.assertNotIn("Strictly avoid:", custom.positive)

    def test_minimax_h3_graph_builder(self) -> None:
        prov = MiniMaxH3RunPodProvider()
        graph = prov._build_api_graph(
            prompt_text="Test prompt",
            uploaded_names=["mono_front.png", "face.png"],
            width=2240,
            height=3328,
            seed=4242,
            steps=6,
            sampler_kind="lcm",
            s_noise=1.1,
        )
        cond = graph["20"]
        self.assertEqual(cond["class_type"], "MiniMaxH3ImageConditioning")
        self.assertIn("images.image_1", cond["inputs"])
        self.assertIn("images.image_2", cond["inputs"])
        self.assertEqual(graph["21"]["inputs"]["noise_seed"], 4242)
        self.assertEqual(graph["23"]["class_type"], "SamplerLCM")

    def test_end_to_end_character_journey(self) -> None:
        # 1. Bootstrap
        boot = self.client.get("/api/bootstrap")
        self.assertEqual(boot.status_code, 200)
        bdata = boot.json()
        self.assertEqual(len(bdata["views_10"]), 10)
        self.assertGreaterEqual(len(bdata["providers"]), 5)

        # 2. Create character project
        cr = self.client.post("/api/projects", json={"title": "Kira Test", "preset_id": "ren_inspired"})
        self.assertEqual(cr.status_code, 200)
        cid = cr.json()["id"]

        # Switch to offline Studio Simulator
        up = self.client.put(f"/api/projects/{cid}", json={"active_provider": "mock_studio", "seed": 7777, "seed_locked": True})
        self.assertEqual(up.status_code, 200)

        # 3. Upload a face reference image
        ref_r = self.client.post(
            f"/api/projects/{cid}/references",
            files={"file": ("face_ref.png", _make_png_bytes(), "image/png")},
            data={"role": "face", "label": "Casting Face"},
        )
        self.assertEqual(ref_r.status_code, 200)
        self.assertEqual(ref_r.json()["role"], "face")

        # 4. Stage 1: Explore 4x fast draft grid
        g1 = self.client.post(
            f"/api/projects/{cid}/generate",
            json={"stage": "explore", "framing": "portrait", "count": 4, "quality_tier": "draft"},
        )
        self.assertEqual(g1.status_code, 200)
        job1 = self._wait_job(g1.json()["job"]["id"])
        self.assertEqual(job1["status"], "done")
        self.assertEqual(len(job1["generated_ids"]), 4)
        winner_id = job1["generated_ids"][1]

        # 5. Stage 2: High-Res Confirm & Lock Hero Front
        g2 = self.client.post(
            f"/api/projects/{cid}/generate",
            json={
                "stage": "confirm",
                "framing": "full_body",
                "count": 1,
                "quality_tier": "confirm",
                "parent_id": winner_id,
                "seed": 7778,
                "seed_locked": True,
            },
        )
        job2 = self._wait_job(g2.json()["job"]["id"])
        self.assertEqual(len(job2["generated_ids"]), 1)
        hero_id = job2["generated_ids"][0]
        pin = self.client.patch(f"/api/projects/{cid}/generations/{hero_id}", json={"pin_hero_front": True, "starred": True})
        self.assertEqual(pin.status_code, 200)
        self.assertEqual(pin.json()["hero_front_id"], hero_id)

        # 6. Stage 3: Create & Render Wardrobe/Hair Look
        lk = self.client.post(
            f"/api/projects/{cid}/looks",
            json={
                "name": "Copper Bob & Linen",
                "hair_style": "short choppy bob",
                "hair_color": "copper auburn",
                "outfit": "sand linen field jacket and dark trousers",
            },
        )
        self.assertEqual(lk.status_code, 200)
        look_id = lk.json()["id"]
        g3 = self.client.post(
            f"/api/projects/{cid}/generate",
            json={"stage": "wardrobe", "framing": "full_body", "count": 1, "quality_tier": "draft", "look_id": look_id},
        )
        job3 = self._wait_job(g3.json()["job"]["id"])
        self.assertEqual(job3["status"], "done")

        # 7. Stage 4: Full 10-Point Hairless Rotation (auto Wave 1 -> Wave 2)
        g4 = self.client.post(
            f"/api/projects/{cid}/generate",
            json={
                "stage": "turnaround",
                "framing": "full_body",
                "views": [v.id for v in VIEWS_10],
                "quality_tier": "draft",
                "coverage_mode": "feathered_blue_pigment",
            },
        )
        job4 = self._wait_job(g4.json()["job"]["id"], timeout=30.0)
        self.assertEqual(job4["status"], "done")
        self.assertEqual(len(job4["generated_ids"]), 10)

        proj_after = self.client.get(f"/api/projects/{cid}").json()
        self.assertEqual(len(proj_after["turnaround_slots"]), 10)

        # 8. Predict Normal & Depth Maps for front & west
        gm = self.client.post(f"/api/projects/{cid}/maps", json={"views": ["front", "west"], "provider_id": "mock_studio"})
        jobm = self._wait_job(gm.json()["job"]["id"])
        self.assertEqual(jobm["status"], "done")

        # 9. Stage 5: Export 3D Sculpt Package (redirected into temp dir for test hygiene)
        import thrum_pipeline.playground.storage as st_mod

        orig_out = st_mod.SCULPT_READY_ROOT
        st_mod.SCULPT_READY_ROOT = Path(self.tmp.name) / "sculpt-ready"
        try:
            exp = self.client.post(f"/api/projects/{cid}/export-sculpt")
            self.assertEqual(exp.status_code, 200)
            manifest = exp.json()
            self.assertEqual(manifest["views_completed"], 10)
            out_dir = st_mod.SCULPT_READY_ROOT / cid
            self.assertTrue((out_dir / "cameras.json").is_file())
            self.assertTrue((out_dir / "recipe.json").is_file())
            self.assertTrue((out_dir / "views" / "front.png").is_file())
            self.assertTrue((out_dir / "maps" / "front_normal.png").is_file())
            self.assertTrue((out_dir / "maps" / "front_depth.png").is_file())
        finally:
            st_mod.SCULPT_READY_ROOT = orig_out

    def test_runpod_endpoints_offline_and_pod_summary(self) -> None:
        from datetime import datetime, timezone
        from thrum_pipeline.playground.runpod_client import _summarize_pod

        # Verify offline overview & GPU catalog return structured data without network calls
        ov = self.client.get("/api/runpod/overview")
        self.assertEqual(ov.status_code, 200)
        ovd = ov.json()
        self.assertIn("spend_rate", ovd)
        self.assertIn("tunnel", ovd)
        self.assertIn("bootstrap", ovd)

        cat = self.client.get("/api/runpod/catalog")
        self.assertEqual(cat.status_code, 200)
        gpus = cat.json()["gpus"]
        self.assertTrue(any(g["id"] == "NVIDIA A40" for g in gpus))

        # Verify pod session cost & remaining lease computation
        now = datetime(2026, 12, 27, 16, 0, 0, tzinfo=timezone.utc)
        summary = _summarize_pod(
            {
                "id": "pod123",
                "name": "thrum-h3-test",
                "status": "RUNNING",
                "actions": ["stop", "terminate"],
                "gpu": {"id": "NVIDIA A40", "count": 1, "memory": 48},
                "cost": 0.59,
                "disk": 180,
                "dataCenterId": "CA-MTL-1",
                "startedAt": "2026-12-27T15:30:00Z",
                "stopAt": "2026-12-27T16:30:00Z",
                "ssh": {"direct": {"host": "1.2.3.4", "port": 22022}},
            },
            now,
        )
        self.assertEqual(summary["elapsed_min"], 30.0)
        self.assertEqual(summary["remaining_min"], 30.0)
        self.assertTrue(summary["ssh_ready"])
        self.assertGreater(summary["est_session_usd"], 0.29)

    def test_blank_slate_prompt_first_flows_into_10pt_turnaround(self) -> None:
        cr = self.client.post("/api/projects", json={"title": "Nadia Blank"})
        self.assertEqual(cr.status_code, 200)
        proj_dict = cr.json()
        cid = proj_dict["id"]
        # Blank slate has zero pre-baked looks and empty prompt/traits
        self.assertEqual(proj_dict["looks"], [])
        self.assertEqual(proj_dict["positive_template"], "")
        self.assertEqual(proj_dict["dna"]["ancestry_complexion"], "")

        # User writes a freeform concept prompt without touching any Variables form
        my_prompt = "34-year-old Scottish sailor, weathered copper freckles, sharp green eyes, dark knit wool sweater"
        self.client.put(f"/api/projects/{cid}", json={"positive_template": my_prompt})

        # Explore compile leads with user's exact prompt
        c1 = self.client.post(
            f"/api/projects/{cid}/compile-prompt",
            json={"stage": "explore", "framing": "portrait", "provider_id": "nano_banana"},
        ).json()
        self.assertTrue(c1["positive"].startswith(my_prompt))

        # 10-Point Hairless Turnaround automatically wires the landed prompt + sculpt coverage
        c4 = self.client.post(
            f"/api/projects/{cid}/compile-prompt",
            json={
                "stage": "turnaround",
                "framing": "full_body",
                "view_id": "front_west",
                "provider_id": "minimax_h3",
                "coverage_mode": "unobstructed_anatomy",
            },
        ).json()
        self.assertIn(my_prompt, c4["positive"])
        self.assertIn("bald hairless scalp", c4["positive"])
        self.assertIn("front three-quarter (+45 degree)", c4["positive"])


if __name__ == "__main__":
    unittest.main()
