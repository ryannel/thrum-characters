"""Named source and map trials, tested without any private assets or AI calls."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_revision as revision
    import h3_source_fields as fields
    import h3_panel as panel
    import h3_source_lease as lease
    import h3_capture_front as capture
    import h3_cover_review as cover
    import h3_capture_samples as samples
    import h3_sample_job as detail
    import h3_warm as warm
    import h3_capture_review as hollow
    import h3_edge_response as response


class CaptureInputs(unittest.TestCase):
    def test_rejected_face_cannot_reach_the_sculpt(self):
        with patch.object(hollow,"bundle") as bundle, self.assertRaisesRegex(ValueError,"open eyes"):
            hollow.pack("panel")
        bundle.assert_not_called()

    def test_face_change_keeps_approved_body_and_pose_in_order(self):
        job = warm.TAKES["flush"]
        base = panel.TAKES["panel"]
        self.assertEqual(list(job.INPUTS.items())[:2],list(base.INPUTS.items())[:2])
        self.assertEqual(job.GUIDES,("panel.png","pose.png","head.png"))
        self.assertNotIn(job.INPUTS["head.png"],base.INPUTS.values())
        self.assertEqual(job.specification()["faceBox"],[0,0,1530,2624])
        self.assertEqual(warm.OWNERS["flush"],"panel")
        self.assertIn("Both eyes are open",job.PROMPT)
        self.assertIn("opaque blue covers",job.PROMPT)
        for path,pin in warm.HEAD_FILES.items():
            self.assertEqual(lease.digest(lease.HERE/path),pin)

    def test_native_parent_and_crop_are_bound(self):
        image = panel.TAKES["panel"]
        self.assertEqual(image.INPUTS,dict(zip(("panel.png","pose.png","detail.png"),
                                            (panel.PNG_PANEL,image.POSE,panel.PNG))))
        self.assertEqual(image.specification()["panelBox"],[0,0,765,1312])
        self.assertEqual(image.specification()["faceBox"],[259,50,515,306])
        self.assertEqual(image.INPUTS["detail.png"],lease.TAKES["focus"].INPUTS["detail.png"])
        self.assertEqual(image.GUIDES,tuple(image.INPUTS))
        self.assertNotIn("four views",image.PROMPT)
        self.assertIn("Opaque matte blue covers",image.PROMPT)
        for k in ("orla-panel.json","h3_panel.py","h3_studio.py"):
            self.assertEqual(lease.digest(lease.worker_file(k)),lease.LOCKS[k])
        self.assertNotEqual(lease.worker_file("h3_studio.py"),revision.DRAFT)

    def test_preview_reads_one_literal_without_running_the_file(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root)/"edit.py"
            file.write_text('raise RuntimeError("no execution")\nSTUDIO = ("One " "shot")')
            self.assertEqual(revision.text(file),"One shot")
            for bad in ['STUDIO = str(1)','STUDIO = "1"\nSTUDIO = "2"','STUDIO = 23','STUDIO = "a\\nb"']:
                file.write_text(bad)
                with self.assertRaises(ValueError):
                    revision.text(file)
            file = file.with_suffix(".txt")
            file.write_text("Test shot\n")
            self.assertEqual(revision.text(file),"Test shot")

    def test_offline_and_wrong_image_stop_before_transport(self):
        reply = (lease.TAKES["panel"],dict(sha256="a"*64),{},Path("unused"))
        with (patch.object(fields,"plan",return_value=reply),
              patch.object(lease.control,"verify") as network):
            with patch.dict(os.environ,THRUM_OFFLINE="1"), self.assertRaises(ValueError):
                fields.run("submit","panel","a"*64)
            with patch.dict(os.environ,THRUM_OFFLINE=""), self.assertRaises(ValueError):
                fields.run("submit","panel","b"*64)
            network.assert_not_called()

    def test_sensor_grids_and_worker_bytes(self):
        for file in samples.WORKER:
            self.assertEqual(lease.digest(lease.HERE/file),detail.LOCKS[file])
        self.assertEqual(samples.shape(dict(height=1024,box=None)),(1024,682,3))
        self.assertEqual(samples.shape(dict(height=1536,box=None)),(1536,1024,3))
        self.assertEqual(samples.shape(dict(height=1024,box=[0,0,768,1024])),(1024,768,3))


class MaskAndFields(unittest.TestCase):
    def test_enclosed_white_eye_needs_complete_measurement_and_localisation(self):
        mask = np.ones((500,300),bool)
        mask[97:101,120:126] = False
        mask[97:101,150:156] = False
        mask[147:151,120:126] = False
        eyes = np.array([[123.,99.,.94],[153.,99.,.9]])
        covered = np.ones_like(mask)
        covered[99,152] = False
        fixed = capture.eye_islands(mask,covered,eyes)
        self.assertEqual(fixed.sum(),24)
        self.assertTrue(fixed[97:101,120:126].all())
        mask[:98,119] = False  # diagonal path to outside
        self.assertFalse(capture.eye_islands(mask,covered,eyes).any())
        eyes[0,2] = .2
        self.assertFalse(capture.eye_islands(mask,np.ones_like(mask),eyes).any())

    def test_strip_uses_only_measured_neighbours_and_keeps_affine_fields(self):
        y,x = np.indices((24,25))
        band = (x > 6) & (x < 15) & (y > 8) & (y < 15)
        patch = np.stack((x,y,x+.5*y),axis=-1).astype(float)
        measured = patch.copy()
        measured[band] = np.nan
        for order in (1,2):
            estimate = response.band_values(measured,band,order=order)
            np.testing.assert_allclose(estimate,patch[band],atol=1.e-10)
            self.assertTrue(np.isnan(measured[band]).all())
        measured[8,9] = np.nan
        with self.assertRaisesRegex(ValueError,"neighbour"):
            response.band_values(measured,band)
        band[0,0] = True
        with self.assertRaisesRegex(ValueError,"collar"):
            response.band_values(measured,band)

    def test_known_mark_does_not_contribute_to_its_own_correction(self):
        radius,out = response.distance((127,132),(65,63,29))
        flat = np.zeros_like(out)
        flat[:,:,2] = 1.
        original,ripple,r,radial = response.paired(flat,flat,radius,out)
        readings = {}
        for i,k in enumerate(response.SOURCES):
            marked = response.rotate(original,radial,np.full_like(r,.05 if i else .15))
            readings[k] = (original,marked,r,radial)
        for i,(name,row) in enumerate(response.evaluate(readings)["cases"].items()):
            self.assertNotIn(name,row["training"])
            self.assertEqual(len(row["training"]),3)
            self.assertAlmostEqual(row["rim"]["after"],np.degrees(0 if i else .1),places=4)
            self.assertGreater(row["rim"]["unchanged"],2)

    def test_raw_edge_turn_and_planar_depth_control(self):
        y,x = np.indices((310,340))
        blue = ((x-90)**2+(y-78)**2<45**2)|((x-234)**2+(y-78)**2<45**2)
        blue |= (abs(x-177)<60)&(abs(y-227)<44)
        dirs = np.zeros((*blue.shape,3))
        dirs[:,:,2] = 1
        dirs[blue] = [.6,0,.8]
        original = dirs.copy()
        z = np.full(blue.shape,2.)
        scores = cover.chords(dirs,z,blue,np.ones_like(blue))
        self.assertEqual(set(scores),{"Left","Right","Waist","Lower"})
        for measurement in scores.values():
            self.assertGreater(measurement["turn"]["excess"],36)
            self.assertEqual(measurement["turn"]["nearby"],0)
            self.assertEqual(measurement["depth"]["edge"],0)
        self.assertTrue(np.array_equal(original,dirs))
        with self.assertRaises(ValueError):
            cover.regions(~blue)
