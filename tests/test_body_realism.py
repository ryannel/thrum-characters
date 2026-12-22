"""Source retake controls. Synthetic charts only, no private assets or model."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from tests.body_imports import study_imports

with study_imports():
    import h3_realism as job
    import h3_realism_review as review
    import h3_realism_subtle as subtle
    import h3_realism_plain as plain
    import h3_realism_texture as texture


class SourceRetake(unittest.TestCase):
    def test_lossless_guide_multiple_blocks(self):
        image=np.arange(3*257*250,dtype="uint8").reshape(257,250,3)
        file=job.native_png(Image.fromarray(image))
        with Image.open(io.BytesIO(file)) as result:
            np.testing.assert_array_equal(result,image)
            self.assertEqual(job.native_png(result),file)
        with self.assertRaises(ValueError):
            job.native_png(Image.fromarray(image[:,:,0]))

    def test_online_only_once(self):
        with patch.dict(os.environ,{"THRUM_OFFLINE":"1"}):
            with self.assertRaises(ValueError):
                job.submit()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/job.NAME).mkdir()
            with (patch.object(job,"REMOTE",folder),patch.object(job.h3,"HERE",folder),
                  patch.object(job.Path,"cwd",return_value=folder),patch.object(job,"locks"),
                  patch.dict(os.environ,{"THRUM_OFFLINE":""})):
                with self.assertRaises(FileExistsError):
                    job.submit()

    def test_two_views_one_anchor(self):
        spec=job.specification()
        self.assertEqual(spec["guides"],["blend48.png","features.png"])
        self.assertEqual(spec["anchor"],job.SOURCE)
        self.assertEqual(spec["size"],[5632,8448])
        self.assertEqual(spec["seed"],12346)
        self.assertEqual(spec["sampler"],"lcm")
        self.assertEqual(spec["angle"],[0,0])
        x,y,r,b=spec["faceBox"]
        self.assertEqual((r-x,b-y),(1024,1280))
        job.locks()

    def test_restrained_version_changes_only_prompt_and_output_name(self):
        alt=subtle.worker()
        self.assertEqual(job.NAME,"realism48")
        self.assertEqual(alt.NAME,"subtle48")
        self.assertNotEqual(job.PROMPT,alt.PROMPT)
        self.assertNotEqual(job.GRAPH,alt.GRAPH)
        self.assertEqual(dict(job.specification(),prompt=alt.PROMPT),alt.specification())
        self.assertIn("opaque matte blue",alt.PROMPT)
        self.assertNotRegex(alt.PROMPT,r"(?i)wrinkle|crease|fold|broken line")
        template={"LoadImage.0":{"inputs":{}},
                  "MiniMaxH3ImageConditioning.0":{"inputs":{"images.image_1":["LoadImage.0",0]}},
                  "SaveImage.0":{"inputs":{}},"RandomNoise.0":{"inputs":{}}}
        with (patch.object(alt,"read",return_value=template),
              patch.object(job,"read",return_value=json.loads(json.dumps(template)))):
            before=job.expected()
            before["MiniMaxH3ImageConditioning.0"]["inputs"]["prompt"]=alt.PROMPT
            before["SaveImage.0"]["inputs"]["filename_prefix"]=alt.NAME
            self.assertEqual(before,alt.expected())
        with patch.dict(os.environ,{"THRUM_OFFLINE":"1"}),self.assertRaises(ValueError):
            alt.submit()

    def test_review_checks_the_receipt_before_publishing(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(review,"pair") as publish:
            path=Path(tmp)
            (path/"receipt.json").write_text("{}")
            with self.assertRaises(ValueError):
                review.replay(path)
            publish.assert_not_called()

    def test_free_comparison_keeps_inputs_without_stale_pair_scores(self):
        frame=dict(source="photo",study={"prompt":"full frame"},guides={"a":"abc"},
                   images={"colour":"p.png"},matching={"overlap":.97})
        data=dict(frames={"Front":frame},stats={"neck":{"stop":-1.6}})
        record=review.bank.encode(data)
        digest=hashlib.sha256(record).hexdigest()
        rows={"First":(digest,"One"),"Next":(digest,"Two")}
        with tempfile.TemporaryDirectory() as tmp,patch.object(review.bank,"REVIEW",Path(tmp)):
            path=Path(tmp)/(digest+".json")
            path.write_bytes(record)
            series=review.series_data(rows)
            self.assertEqual(series["views"],["First","Next"])
            result=series["frames"]["Next"]
            self.assertEqual(result["neck"],data["stats"]["neck"])
            self.assertEqual(result["note"],"Two")
            for name in ("source","study","guides","images"):
                self.assertEqual(result[name],frame[name])
            self.assertNotIn("matching",result)
            self.assertEqual(path.read_bytes(),record)
            path.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                review.series_data(rows)

    def test_delete_just_one_sentence(self):
        trial=plain.worker()
        expected=subtle.worker().specification()
        delete="Equally fine texture is visible on the neck and hands. "
        self.assertEqual(expected["prompt"].count(delete),1)
        expected["prompt"]=expected["prompt"].replace(delete,"")
        self.assertEqual(expected,trial.specification())
        self.assertEqual(trial.NAME,"plain48")
        self.assertEqual(subtle.worker().NAME,"subtle48")
        self.assertNotEqual(trial.GRAPH,subtle.GRAPH)
        with patch.dict(os.environ,{"THRUM_OFFLINE":"1"}),self.assertRaises(ValueError):
            trial.submit()

    def test_reject_swapped_guides_or_edited_graph(self):
        graph={"a":1}
        crop=b"guide"
        with (tempfile.TemporaryDirectory() as tmp,patch.object(job,"plan"),
              patch.object(job,"expected",return_value=graph),patch.object(job,"rgb_check"),
              patch.object(job,"condition",return_value=crop),patch.object(job,"GRAPH",job.graph_hash(graph))):
            folder=Path(tmp)
            (folder/"graph.json").write_text(json.dumps(graph))
            (folder/"image.png").write_bytes(b"output")
            receipt=dict(variant=job.NAME,study=job.specification(),size=list(job.h3.SIZE),
                         design=job.h3.DESIGN,modelLock=job.LOCKS["h3-models.json"],
                         extensions=job.LOCKS["h3-turn-models.json"],seed=job.h3.EDIT_SEED,
                         crop=[0,0,*job.h3.SIZE],seconds=205.,graph=job.h3.digest(folder/"graph.json"),
                         sha256=job.h3.digest(folder/"image.png"),
                         inputs={job.GUIDES[0]:job.SOURCE,job.GUIDES[1]:hashlib.sha256(crop).hexdigest()})
            (folder/"receipt.json").write_text(json.dumps(receipt))
            self.assertEqual(receipt,job.check(folder))
            with patch.object(job,"condition",return_value=b"other"),self.assertRaises(ValueError):
                job.check(folder)
            (folder/"graph.json").write_text('{"a":2}')
            with self.assertRaises(ValueError):
                job.check(folder)

    def test_dark_centres_and_registration_direction(self):
        image=np.full((420,820,3),195,dtype="uint8")
        for x in (247,547):
            image[195:206,x-5:x+6]=0
        points=review.pupils(Image.fromarray(image),[400,205,302])
        self.assertEqual(review.ruler(points),[397,200,300])
        with self.assertRaises(ValueError):
            review.pupils(Image.fromarray(image*0),[400,205,302])
        change=np.roll(image,(8,-4),axis=(0,1))
        other=review.register(change,points,points+[-4,8])
        np.testing.assert_array_equal(other[25:-25,25:-25],image[25:-25,25:-25])

    def test_horizontal_response_ignores_single_dark_dots(self):
        plain=np.full((60,100),160,dtype="uint8")
        plain[10,12]=80
        plain[30:35,70:75]=70
        self.assertEqual(review.detail(plain)["horizontal"],0)
        plain[23:25,10:62]=147
        self.assertEqual(review.detail(plain)["horizontal"],1)
        self.assertEqual(review.detail(plain)["longest"],52)

    def test_translation_fitted_to_half_the_spots(self):
        image=np.full((1024,768,3),170,dtype="uint8")
        spots=np.zeros(image.shape[:2],bool)
        spots[100:390:24,140:360:24]=True
        image[np.roll(spots,(1,-2),axis=(0,1))]=130
        check=review.spot_contrast(image,spots)
        self.assertEqual(check["centre"]["median"],0.)
        self.assertEqual(check["shiftNative"],[-4,2])
        self.assertEqual(check["held"]["centre"]["median"],40.)
        self.assertLess(check["held"]["centre"]["n"],int(spots.sum()))
        self.assertEqual(check["held"]["nearby"]["median"],0.)

    def test_keep_the_original_frame_for_shape_checks(self):
        mask=np.zeros((100,90),bool)
        mask[10:82,25:65]=True
        blue=np.zeros_like(mask)
        blue[30:42,32:55]=True
        match=review.geometry(mask,mask,blue,blue)
        self.assertEqual(match["overlap"],1.)
        self.assertEqual(match["contour90"],0.)
        moved=review.geometry(mask,np.roll(mask,2,axis=1),blue,np.roll(blue,2,axis=1))
        self.assertLess(moved["overlap"],1.)
        self.assertLess(moved["pigment"],moved["overlap"])
        self.assertGreater(moved["contour90"],0.)
        with self.assertRaises(ValueError):
            review.geometry(mask,mask,blue,np.zeros_like(mask))

    def test_skip_missing_arm_gap_in_widths(self):
        body=np.zeros((100,90),bool)
        body[:,25:65]=True
        body[:60,5:12]=True
        body[:60,70:81]=True
        self.assertEqual(review.widths(body),{"chestWithArms":76,"waist":40,"hips":40})
        body[34,12:25]=True
        self.assertIsNone(review.widths(body)["waist"])

    def test_grid_check_uses_a_disjoint_window_and_integer_shifts(self):
        tile=np.random.default_rng(413).normal(size=(16,16))
        wall=np.tile(tile,(8,8))
        self.assertEqual(texture.grid(wall,wall,16)["gain"],1.)
        self.assertLess(texture.grid(wall,np.roll(wall,3,axis=0),16)["gain"],0.)
        shifted=texture.shifts(wall,wall)
        self.assertEqual(shifted["16"],1.)
        self.assertLess(abs(shifted["1"]),.25)
        with self.assertRaises(ValueError):
            texture.grid(wall,np.ones_like(wall),16)
        with self.assertRaises(ValueError):
            texture.shifts(wall,wall[2:])

    def test_slightly_displaced_gap_has_to_run_top_to_bottom(self):
        skin=np.ones((80,45),bool)
        skin[:,13:19]=False
        skin[20:40,18]=True
        skin[35,30:39]=False
        self.assertEqual(texture.opening(skin),dict(width=5,xy=[13,20]))
        with self.assertRaises(ValueError):
            texture.opening(skin.astype("uint8"))
        with self.assertRaises(ValueError):
            texture.opening(np.tile([True,False,True,False,True],(80,1)))
        skin[43]=True
        self.assertEqual(texture.opening(skin),dict(width=0))
        skin[40,0]=False
        with self.assertRaises(ValueError):
            texture.opening(skin)
