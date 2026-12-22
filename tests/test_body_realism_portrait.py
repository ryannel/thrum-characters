"""Synthetic tests for the two-portrait audit. No models or archived assets."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from tests.body_imports import study_imports

with study_imports():
    import h3_realism_portrait as audit


class PortraitComparison(unittest.TestCase):
    def test_equal_sampling_in_the_rotated_eye_coordinate_system(self):
        y,x=np.indices((700,800))
        rgb=np.stack([x//4,y//4,np.full_like(x,90)],axis=2).astype("uint8")
        # Eye axis is (240, 320), so .2 units down maps to (-64, +48).
        eyes=[[280,190],[520,510]]
        region=audit.sample(Image.fromarray(rgb),eyes,(0,.2))
        self.assertEqual(region.shape,(78,88,3))
        np.testing.assert_allclose(region.mean((0,1)),[(400-64)/4,(350+48)/4,90],atol=.5)
        self.assertLess(region[0,44,1],region[-1,44,1])
        self.assertGreater(region[0,44,0],region[-1,44,0])
        with self.assertRaises(ValueError):
            audit.sample(Image.fromarray(rgb),eyes[::-1],(0,.2))
        with self.assertRaises(ValueError):
            audit.sample(Image.fromarray(rgb),eyes,(0,1.5))

    def test_warm_dark_samples_not_shadow_or_grey_dots(self):
        im=np.full((78,88,3),170,dtype="uint8")
        im[36:39,42:46]=145
        self.assertEqual(audit.marks(im)["percent"],0)
        im[36:39,42:46,0]=162
        values=audit.marks(im)
        self.assertEqual(values["percent"],.4)
        self.assertEqual(values["strict"],.4)
        self.assertEqual(values["shifted"],[.4,.4])
        im.fill(170)
        im[14:17,14:18,1]=161
        values=audit.marks(im)
        self.assertEqual(values["percent"],.4)
        self.assertEqual(values["strict"],0.)
        self.assertEqual(values["shifted"],[0.,.4])
        with self.assertRaises(ValueError):
            audit.marks(im[1:])

    def test_reject_replaced_source_and_record(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(audit.bank,"REVIEW",Path(tmp)):
            path=Path(tmp)/"guide.png"
            path.write_bytes(b"source")
            ident=audit.job.h3.digest(path)
            valid=path.with_name(ident+".png")
            path.rename(valid)
            frame=dict(images={"colour":valid.name},thumb=valid.name)
            data={"frames":{"Front":frame}}
            record=audit.bank.encode(data)
            digest=audit.bank.digest(record)
            saved=Path(tmp)/(digest+".json")
            saved.write_bytes(record)
            self.assertEqual(audit.record(digest),data)
            valid.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                audit.record(digest)
            saved.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                audit.record(digest)

    def test_signed_face_is_never_upsampled_for_mark_scoring(self):
        im=Image.new("RGB",(765,1312))
        with self.assertRaises(ValueError):
            audit.sample(im,[[362.43,170.08],[412.31,170.08]],(0,.36))

    def test_signed_panel_checks_the_other_three_views(self):
        import io
        image=Image.fromarray(np.arange(12*64*3,dtype="uint8").reshape(12,64,3))
        buf=io.BytesIO()
        image.save(buf,"PNG")
        asset=dict(layout="four-view",sha256=audit.job.h3.DESIGN)
        views=["Front","L 45","Left","Rear"]
        sheet=dict(views=views,frames={},inputs={"files":{"colour":asset["sha256"]}})
        with (tempfile.TemporaryDirectory() as tmp,patch.object(audit.bank,"REVIEW",Path(tmp)),
              patch.object(audit,"record",return_value=sheet),
              patch.object(audit,"approved",return_value=(asset,buf.getvalue()))):
            for i,name in enumerate(views):
                box=[i*16,0,(i+1)*16,12]
                filename=f"{i}.png"
                image.crop(box).save(Path(tmp)/filename)
                sheet["frames"][name]=dict(crop=box,images={"colour":filename})
            face={"pupil":49.88}
            sheet["frames"]["Front"]["face"]=face
            self.assertEqual(audit.signed_panel(),face)
            sheet["frames"]["Rear"]["images"]["colour"]="1.png"
            with self.assertRaises(ValueError):
                audit.signed_panel()

    def test_compare_signed_sheet_and_archived_portraits_with_identical_four_fronts(self):
        links=audit.views(audit.VIEW)
        for side,source in (("signed",audit.SIGNED),("ciara",audit.CIARA),("original",audit.ORIGINAL)):
            for mode,url in links[side].items():
                query=parse_qs(urlsplit(url).query)
                self.assertEqual(query["a"],[source])
                self.assertEqual(query["b"],[audit.SIGNED_VIEW if side=="signed" else audit.VIEW])
                self.assertEqual(query["u"],["Front"])
                self.assertEqual(query["free"],["1"])
                if mode=="marked":
                    self.assertEqual(side,"signed")
                    self.assertEqual(query["on"],["a"])
                elif mode.title() in audit.NOTES:
                    self.assertEqual(query["v"],[mode.title()])
                    self.assertNotIn("native",query)
                else:
                    self.assertEqual(query["v"],["Plain"])
                    self.assertEqual(query["native"],["1"])
                    if mode=="scale":
                        self.assertAlmostEqual(float(query["Z"][0])*300,49.88,places=4)
