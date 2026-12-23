"""Front review must distinguish the raw field, display, input and exported surface."""
from types import SimpleNamespace
import base64
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from tests.body_imports import study_imports

with study_imports():
    import h3_map_inspection as inspect
    import h3_map_contact as contact
    import h3_map_inputs as inputs
    import h3_inspect_capture as capture
    import h3_offset_agreement as offsets
    import h3_map_trace as trace
    from depth.turn import complete
    from depth import matte


def box():
    mask=np.zeros((80,100),bool)
    mask[19:60,28:72]=True
    frame=np.full((*mask.shape,3),217,"uint8")
    frame[mask]=[183,135,121]
    return mask,frame


class Outline(unittest.TestCase):
    def test_signed_colour_crossings_distinguish_lost_skin_and_background(self):
        mask,rgb=box()
        shifted=np.roll(mask,4,axis=1)
        result=matte.trace(rgb,shifted)
        scan=matte.scans(rgb,shifted)
        self.assertGreater(scan.clear.sum(),100)
        before=inspect.errors(scan.errors(shifted)[scan.clear])
        after=inspect.errors(scan.errors(result.alpha>=128)[scan.clear])
        self.assertGreater(before["inward"],20)
        self.assertGreater(before["outward"],20)
        self.assertLess(after["p95Px"],before["p95Px"])
        # A corner with two plausible crossings can retain the prior.
        # Every disagreement must be explicit, and the straight sides exact.
        diff=(result.alpha>=128)!=mask
        self.assertFalse((diff&~result.uncertain).any())
        self.assertFalse(diff[23:56].any())
        for k in ("subject","background"):
            self.assertEqual(inspect.topology(result.alpha>=128)[k]["count"],1)
        self.assertEqual(inspect.contrasts(scan,scan.clear)["backdrop"],[217.]*3)
        self.assertTrue(np.all(rgb[mask]==[183,135,121]))

    def test_unseen_edges_keep_the_prior_and_report_ambiguity(self):
        mask,rgb=box()
        rgb[:]=175
        result=matte.trace(rgb,mask)
        np.testing.assert_array_equal(result.alpha>=128,mask)
        self.assertTrue(result.uncertain.any())
        self.assertFalse(matte.scans(rgb,mask).clear.any())
        with self.assertRaises(ValueError):
            matte.grid(mask,(200,190))
        with self.assertRaises(ValueError):
            matte.trace(rgb,np.ones_like(mask))

    def test_guard_does_not_close_a_gap_or_add_an_island(self):
        mask,_=box()
        mask[:45,50]=False
        next_mask=mask.copy()
        next_mask[30,50]=True
        next_mask[54,36]=False
        next_mask[5,5]=True
        result=matte.protect(matte.Matte(mask,next_mask.astype("uint8")*255,np.zeros_like(mask)))
        np.testing.assert_array_equal(result.alpha>=128,mask)
        self.assertEqual(result.uncertain.sum(),3)
        self.assertEqual(len(inspect.contour(mask))%4,0)
        with self.assertRaises(ValueError):
            inspect.contour(~mask)

    def test_floor_cannot_cut_a_clear_edge_or_include_plain_air(self):
        mask,rgb=box()
        base=mask.astype("uint8")*255
        proposal=base.copy()
        proposal[26:50,28:34]=0
        proposal[26:50,72:76]=255
        fixed=contact.preserve_clear_edges(rgb,base,proposal)
        np.testing.assert_array_equal(fixed,base)
        rgb[:,12:28]=[118,107,103]
        other=contact.preserve_clear_edges(rgb,base,proposal)
        self.assertEqual(other[31,29],0)
        self.assertEqual(other[31,74],0)

    def test_a_zero_inside_a_photo_stays_visible_to_preflight(self):
        mask,rgb=box()
        check=matte.trace(rgb,mask)
        record={"box":[0,0,100,80],"size":[100,80]}
        n=np.zeros(rgb.shape,"f")
        n[...,2]=1.
        p=n.copy()
        n[35,45]=0
        n[38:41,47:54]=[1.,0.,.01]
        p[48,55,2]=0
        r=capture.sensor(rgb,check,record,n,p)
        self.assertEqual(r["bad"],2)
        self.assertEqual(r["rawGaps"]["interior"],2)
        self.assertEqual(r["ifRejectSteep"]["interior"],3)
        self.assertEqual(r["ifRejectSteep"]["largestXYWHCount"][0], [47,38,7,3,21])
        p[0,0,1]=np.inf
        with self.assertRaises(ValueError):
            capture.sensor(rgb,check,record,n,p)

    def test_native_selection_must_match_the_original_reason_codes(self):
        group=np.array([[0,1],[4,0]],"uint8")
        item=dict(size=[2,2],counts={"Included":2},tiles={"0-0":"data"})
        def tile(_):
            packed=base64.b64encode(bytes(64)+group.tobytes()).decode("ascii")
            return dict(x=0,y=0,w=2,h=2,values=packed)
        np.testing.assert_array_equal(inspect.score_layer(item,96,tile),group==0)
        group[1,1]=3
        with self.assertRaises(ValueError):
            inspect.score_layer(item,96,tile)


class SolverTiles(unittest.TestCase):
    def test_png_cannot_replace_the_actual_solver_values(self):
        with tempfile.TemporaryDirectory() as d:
            cache=inputs.Cache(Path(d),False)
            field=np.array([[np.pi/1000.,.0123456789012345],[.31,-.5]])
            flags=np.array([[1,2],[0,3]],"uint8")
            info=inputs.layer(cache,cache,[0,0,2,2],field,flags,[0.,.10])
            self.assertEqual(info["width"],8)
            self.assertEqual(info["counts"],[1,1,1,1,0])
            self.assertEqual(info["data"],inputs.checksum(field))
            tile=json.loads((Path(d)/"review"/(info["tiles"]["0-0"]+".json")).read_bytes())
            payload=base64.b64decode(tile["values"])
            self.assertEqual(payload[:4],flags.tobytes())
            self.assertEqual(payload[4:],field.astype("<f8").tobytes())
            with Image.open(Path(d)/"review"/info["image"]) as image:
                self.assertEqual(image.getpixel((0,1)),0)
            field[0,0]=np.inf
            with self.assertRaises(ValueError):
                inputs.layer(cache,cache,[0,0,2,2],field,flags,[0.,.10])

    def test_blank_vectors_and_different_grid_cannot_be_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            cache=inputs.Cache(Path(d),False)
            allowed=np.ones((5,5),"uint8")
            for n in (np.zeros((5,5,3),"f"),np.ones((4,4,3),"f")):
                with self.assertRaises(ValueError):
                    inputs.layer(cache,cache,[0,0,5,5],n,allowed,[0.,1.])


class Contributors(unittest.TestCase):
    def test_donors_include_recovered_eyes_and_floor_removals(self):
        shape=(8,8)
        valid=np.zeros(shape,bool)
        valid[2:6,2:6]=True
        foreground=valid.copy()
        foreground[2,1]=foreground[6,4]=True
        restored=np.zeros_like(valid)
        restored[2,2]=True
        ids,xy,columns,stats=trace.origins(valid,foreground,valid,restored)
        self.assertEqual((stats["borrowed"],stats["restored"],stats["removed"]),(2,1,2))
        np.testing.assert_array_equal(xy,[[1,2],[2,2],[4,6]])
        np.testing.assert_array_equal(columns,[[2,2,0,0],[2,2,1,1],[4,5,0,0]])
        data=np.arange(64,dtype=float).reshape(shape)**2
        np.testing.assert_array_equal(complete(data,valid,foreground),data.ravel()[ids])
        restored[2,1]=True
        with self.assertRaises(ValueError):
            trace.origins(valid,foreground,valid,restored)

    def test_reconstruct_registered_direction_and_ignore_an_invalid_background(self):
        z=np.array([[.2,.3],[.4,400.]],"f")
        valid=np.array([[1,1],[1,0]],bool)
        n=trace.unit(np.array([[[0,.3,1],[.1,0,1]],[[.2,0,1],[1,0,-1]]],"f"))
        native=SimpleNamespace(z=z,normal=n,valid=valid)
        height,mass=offsets.resample(z,valid,(4,4))
        fields=[offsets.resample(s,valid,(4,4))[0] for s in np.moveaxis(n,2,0)]
        view=SimpleNamespace(z=height,normal=trace.unit(np.dstack(fields)),valid=mass>.48)
        self.assertEqual(trace.check_interpolation(native,view),np.count_nonzero(view.valid&(mass<1.)))
        self.assertEqual(mass[1,1],15/16)
        self.assertAlmostEqual(float(height[1,1]),(9*.2+3*.3+3*.4)/15.)
        view.normal[1,1,2]+=.1
        with self.assertRaises(ValueError):
            trace.check_interpolation(native,view)

    def test_an_offset_comparison_cannot_ignore_its_misses(self):
        valid=np.ones((2,2),bool)
        z=np.zeros(valid.shape)
        a=z.copy()
        a[0,0]=.003
        seen=valid.copy()
        seen[0,1]=False
        stats=offsets.compare(z,a,z,z,seen,valid,{"all":valid})["all"]
        self.assertEqual((stats["valid"],stats["missing"],stats["conflict"],stats["success"]),(4,1,1,2))
        with self.assertRaises(ValueError):
            offsets.compare(z,a,z,z,valid,seen,{"all":valid})
