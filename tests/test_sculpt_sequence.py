"""Replay a small range scan without a private subject or provider."""
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from sculpt.evidence import Camera, View, orbit
from sculpt.sequence import Sequence, front_camera, on_grid


def ball(yaw=0, pitch=0):
    yy,xx = np.mgrid[-36:37,-36:37]/47.321
    z = np.sqrt(np.maximum(.59**2-xx**2-yy**2,0)).astype('f')
    n = np.stack((xx,-yy,z),axis=-1)/.59
    cam = Camera(orbit(yaw,pitch),47.321,[36,36,0])
    return View(str((yaw,pitch)),cam,z,z>0,n,foreground=z>0)


class SequenceTest(unittest.TestCase):
    def test_paired_closure_welds_rim_and_keeps_real_front_hits(self):
        from sculpt import paired
        from depth.shell.surface import topology
        v = front_camera(ball())
        mask = v.foreground.copy()
        mask[36,64:68] = True
        v = replace(v,foreground=mask)
        front = Sequence(v,1.18,rim=True).surface
        self.assertEqual(front.topology()['components'],1)
        hit,z = on_grid(v.camera,front,v.z.shape)
        np.testing.assert_array_equal(hit>=0,mask)
        np.testing.assert_array_equal(z[v.valid],v.z[v.valid])
        model = paired.join(front,v.camera,mask,-np.maximum(z,.001))
        self.assertTrue(topology(model.xyz,model.faces)['closed'])
        self.assertEqual(topology(model.xyz,model.faces)['euler'],2)
        final,stats = paired.close(front,v.camera,mask,model)
        self.assertEqual(stats['rays']['2']['changed'],0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"paired.glb"
            final.export(path,np.ones(len(final.xyz)))
            actual,_ = type(final).reload(path)
            paired.compare_front(front,actual,v.camera,v.z.shape)
            actual.xyz[0,2] += .003
            with self.assertRaises(ValueError):
                paired.compare_front(front,actual,v.camera,v.z.shape)
        with self.assertRaises(ValueError):
            paired.join(front,v.camera,mask,z)

    def test_resume_uses_the_same_scalar_precision_and_first_triangle(self):
        from unittest.mock import patch
        folder = Path(__file__).resolve().parents[1]/'proof'/'83-body'
        with patch.object(sys,"path",[str(folder),*sys.path]):
            from h3_cameras import Reading, working_view
        v = front_camera(ball())
        v = replace(v,z=np.round(v.z,3),camera=replace(v.camera,scale=np.float64(v.camera.scale)))
        data = Reading(v,np.zeros((*v.z.shape,3),'uint8'),np.zeros((63,3)),{})
        other = replace(data,view=replace(v,camera=Camera(**json.loads(json.dumps(v.camera.record())))))
        staged = [Sequence(working_view(r,.05),1.18) for r in (data,other)]
        np.testing.assert_array_equal(staged[0].surface.xyz,staged[1].surface.xyz)
        self.assertEqual(staged[0].triangles,staged[1].triangles)

    def test_an_unrelated_depth_layer_cannot_satisfy_an_old_shadow(self):
        first = front_camera(ball())
        seq = Sequence(first,1.18)
        view = ball(45)
        with redirect_stdout(io.StringIO()):
            row = seq.add(view,max_departure=2.5/view.camera.scale,tangents=True,reconcile=True)
        self.assertGreater(row['triangles'],0)
        self.assertGreater(row['unsupportedDepth'],0)
        self.assertEqual(row['previous'][first.name+'@2']['changed'],0)
        with self.assertRaises(ValueError):
            seq.add(ball(90),max_departure=0)

    def test_exact_hollow_stamp_with_an_opening(self):
        v = ball()
        mask = v.foreground.copy()
        mask[24:31,37:46] = False
        mask[36,64:68] = True
        valid = v.valid & mask
        v = front_camera(replace(v,foreground=mask,valid=valid))
        seq = Sequence(v,1.18)
        h,z = on_grid(v.camera,seq.surface,v.z.shape)
        np.testing.assert_array_equal(h>=0,mask)
        np.testing.assert_array_equal(z[valid],v.z[valid])
        self.assertGreater(seq.surface.topology()['boundaryEdges'],0)
        self.assertTrue((seq.surface.xyz[:,2]>=0).all())
        self.assertEqual(seq.log[0]['support'],4)

    def test_exports_hold_earlier_hits_depth_and_empty_rays(self):
        a = front_camera(ball())
        seq = Sequence(a,1.18)
        saved = seq.surface.xyz.copy()
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            for view in (ball(45),ball(45,35),ball(-90)):
                entry = seq.add(view)
                self.assertGreater(entry['triangles'],0)
                self.assertGreater(entry['after']['iou'],entry['before']['iou'])
                mesh = seq.export(Path(root)/'body.glb',np.ones(len(seq.surface.xyz)))
                self.assertEqual(len(entry['verified']),2*len(seq.views))
                np.testing.assert_array_equal(mesh.xyz[:len(saved)],saved)
        with self.assertRaises(ValueError):
            seq.add(ball(45))
        shifted = mesh.xyz.copy()
        shifted[:,2] += 1e-4
        with self.assertRaises(ValueError):
            seq.verify(replace(mesh,xyz=shifted))
