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
    def test_registered_back_has_its_own_scale_and_depth_origin(self):
        from sculpt import paired
        from depth.shell.surface import topology
        v = front_camera(ball())
        front = Sequence(v,1.18,rim=True).surface
        mask = v.foreground
        z = v.z
        model = paired.join(front,v.camera,mask,-np.maximum(z,.001))
        rear = ball(180)
        rear = replace(rear,camera=replace(rear.camera,offset=[36,36,.042]),z=rear.z+.042)
        good,opposite = paired.opposite_depth(v.camera,mask,rear)
        self.assertAlmostEqual(opposite[36,36],-z[36,36],places=6)
        self.assertTrue(good[36,36])
        with self.assertRaises(ValueError):
            paired.opposite_depth(v.camera,mask,ball(165))
        complete,trial = paired.close(front,v.camera,mask,model,rear=rear)
        self.assertTrue(topology(complete.xyz,complete.faces)['closed'])
        self.assertEqual(trial['rays']['2']['changed'],0)
        self.assertGreater(trial['back']['common'],.9*mask.sum())
        self.assertGreater(trial['back']['registration']['check'],100)
        with self.assertRaisesRegex(ValueError,'overlap'):
            sparse = np.zeros_like(mask)
            sparse[35:38,35:38] = True
            paired.close(front,v.camera,mask,model,rear=replace(rear,valid=sparse))

    def test_registered_back_removes_only_supported_range_drift(self):
        from sculpt.paired import register_range
        from sculpt.evidence import Camera
        c = Camera(np.eye(3),512,[40,35,0])
        y,x = np.mgrid[:70,:80]
        z = x*.0001+y*.00003
        dz = .012+.041*(y-35)/512
        noisy = z+dz
        noisy[::17,::5] += .1
        corrected,info = register_range(c,np.ones_like(z,dtype=bool),z,noisy)
        self.assertTrue(info["used"])
        self.assertLess(np.median(np.abs(corrected-z)),.0001)
        _,info = register_range(c,np.ones_like(z,dtype=bool),z,z+.15)
        self.assertFalse(info["used"])

    def test_antipode_recovers_shared_outline_without_fitting_its_depth(self):
        from sculpt.opposite import antipode
        front,back=ball(),ball(180)
        wrong=replace(back,camera=Camera(orbit(177,1),48.,[36.8,35.6,2.4]))
        fitted,stats=antipode(front,wrong)
        self.assertTrue(stats['accepted'])
        self.assertLess(stats['after']['p95']*fitted.scale,.1)
        self.assertLess(abs(fitted.scale-47.321),.04)
        self.assertEqual(fitted.offset[2],2.4)
        with self.assertRaises(ValueError):
            antipode(front,ball(90))

    def test_held_depth_offsets_keep_every_projected_pixel(self):
        from sculpt.opposite import range_origin
        a,b=ball(),ball(42)
        incoming=replace(b,camera=replace(b.camera,offset=b.camera.offset+[0,0,.026]))
        changed,check=range_origin([a],incoming)
        self.assertTrue(check['accepted'])
        self.assertLess(abs(changed.offset[2]),.003)
        np.testing.assert_array_equal(changed.R,incoming.camera.R)
        np.testing.assert_array_equal(changed.offset[:2],incoming.camera.offset[:2])
        self.assertEqual(changed.scale,incoming.camera.scale)
        unmodified,check=range_origin([a],incoming,max_step=.01)
        self.assertFalse(check['accepted'])
        self.assertIs(unmodified,incoming.camera)

    def test_silhouette_witness_ignores_depth_and_accepts_substep_hits(self):
        from sculpt.consistency import impossible
        front = ball()
        peers = [ball(85,10),ball(-90),ball(155,-15)]
        self.assertFalse(impossible(front,peers,1.,step=.023,tolerance=.5).any())
        thin = np.zeros_like(front.foreground)
        thin[28:41,36]=True
        back = replace(ball(180),foreground=thin,valid=thin)
        shifted=replace(peers[1],foreground=thin,valid=thin,
                        camera=Camera(orbit(-90,0),47.321,[36.55,36,0]))
        rejects=impossible(front,[back,shifted],1.,step=.05,tolerance=.5)
        self.assertFalse(rejects[30:39,36].any())
        self.assertTrue(rejects[36,16])
        self.assertFalse((rejects&~front.foreground).any())
        with self.assertRaises(ValueError):
            impossible(front,[front],1.)
        with self.assertRaises(ValueError):
            impossible(front,[replace(back,foreground=np.ones_like(thin))],1.)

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
