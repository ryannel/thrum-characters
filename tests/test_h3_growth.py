"""Small surfaces for chronological growth, camera locks and patch joining."""
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np


ROOT=Path(__file__).resolve().parents[1]
with patch.object(sys,'path',[str(ROOT/'proof/83-body'),str(ROOT/'pipeline'),*sys.path]):
    from h3_opening import extract, commit, select, append_order, check_visible
    from h3_realign import ceiling, registration_record
    from h3_growth import store, restore
    from h3_landmarks import ray_offsets
    from h3_advance import retreat, feather
    from h3_bends import bends
    from h3_lock_audit import measured, preserve, saved_normals
    from h3_ordered import witness, guard
    from h3_fair import Screen, advance
    import h3_gradient, h3_dorsal
    from depth.shell import field, surface
    from sculpt.evidence import Camera, View, orbit
    from sculpt.sequence import front_camera, compare
    from sculpt.surface import Surface


def ball():
    y,x=np.mgrid[-25:26,-25:26]/140.
    z=np.sqrt(np.maximum(.149**2-x*x-y*y,0.)).astype('f')
    normal=np.stack([x,-y,z],axis=-1).astype('f')/.149
    c=Camera(orbit(0,0),140.,[25,25,0])
    view=front_camera(View('Front',c,z,z>0,normal,foreground=z>0))
    return view


def image(view):
    return field.Exposure(view.name,view.camera,view.foreground,view.z,view.normal,view.valid)


def rotate(view,yaw):
    cam=Camera(orbit(yaw,0),view.camera.scale,view.camera.offset)
    return replace(view,name=str(yaw),camera=cam)


def frame(v):
    return dict(name=v.name,**v.record())


class LockedGrowth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first=ball()
        cls.angle=rotate(cls.first,53)
        cls.back=rotate(cls.first,180)
        m,_=extract(cls.first,image(cls.first),pitch=.011,passes=1,steps=0)
        cls.solid,cls.sheet,cls.idx=commit(m,cls.first)

    def test_connected_hollow_reveals_append_only(self):
        full,part,idx=self.solid,self.sheet,self.idx
        self.assertTrue(surface.topology(full.xyz,full.faces)['closed'])
        self.assertGreater(part.topology()['boundaryEdges'],0)
        self.assertEqual(part.topology()['components'],1)
        self.assertLess(len(part.faces),len(full.faces))
        frames=[frame(self.first)]
        saved=witness(part,frames)
        for view in (self.angle,self.back):
            new,patch,index=commit(full,view,idx,seal=view is self.back)
            np.testing.assert_array_equal(patch.xyz[:len(part.xyz)],part.xyz)
            np.testing.assert_array_equal(patch.faces[:len(part.faces)],part.faces)
            self.assertLessEqual(compare(view,patch)['iou'],ceiling(compare(view,part)))
            frames.append(frame(view))
            now=witness(patch,frames)
            guard(saved,now)
            saved=now
            full,part,idx=new,patch,index
        self.assertTrue(surface.topology(part.xyz,part.faces)['closed'])
        self.assertEqual(len(part.faces),len(self.solid.faces))

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as path:
            folder=Path(path)
            store(folder,self.solid,self.idx)
            m,v,n=restore(folder)
            part,idx=select(m,np.arange(n,dtype='i'),v)
            check_visible(m,self.first,part,idx)
            np.testing.assert_array_equal(part.faces,self.sheet.faces)
            np.testing.assert_array_equal(part.xyz,self.sheet.xyz)
            with self.assertRaises(ValueError):
                store(folder,m,(v,self.idx[1][::-1]))
            with self.assertRaises(ValueError):
                append_order(np.array([1]),np.array([1,0],bool))

    def test_screened_steps_protect_both_raster_scales(self):
        front=[self.first]
        signed=witness(self.solid,[frame(self.first)])
        for move,view,kwargs in [
            (advance,self.angle,dict(along=True,steps=2,radius=.016,scale=.02)),
            (h3_gradient.advance,self.angle,dict(steps=1)),
            (h3_dorsal.advance,self.back,dict(strain=.5,parts=3))]:
            with self.subTest(operation=move.__module__):
                other,data=move(self.solid,self.idx,front,image(view),**kwargs)
                self.assertGreater(data['moved'],0)
                self.assertEqual(signed,witness(other,[frame(self.first)]))
                np.testing.assert_array_equal(self.sheet.xyz,other.xyz[self.idx[0]])
        with self.assertRaises(ValueError):
            h3_dorsal.advance(self.solid,self.idx,front,image(self.angle))

    def test_reject_moving_a_locked_point(self):
        v=self.solid.xyz
        fixed=np.zeros(len(v),bool)
        fixed[self.idx[0]]=1
        with self.assertRaises(ValueError):
            Screen(v,self.solid.faces,fixed,0.)
        new=v.copy()
        new[fixed,2]+=.01
        with self.assertRaises(ValueError):
            retreat(self.solid,new,[('Front',self.first.camera,self.first.z.shape)],fixed)
        shift=v-new
        limited=feather(self.solid,shift,fixed,.032)
        self.assertEqual(float(np.max(limited[fixed])),0.)
        self.assertLessEqual(float(np.max(limited)),1.)
        self.assertTrue((limited==1.).any())

    def test_exported_normals_lock_only_on_visible_vertices(self):
        anchors=measured(self.solid,frame(self.first))
        with tempfile.TemporaryDirectory() as path:
            glb=Path(path)/'test.glb'
            self.solid.export(glb,np.ones(len(anchors),'f'))
            axes=saved_normals(glb,len(anchors))
            with self.assertRaises(ValueError):
                saved_normals(glb,len(anchors)+1)
        current=axes.copy()
        current[~anchors]*=-1.
        self.assertFalse(np.array_equal(axes,current))
        preserve(self.solid,current,self.solid,axes,anchors)
        current[np.flatnonzero(anchors)[0],0]+=.001
        with self.assertRaisesRegex(ValueError,'normal'):
            preserve(self.solid,current,self.solid,axes,anchors)
        with self.assertRaisesRegex(ValueError,'coordinate'):
            preserve(replace(self.solid,faces=self.solid.faces[::-1]),axes,self.solid,axes,anchors)

    def test_crease_count_excludes_cut_edges(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
        m=Surface(v,np.array([[0,1,2],[0,3,1]],'i'),np.zeros(4))
        self.assertEqual(bends(m)['count'],1)
        self.assertAlmostEqual(bends(m)['metres'],1.)
        self.assertEqual(bends(m,degrees=91)['count'],0)
        with self.assertRaises(ValueError):
            bends(replace(m,faces=np.vstack([m.faces,m.faces[0]])))

    def test_camera_updates_keep_original_measurements_and_controls(self):
        views=[self.first,self.angle]
        record=dict(frames=[frame(v) for v in views],sequence=dict(control=[self.angle.name]))
        a=registration_record(record,views)
        b=registration_record(record,[replace(self.first,camera=self.back.camera),self.angle])
        self.assertNotEqual(a['calibration'],b['calibration'])
        with self.assertRaises(ValueError):
            registration_record(record,[self.first,replace(self.angle,camera=self.back.camera)])
        with self.assertRaises(ValueError):
            registration_record(record,[replace(self.first,z=self.first.z+1.),self.angle])

    def test_sparse_depth_rejects_rear_and_occluded_eye(self):
        x=np.array([[0,.12,.08],[.032,.15,.06],[-.032,.15,.06]])
        front=self.first.camera
        samples=[]
        for i,yaw in enumerate([77,-71,179,5]):
            cam=rotate(self.first,yaw).camera
            pixels=cam.project(x-[0.,0.,.026])
            pixels[:,2]=1.
            pixels[2 if yaw>0 else 1,0]+=3.
            samples.append((str(i),cam,pixels))
        data=ray_offsets(front,x,samples)
        self.assertAlmostEqual(data['shift'],-.026,places=7)
        self.assertEqual([o['indices'] for o in data['observations']],[[0,1],[0,2]])
        with self.assertRaises(ValueError):
            ray_offsets(front,x,samples[2:])
