"""Audit only like-for-like frames. Resolve edges on the actual mobile surfaces."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('scripts','pipeline')]
from check_lip_join import digest,edges,interior,paired,parts,pixels,project


class LipJoin(unittest.TestCase):
    def setUp(self):
        frame=dict(file='a.png',yaw=30,sha256='sha')
        pose=dict(source='prior',controls=dict(jawOpen=.4),frames=[frame])
        self.base=dict(mesh='head',subject='study',lighting='Capture',mode='Beauty',
                       width=20,height=20,camera=dict(heightMm=2.,pupilSpanMm=60.,targetMm=[0.,0.,0.]),
                       poses=dict(A=pose))

    def test_matched_pose_or_error(self):
        def match(other):return list(paired(self.base,other,'study','head'))
        self.assertEqual(len(match(self.base)),1)
        for key,val in [('subject','second'),('mesh','new'),('height',100),('camera',{}),
                        ('lighting','Overcast'),('mode','Clay')]:
            with self.subTest(key),self.assertRaises(ValueError):match({**self.base,key:val})
        for key,val in [('controls',{}),('source','capture'),('frames',[]),
                        ('frames',[dict(yaw=-30)]),('frames',[dict(yaw=30)]*2)]:
            other=copy.deepcopy(self.base)
            other['poses']['A'][key]=val
            with self.subTest(key),self.assertRaises(ValueError):match(other)

    def test_changed_pixels_and_path(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            p=folder/'first.png'
            cv2.imwrite(str(p),np.zeros((16,18,3),'B'))
            f=dict(file=p.name,sha256=digest(p))
            rgb=pixels(folder,f,(16,18))
            self.assertEqual(rgb.shape,(16,18,3))
            with self.assertRaises(ValueError):pixels(folder,f,(18,16))
            with self.assertRaises(ValueError):pixels(folder,dict(f,file='../first.png'),(16,18))
            cv2.imwrite(str(p),255-rgb)
            with self.assertRaises(ValueError):pixels(folder,f,(16,18))

    def test_boundary_and_distance(self):
        mask=np.zeros((25,35),'B')
        mask[:,:17]=parts.index('Mouth')+1
        mask[:,17:]=parts.index('Tongue')+1
        s=np.ones_like(mask)
        z=np.where(np.arange(35)[None,:]<17,21.,3.)+np.zeros_like(mask)
        lit=np.where(z>3.,33.,66.)
        fixed=np.where(z>3.,48.,66.)
        self.assertIsNone(edges(mask,s,z,.1,lit,fixed,1,'Face'))
        self.assertIsNone(edges(mask,s,z,.1,lit,fixed,-1,'Tongue'))
        e=edges(mask,s,z,.1,lit,fixed,1,'Tongue')
        self.assertEqual(e['samples'],25)
        self.assertEqual(e['medianDepthStepMm'],18.)
        self.assertEqual(e['before']['p90'],33.)
        self.assertEqual(e['after']['p90'],18.)
        # An intervening sliver of enamel is a different edge.
        mask[:,18]=parts.index('Teeth')+1
        self.assertIsNone(edges(mask,s,z,.1,lit,fixed,1,'Tongue'))

    def test_boundary_pixels_are_excluded_from_controls(self):
        ids=np.zeros((40,60),'B')
        ids[:,15:45]=parts.index('Teeth')+1
        changes=np.zeros_like(ids)
        changes[:,15:17]=37
        self.assertEqual(interior(ids,changes,.1)['Teeth']['overTwo'],0)
        changes[10,28]=10
        result=interior(ids,changes,.1)
        self.assertEqual(result['Teeth']['overTwo'],1)
        self.assertIsNone(result['Tongue']['peak'])

    def test_sample_centres_morph_and_orientation(self):
        # A screen-centred, four-tenths wide panel covers the central four
        # columns. The posed strip moves two whole pixels to the right.
        verts=np.array([[-.2,.3,1],[.2,.3,1],[-.2,-.3,1],[.2,-.3,1]])
        tris=np.array([[0,1,2],[1,2,3]])
        move=np.broadcast_to([.2,0.,0.],verts.shape)
        meshes={k:(verts-[0,0,1],tris,{}) for k in parts}
        meshes['Mouth']=(verts,tris,dict(test=move))
        ends=[-.5,.4,1,.5,.4,1]*2
        profile=dict(ipd=60.,eye=[0,0,0],oralLight=dict(
            rest=ends,split=2,unit=1,originMeters=[0,0,0],deltas={}))
        for t in (0,1):
            ids,side,depth,mm=project(self.base,profile,meshes,dict(test=t),0.)
            y,x=np.nonzero(ids==parts.index('Mouth')+1)
            self.assertEqual(len(x),24)
            self.assertEqual((x.min(),x.max()),(8+t*2,11+t*2))
            self.assertTrue((side[y,x]==np.where(x<10,-1,1)).all())
            self.assertTrue((depth[y,x]==1.).all())
            self.assertAlmostEqual(mm,.1)
