"""Two-view constraints on synthetic surfaces without anatomical labels."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from depth.authority import assert_locked, hidden_patch
from depth.camera import Camera
from depth.locks import History
from depth.paired import widths
from depth.relief import mesh
from depth.stereo import resolve_rays
from raster import raster


class TwoViews(unittest.TestCase):
    def setUp(self):
        self.front=Camera(np.eye(3),2.,[24,18,0])
        self.side=Camera(Rotation.from_euler('y',-35,degrees=True).as_matrix(),2.,[24,18,0])
        self.y,self.x=np.indices((37,49))
        self.mask=(self.y>=3)&(self.y<=33)&(self.x>=6)&(self.x<=42)
        self.z=np.zeros(self.mask.shape,'f')
        self.n=np.zeros((*self.mask.shape,3),'f')
        self.n[...,2]=1

    def test_widths_ignore_different_pair_depths(self):
        a=np.array([[[8,5],[38,5]],[[14,7],[32,7]],[[13,28],[33,28]]])
        d=np.repeat([[3.],[-5.],[6.]],2,axis=1)
        b=self.side.project(self.front.unproject(np.dstack((a,d))))[...,:2]
        for gauge in (d,d+11):
            c,r=widths(self.front,a,b,gauge,1)
            self.assertAlmostEqual(r['yaw'],35.)
            np.testing.assert_allclose(c.R,self.side.R,atol=1.e-10)
            self.assertAlmostEqual(c.scale,self.side.scale)

    def test_consistent_plane_unchanged_and_unseen_is_no_vote(self):
        f=SimpleNamespace(cam=self.front,mask=self.mask,n=self.n)
        p=SimpleNamespace(cam=self.side,sdf=np.ones_like(self.z),mask=self.mask,
                          n=np.float32(self.n@self.side.R.T))
        ref=(self.x-24)*np.tan(np.deg2rad(35))/2
        q,stats=resolve_rays(f,p,self.z,ref,16)
        np.testing.assert_array_equal(q,self.z)
        self.assertGreater(stats['visible'],0)
        p.sdf[:]=-1
        q,stats=resolve_rays(f,p,self.z,ref,16)
        np.testing.assert_array_equal(q,self.z)
        self.assertEqual(stats['visible'],0)

    def test_conflict_cannot_reverse_neighbours(self):
        f=SimpleNamespace(cam=self.front,mask=self.mask,n=self.n)
        p=SimpleNamespace(cam=self.side,sdf=np.ones_like(self.z),mask=self.mask,
                          n=np.float32(self.n@self.side.R.T))
        p.n[:,24:]=[0.,0.,1.]
        side_z=np.where(self.x<24,-6.,6.)
        q,report=resolve_rays(f,p,self.z,side_z,16.)
        self.assertLessEqual(report['medianCostAfter'],report['medianCostBefore'])
        self.assertGreater(report['improved'],0)
        v,_=mesh(q,self.mask,self.front)
        horizontal=self.side.project(v)[:,0].reshape(31,37)
        self.assertTrue((np.diff(horizontal,axis=1)>0).all())

    def test_hidden_patch_preserves_first_hits_and_cannot_repeat(self):
        v,t=mesh(self.z,self.mask,self.front)
        q=np.float32(self.front.project(v))
        history=History(self.front)
        history.accept('a',self.front,q,t,self.mask,complete=True)
        uv=self.side.project(v)
        seen=raster(uv,t,49,37)[0]>=0
        target=seen|((self.x>35)&(self.x<47)&(self.y>=5)&(self.y<=31))
        normal=np.float32(self.n@self.side.R.T)
        extra,faces,support,stats=hidden_patch(q,t,self.front,self.side,self.z-5,
                                              target,16.,frame=(49,37),normal=normal)
        faces,_=history.clip(extra,faces)
        self.assertTrue(len(faces))
        merged=np.vstack([q,extra])
        triangles=np.vstack([t,len(q)+faces])
        n=np.zeros((len(merged),3),np.uint8)
        assert_locked(q,t,n[:len(q)],merged,triangles,n,(49,37))
        history.accept('b',self.side,merged,triangles,target)
        self.assertEqual(history.verify(merged,triangles)['a']['changed'],0)
        repeat,_=history.clip(extra,faces)
        # Faces fully hidden in both views can survive clipping. They
        # must not contribute even one extra visible pixel.
        again=history.verify(merged,np.vstack([triangles,len(q)+repeat]))
        self.assertEqual(again,{'a':{'changed':0,'filled':0},'b':{'changed':0,'filled':0}})
        n[0]=255
        with self.assertRaises(ValueError):
            assert_locked(q,t,np.zeros_like(n[:len(q)]),merged,triangles,n,(49,37))

    def test_patch_reporting_independent_of_location(self):
        from depth.stereo import deviations
        a=self.z.copy()
        a[17:23,28:35]=56.
        a[10,12]=80
        covered=self.mask.copy()
        covered[16,28:35]=False
        covered[16,2:4]=True
        report=deviations(a,self.mask,covered,self.mask)
        self.assertEqual(report['missing']['pixels'],7)
        self.assertEqual(report['extra']['pixels'],2)
        self.assertEqual(report['errors']['45']['largest'][0],
                         {'box':[28,17,7,6],'count':42})

    def test_far_extension_keeps_subpixel_front_codes(self):
        from depth.breaks import extend_far_edge
        from raster import interp
        z=self.z.copy()
        z[:,24:]=-12.
        v,t=mesh(z,self.mask,self.front)
        q=np.float32(self.front.project(v))
        n=np.arange(q.size,dtype=np.uint8).reshape(q.shape)
        split=np.ptp(q[t,2],axis=1)>5
        a,b,c=extend_far_edge(q,t,n,split)
        h,r,d=raster(q*[2,2,1],t,97,73)
        j,s,e=raster(a*[2,2,1],b,97,73)
        self.assertTrue(split.any())
        np.testing.assert_array_equal(h>=0,j>=0)
        np.testing.assert_array_equal(d[::2,::2],e[::2,::2])
        np.testing.assert_array_equal(interp(n,t,h[h>=0],r[h>=0]),interp(c,b,j[j>=0],s[j>=0]))

    def test_smooth_plane_needs_no_split_in_either_direction(self):
        from depth.breaks import separate
        v,t=mesh(self.z,self.mask,self.front)
        q=np.float32(self.front.project(v))
        colors=np.tile(np.uint8([128,128,255]),(len(q),1))
        for turn in (-35,35):
            other=Camera(Rotation.from_euler('y',turn,degrees=True).as_matrix(),2.,[24,18,0])
            actual,cuts=separate(q,t,colors,self.front,other,(49,37),self.n)
            self.assertFalse(cuts.any())
            np.testing.assert_array_equal(q,actual)

    def test_no_extension_without_new_evidence(self):
        v,t=mesh(self.z,self.mask,self.front)
        q=np.float32(self.front.project(v))
        seen=raster(self.side.project(v),t,49,37)[0]>=0
        extra,faces,support,stats=hidden_patch(q,t,self.front,self.side,self.z,seen,
                                              16.,frame=(49,37))
        self.assertEqual(len(faces),0)
        self.assertEqual(len(extra),0)
        self.assertEqual(stats['newRays'],0)

    def test_silhouette_rejects_spill_without_filling_gaps_by_stretch(self):
        from depth.stereo import envelope
        v,t=mesh(self.z,self.mask,self.front)
        q=np.float32(self.front.project(v))
        seen=raster(self.side.project(v),t,49,37)[0]>=0
        target=seen.copy()
        target[9:15,:14]=False
        target[19:24,5:14]=True
        out,info=envelope(q,self.front,self.side,target,16.)
        np.testing.assert_array_equal(q[:,:2],out[:,:2])
        self.assertTrue((out[:,2]<=q[:,2]).all())
        self.assertTrue((out[:,2]<q[:,2]).any())
        self.assertLess(info[-1]['outside'],info[0]['outside'])

    def test_detects_ramp_without_changing_primary_samples(self):
        from depth.breaks import separate,extend_far_edge
        from raster import interp
        z=np.broadcast_to(np.clip(24-self.x,-2,2)*10.,self.mask.shape)
        v,t=mesh(z,self.mask,self.front)
        q=np.float32(self.front.project(v))
        colors=np.tile(np.uint8([128,128,255]),(len(q),1))
        a,cuts=separate(q,t,colors,self.front,self.side,(49,37),self.n)
        self.assertTrue(cuts.any())
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(q[:,:2],a[:,:2])
        b,faces,n=extend_far_edge(a,t,colors,cuts)
        hit,weights,_=raster(b,faces,49,37)
        np.testing.assert_array_equal(hit>=0,self.mask)
        np.testing.assert_array_equal(interp(n,faces,hit[self.mask],weights[self.mask]),colors)
