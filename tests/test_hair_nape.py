"""An empty ear channel, a short hem and excess depth are independent observations."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from hair_nape import open_ears, survey, fit, follow_neck, match_fall, stagger, trim_followers


class Profile:
    def __init__(self):
        self.mask=np.zeros((240,300),bool)
        self.mask[60:210,135:180]=True
        self.offset=0.

    def xy(self,p):
        return np.stack([-p[...,2]+self.offset,100.-p[...,1]],axis=-1),p[...,0]


class Nape(unittest.TestCase):
    def setUp(self):
        self.bounds=np.array([[[-83.,-55.,-110.],[-68.,5.,-76.]],
                              [[68.,-55.,-110.],[83.,5.,-76.]]])
        self.views=[None,Profile(),None,Profile()]
        y=np.broadcast_to(np.linspace(44.,-70.,65),(40,65)).copy()
        y[::2]=np.linspace(-48.,-64.,65)
        x=np.linspace(-29.,29.,len(y))[:,None]*np.ones_like(y)
        back=np.full_like(y,-145.)
        self.skin=np.stack([x,y,back],axis=-1)
        self.p=self.skin.copy()
        self.p[...,2]-=35.*np.clip(np.arange(y.shape[1])/12.,0.,1.)

    def test_require_a_visible_gap_and_hair_behind_it_on_both_sides(self):
        self.assertEqual(open_ears(self.bounds,self.views),[1.,1.])
        for i in [1,3]:
            view=self.views[i]
            view.mask[:,70:125]=True
            self.assertIsNone(open_ears(self.bounds,self.views))
            view.mask[:]=False
            self.assertIsNone(open_ears(self.bounds,self.views))
            self.views[i]=Profile()
        self.views[3].offset=260.
        self.assertIsNone(open_ears(self.bounds,self.views))

    def test_short_cut_uses_physical_scale_not_tessellation(self):
        baseline=survey(self.p,self.bounds,self.skin)
        self.assertTrue(0<baseline['amount']<1)
        for k in [.73,1.3]:
            q=survey(np.repeat(self.p*k,3,axis=1),self.bounds*k,
                     np.repeat(self.skin*k,3,axis=1))
            self.assertAlmostEqual(q['amount'],baseline['amount'])
            self.assertAlmostEqual(q['endsMm'],k*baseline['endsMm'])

    def test_leave_long_wide_and_already_tapered_hair_alone(self):
        p=self.p.copy()
        p[:,-1,1]=-125.
        self.assertIsNone(survey(p,self.bounds,self.skin))
        p=self.p.copy()
        p[:,:,0]*=4.
        self.assertIsNone(survey(p,self.bounds,self.skin))
        p=self.p.copy()
        p[p[:,:,1]<-45.,2]=-147.
        self.assertIsNone(survey(p,self.bounds,self.skin))
        self.assertIsNone(survey(p[:6],self.bounds,self.skin[:6]))

    def test_tip_follows_skull_with_stationary_roots_and_no_touch_on_a_tie(self):
        body=SimpleNamespace(ears=SimpleNamespace(bounds=self.bounds),center=np.array([0.,0.,-60.]),
                             axes=np.ones(3),surface=lambda d,margin:self.skin)
        p=self.p.copy()
        fit(body,p,self.views,{'gatheredRegions':[{}]})
        np.testing.assert_array_equal(p,self.p)
        stats={}
        fit(body,p,self.views,stats)
        self.assertGreater(stats['nape']['guides'],0)
        np.testing.assert_array_equal(p[:,0],self.p[:,0])
        self.assertTrue((p[:,-1,2]>self.p[:,-1,2]).all())
        self.assertTrue((p[:,-1,2]<self.skin[:,-1,2]).all())
        self.assertTrue(np.all(np.isfinite(p)))

    def test_only_a_return_surrounded_by_falling_neighbours_is_relaxed(self):
        for scale in (.65,1.,1.4):
            p=self.p.copy()
            note=survey(p,self.bounds,self.skin)
            p[16:18,-20:,1]=np.linspace(-65.,-52.,20)
            protected=np.arange(len(p))==16
            p*=scale
            original=p.copy()
            for key in list(note):
                if key.endswith('Mm'):note[key]*=scale
            result=match_fall(p,note,-110.*scale,protected)
            self.assertEqual(result['adjusted'],1)
            self.assertGreater(result['removedMm'],9.*scale)
            np.testing.assert_array_equal(p[:,0],original[:,0])
            np.testing.assert_array_equal(p[np.arange(len(p))!=17],original[np.arange(len(p))!=17])
            self.assertLess(p[17,-1,1]-p[17,:,1].min(),2.*scale)
            self.assertTrue(np.isfinite(p).all())

    def test_do_not_shear_real_curls_or_borrow_depth_across_a_gap(self):
        note=survey(self.p,self.bounds,self.skin)
        for count in (1,18,40):
            p=self.p.copy()
            p[:count,-20:,1]=np.linspace(-65.,-52.,20)
            if count!=40:p[:count,:,0]+=64.
            original=p.copy()
            self.assertIsNone(match_fall(p,note,-110.,np.zeros(len(p),bool)))
            np.testing.assert_array_equal(p,original)

    def test_crowded_fall_releases_only_inferred_straight_tips_along_their_paths(self):
        x=np.linspace(-30.,30.,33)
        roots=np.stack([x,np.full_like(x,7.),np.full_like(x,-140.)],1)
        paths=np.linspace(roots,np.tile([0.,-71.,-150.],(len(x),1)),65,axis=1)
        paths[-1,-3,1]-=6. # A returning curl at the same crowded spot.
        protected=np.arange(len(x))%5==0
        order=np.random.default_rng(42).permutation(len(x))
        outputs=[]
        for scale,ids in [(1.,np.arange(len(x))),(.73,order),(1.4,order[::-1])]:
            p=paths[ids]*scale
            note=dict(layerMm=6.*scale,rootsMm=-50.*scale,support=1.)
            result=stagger(p,note,-110.*scale,protected[ids])
            self.assertEqual(result['adjusted'],len(x)-int(protected.sum())-1)
            self.assertLessEqual(result['removedMm'],12.*scale+1.e-4)
            q=p[np.argsort(ids)]
            np.testing.assert_array_equal(q[:,0],roots*scale)
            np.testing.assert_array_equal(q[protected],paths[protected]*scale)
            np.testing.assert_array_equal(q[-1],paths[-1]*scale)
            q/=scale
            changed=q[~protected][:-1]
            self.assertGreater(np.ptp(changed[:,-1,1]),2.)
            # Every new point stays on the straight segment of its original guide.
            vec=changed[:,-1]-changed[:,0]
            old=paths[~protected][:-1,-1]-changed[:,0]
            np.testing.assert_allclose(np.cross(vec,old),0.,atol=1.e-8)
            outputs.append(q)
        for q in outputs[1:]:np.testing.assert_allclose(q,outputs[0],atol=1.e-8)

    def test_short_cut_preserves_the_prefix_of_curved_unevenly_sampled_paths(self):
        x=np.linspace(-30.,30.,33)
        t=np.linspace(0.,1.,65)**1.4
        y=20.-90*t
        z=-140.+3.*np.sin(2.*np.pi*t)
        p=np.stack(np.broadcast_arrays(x[:,None]*(1.-t),y,z),axis=-1)
        old=p.copy()
        note=dict(layerMm=6.,rootsMm=-50.,support=1.)
        result=stagger(p,note,-110.,np.zeros(len(p),bool))
        self.assertEqual(result['adjusted'],len(p))
        tail=np.cumsum(np.linalg.norm(np.diff(old[:,::-1],axis=1),axis=2),axis=1)[:,::-1]
        fixed=tail>=4.*note['layerMm']
        np.testing.assert_array_equal(p[:,:-1][fixed],old[:,:-1][fixed])
        self.assertTrue(np.all(np.diff(p[:,:,1],axis=1)<0.))
        self.assertTrue(np.all(p[:,-1,1]>old[:,-1,1]))

    def test_no_spacing_change_for_a_real_lock_sparse_tips_or_weak_evidence(self):
        note=survey(self.p,self.bounds,self.skin)
        lock=self.p.copy()
        lock[:,-48:]=lock[1,-48:]
        for q in (self.p,lock,lock[:7],np.repeat(lock[:1],30,axis=0)):
            p=q.copy()
            self.assertIsNone(stagger(p,note,-110.,np.zeros(len(p),bool)))
            np.testing.assert_array_equal(p,q)

    def test_followers_do_not_inherit_their_guides_full_reach(self):
        y=np.array([-2.,-17.,-49.,-50.,-51.,-65.,-65.,-65.])
        z=np.full_like(y,-145.)
        p=np.stack([y*0,y,z],axis=1)
        p=np.linspace(p*[1.,0.,1.],p,65,axis=1)
        p[-1,-3,1]-=8.  # returning curl
        cut=np.full(len(y),8.)
        cut[-2]=0.
        original=p.copy()
        note=dict(rootsMm=-50.,earTopMm=5.,layerMm=6.)
        trim_followers(p,cut,note)
        np.testing.assert_array_equal(original[[0,1,-2,-1]],p[[0,1,-2,-1]])
        np.testing.assert_array_equal(original[:,:32],p[:,:32])
        self.assertAlmostEqual(p[-3,-1,1],-57.)
        # No shelf where the inferred guide crosses the lowest roots.
        self.assertTrue(np.all(np.diff(p[2:6,-1,1])<-.9))
        self.assertTrue(np.all(np.diff(p[2:6,:,1])<0.))
        for scale in (.6,1.3):
            q=original*scale
            trim_followers(q,cut*scale,{k:v*scale for k,v in note.items()})
            np.testing.assert_allclose(q,p*scale,atol=1.e-9)

    def test_neck_rays_require_a_hit_and_respect_the_nearest_wall(self):
        class Wall:
            def __init__(self,z):self.z=z
            def test(self,a,b):
                ok=a[:,0]<10.
                return np.where(ok,0,-1),np.where(ok,(self.z-a[:,2])/(b[:,2]-a[:,2]),np.inf)
        p=self.p.copy()
        note=survey(p,self.bounds,self.skin)
        protected=np.arange(len(p))%5==0
        ignored=protected|(p[:,0,0]>=10.)
        peak=follow_neck(p,note,-110.,protected,[Wall(-144.),Wall(-156.)],-60.)
        self.assertGreater(peak,0.)
        np.testing.assert_array_equal(p[ignored],self.p[ignored])
        np.testing.assert_array_equal(p[:,0],self.p[:,0])
        np.testing.assert_array_equal(p[:,:,:2],self.p[:,:,:2])
        self.assertTrue((p[:,-1,2]<=-156.-note['layerMm']+1.e-6).all())
        self.assertTrue(np.isfinite(p).all())
