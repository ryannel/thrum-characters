"""Small synthetic fixtures for the master cut, the wardrobe fit and strand colour."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from hair_contact import Contacts
from hair_drape import dress,lengths,settle
from hair_guides import Locks,define_locks
from hair_palette import pigment_samples


class Plane:
    center=np.zeros(3)
    trim=Contacts.trim

    def __init__(self,y):
        self.y=y

    def height(self,p):
        return np.full(p.shape[:-1],self.y)


def head(y):
    return SimpleNamespace(contacts=Plane(y),center=np.zeros(3),axes=np.ones(3)*70,
                           surface=lambda u:u*50,clear=lambda p,*args,**kwargs:p.copy(),
                           ipd=64,cfg=dict(volume=True,clump=.8,curl=1.,silver=.25,seed=95))


def locks(points):
    n=len(points)
    return Locks(points,np.arange(n),np.tile([1.,0.,0.],(n,1)),
                 np.zeros(n,bool),np.zeros(n,bool),np.zeros(n),np.ones(n))


class Wardrobe(unittest.TestCase):
    def test_replay_preserves_sparse_haircut_and_override_is_local(self):
        from dataclasses import replace
        import io
        t=np.linspace(0,1,65)
        paths=np.array([np.c_[60+55*t,83-a*t,5*np.sin(t*7)] for a in (93.,37.,38.)])
        g=locks(paths.copy())
        self.assertIs(g.growth(),g)
        sparse=paths[[0,2]].copy()
        sparse[:,-1,1]-=2.
        g=replace(g,tip_cut=np.array([2.,0.,2.]),uncut=sparse)
        for original in (g,g.growth()):
            stream=io.BytesIO()
            original.save(stream)
            stream.seek(0)
            with np.load(stream,allow_pickle=False) as data:
                self.assertEqual('uncut' in data,len(original.uncut)>0)
                restored=Locks(**data)
            np.testing.assert_array_equal(restored.points,original.points)
            np.testing.assert_array_equal(restored.growth().points,original.growth().points)
        worn=dress(head(2.),g)
        np.testing.assert_array_equal(worn.tip_cut,[0.,0.,2.])
        np.testing.assert_array_equal(worn.growth().points[0],worn.points[0])
        np.testing.assert_array_equal(worn.growth().points[2],sparse[1])
        worn.override(np.ones(3,bool))
        self.assertIs(worn.growth(),worn)
        np.testing.assert_array_equal(g.tip_cut,[2.,0.,2.])
        np.testing.assert_array_equal(g.uncut,sparse)
        with self.assertRaises(ValueError):replace(g,uncut=sparse[:1])
        with self.assertRaises(ValueError):replace(g,tip_cut=np.array([2.,0.,-1.]))
        with self.assertRaises(ValueError):replace(g,observed=np.array([2,0,0]))
        with self.assertRaises(ValueError):replace(g,release=np.array([0.,0.,.2]))
        with self.assertRaises(ValueError):replace(g,uncut=sparse+1.)

    def test_preserve_master_and_bend_over_collar(self):
        t=np.linspace(0,1,65)
        paths=np.array([np.c_[60+55*t,83-93*t,5*np.sin(t*7)],
                        np.c_[60+55*t,83-37*t,5*np.cos(t*7)]])
        g=locks(paths.copy())
        s=head(2)
        worn=dress(s,g)
        self.assertEqual(s.drape['bent'],1)
        self.assertEqual(s.drape['fallback'],0)
        np.testing.assert_array_equal(worn.points[:,0],paths[:,0])
        np.testing.assert_array_equal(worn.points[1],paths[1])
        np.testing.assert_array_equal(g.points,paths)
        self.assertGreaterEqual(worn.points[:,:,1].min(),4.4)
        self.assertGreater(lengths(worn.points)[0],.92*lengths(paths)[0])
        self.assertTrue(np.all(lengths(worn.points)<=lengths(paths)+1e-6))
        np.testing.assert_array_equal(dress(head(-50),g).points,paths)
        np.testing.assert_array_equal(dress(s,g).points,worn.points)

    def test_thin_collar_between_samples(self):
        from hair_segments import Surface
        from hair_drape import guard_spans
        s=head(-100)
        s.contacts.outfit=Surface([[5,-2,-2],[5,2,-2],[5,0,2]],[[0,1,2]])
        path=np.array([[[0.,0,0],[2.,0,0],[4.,0,0],[6.,0,0],[8.,0,0]]])
        for cubic in (False,True):
            q=path.copy()
            self.assertEqual(guard_spans(s,q,cubic),1)
            np.testing.assert_array_equal(q[:,0],path[:,0])
            self.assertLess(q[0,-1,0],5.)
            self.assertEqual(guard_spans(s,q,cubic),0)

    def test_buried_tip_has_bounded_fallback(self):
        t=np.linspace(0,1,65)
        q=np.c_[20+t,90-180*t,30+t][None]
        fitted,stats=settle(Plane(5),q)
        self.assertEqual(stats['fallback'],1)
        self.assertGreaterEqual(fitted[:,:,1].min(),7.4)
        np.testing.assert_array_equal(fitted[:,0],q[:,0])

    def test_coherent_locks_leave_traces_and_opposing_paths_alone(self):
        t=np.linspace(0,1,65)
        q=np.c_[80+8*np.sin(10*t),90-110*t,30+t]
        paths=np.stack([q,q+[1,0,0],q+[2,0,0],q[::-1],q+[3,0,0]])
        g=locks(paths.copy())
        g.observed[2]=3
        g.release[4]=.8
        s=head(-100)
        define_locks(s,g)
        self.assertEqual(s.lock_fit['followers'],1)
        np.testing.assert_array_equal(g.points[[2,4]],paths[[2,4]])
        np.testing.assert_array_equal(g.points[:,0],paths[:,0])
        self.assertLess(np.linalg.norm(g.points[0,32]-g.points[1,32]),1.)

    def test_pigment_tracks_roots_and_is_stable_across_outfits(self):
        s=head(-20)
        cloud=SimpleNamespace(positions=np.random.default_rng(42).normal(size=(800,4,3))*50)
        samples=pigment_samples(s,cloud)
        self.assertEqual((samples<0).sum(),200)
        cloud.positions[:,1:]+=35
        np.testing.assert_array_equal(samples,pigment_samples(s,cloud))
        for fraction in (0.,1.):
            s.cfg['silver']=fraction
            self.assertEqual((pigment_samples(s,cloud)<0).sum(),int(fraction*800))
