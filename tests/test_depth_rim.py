"""Directional strain near a silhouette uses neither topology names nor axes."""
from pathlib import Path
from dataclasses import replace
import sys
import unittest
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'pipeline'),str(ROOT/'proof/78-depth')]
from depth.camera import Camera
from depth.rays import View
from rim_strain import prepare
from flat_lines import mask,measure,heights
from rim_scale import separate
from rim_obstacle import envelope,proposal


class RimStrain(unittest.TestCase):
    def setUp(self):
        self.v=np.array([[0.,0.,0.],[0.,2.,0.],[0.,2.,3.],[0.,0.,3.]])
        self.t=np.array([[0,1,2],[0,2,3]])
        self.c=Camera(np.eye(3),4.,[12.,12.,0.])
        self.field=np.indices((25,25))[1].astype(float)-12
        self.gradient=np.stack(np.gradient(self.field)[::-1],axis=2)
        self.maps=tuple(sparse.eye(12,format='csr')[i*4:i*4+4] for i in range(3))

    def operator(self,units=1.,R=np.eye(3),v=None,t=None,**kwargs):
        cam=Camera(R.T,self.c.scale/units,self.c.offset)
        return prepare(((self.v if v is None else v)@R.T)*units,self.t if t is None else t,self.maps,
                       cam,self.field,self.gradient,units,5.*units,**kwargs)

    def test_derivative_energy_and_fixed_point(self):
        q=self.operator()
        dx=np.zeros_like(self.v)
        np.testing.assert_array_equal(q.residual(dx),0.)
        dx[:,0]=self.v[:,2]*.75
        np.testing.assert_allclose(q.residual(dx),-.75)
        np.testing.assert_allclose(q.jacobian@dx.T.ravel(),.75)
        self.assertAlmostEqual(q.weight@q.residual(dx)**2,6*25*.75**2)

    def test_parallel_translation_and_inplane_growth(self):
        q=self.operator()
        d=np.zeros_like(self.v)+[.8,.7,1.]
        d[:,0]+=self.v[:,1]*.6
        d[:,1]+=self.v[:,2]*.5
        d[:,2]+=self.v[:,2]*.8
        np.testing.assert_allclose(q.residual(d),0.,atol=1.e-14)

    def test_rotation_and_scale(self):
        R=Rotation.from_rotvec([.2,.5,-2.]).as_matrix()
        d=np.arange(12).reshape(4,3)/9.
        u=.001
        a,b=self.operator(),self.operator(u,R)
        np.testing.assert_allclose(a.residual(d),b.residual(d@R.T*u))
        np.testing.assert_allclose(a.weight*u**4,b.weight)

    def test_two_half_votes_equal_one_and_taper(self):
        q=self.operator()
        a=self.operator(vote=.5)
        np.testing.assert_allclose(a.weight*2,q.weight)
        b=self.operator(v=self.v+[1.,0.,0.])
        np.testing.assert_allclose(q.weight*np.exp(-.5),b.weight)

    def test_inactive_or_out_of_frame_face(self):
        for v in (self.v+[25.,0.,0.],self.v[:,[2,1,0]],self.v*0):
            q=self.operator(v=v)
            self.assertEqual(len(q.weight),0)
            self.assertEqual(q.residual(v).shape,(0,))
            self.assertEqual(q.jacobian.shape,(0,12))

    def test_winding_is_unobservable(self):
        a,b=self.operator(),self.operator(t=self.t[:,::-1])
        np.testing.assert_allclose(a.weight,b.weight)
        np.testing.assert_allclose(a.jacobian.toarray(),b.jacobian.toarray())


class HeatBands(unittest.TestCase):
    def setUp(self):
        x,y=np.meshgrid(np.arange(5.),np.arange(5.))
        self.v=np.c_[x.ravel(),y.ravel(),x.ravel()*0.]
        index=np.arange(25).reshape(x.shape)[:-1,:-1].ravel()
        self.t=np.vstack((index[:,None]+[0,1,6],index[:,None]+[0,6,5]))

    def test_constant_and_units(self):
        v=self.v
        h,_=separate(v,self.t,v*0+[.7,1.,5.],1.,.5)
        np.testing.assert_allclose(h,0.,atol=1.e-14)
        a,b=separate(v,self.t,v,1.,.5)
        u=.001
        c,d=separate(v*u,self.t,v*u,u,u*.5)
        np.testing.assert_allclose(c/u,a,atol=1.e-14)
        np.testing.assert_allclose(d/u,b,atol=1.e-14)
        np.testing.assert_allclose(a+b,v,atol=1.e-14)

    def test_blur_is_intrinsic_and_attachments_are_fixed(self):
        vertices=np.vstack((self.v,self.v+[0,0,.001]))
        faces=np.vstack((self.t,self.t+25))
        delta=vertices*0.
        delta[12,2]=1.
        lock=np.zeros(len(vertices),bool)
        lock[0]=True
        high,low=separate(vertices,faces,delta,2.,.5,fixed=lock)
        np.testing.assert_array_equal(low[25:],0.)
        np.testing.assert_array_equal(high[lock],0.)
        self.assertGreater(low[1,2],0.)
        self.assertGreater(high[12,2],.5)
        self.assertLess(high[11,2],0.)
        self.assertEqual(low[0,2],0.)

    def test_minimum_extension_uses_only_strongest_repeated_contact(self):
        axes=np.array([[0.,0.,1.],[0.,0.,1.],[1.,0.,0.]])
        indices=np.array([9,9,15])
        rhs=np.array([.3,.15,.1])
        fixed=np.zeros(25,bool)
        fixed[0]=True
        out=[]
        for u in (1.,.001):
            correction,record=envelope(self.v*u,self.t,~fixed,indices,axes,rhs*u,1.5*u)
            self.assertLess(record['violation'],u*1.e-4)
            self.assertAlmostEqual(correction[9,2]/u,.3,places=4)
            self.assertAlmostEqual(correction[15,0]/u,.1,places=4)
            np.testing.assert_array_equal(correction[0],0.)
            np.testing.assert_array_equal(correction[:,1],0.)
            self.assertGreater(correction[8,2],0.)
            out.append(correction/u)
        np.testing.assert_allclose(*out,atol=1.e-11)

    def test_unchanged_coverage_has_no_contact_term(self):
        v=self.v
        view=View('arbitrary',Camera(np.eye(3),1.,[0.,4.,0.]),np.zeros((5,5)),np.ones((5,5),bool))
        move=v+[0.,0.,1.]
        for offset in (move,v):
            result,info=proposal(v,offset,self.t,lambda:[view],1.)
            np.testing.assert_array_equal(result,offset)
            self.assertEqual(info['steps'],0)


class SourceLines(unittest.TestCase):
    def setUp(self):
        y,x=np.indices((7,13),dtype=float)
        self.z=.5*x+.2*y
        self.normal=np.broadcast_to([-.5,.2,1.],(*x.shape,3)).copy()
        self.normal/=np.linalg.norm(self.normal,axis=2,keepdims=True)
        self.view=View('arbitrary',Camera(np.eye(3),1.,[0.,0.,0.]),self.z,
                       np.ones_like(x,dtype=bool),self.normal)

    def test_domain_and_scale(self):
        for axis,count in [(1,7*9),(0,3*13)]:
            selected,audit=mask(self.view,1,axis,.01)
            self.assertEqual(audit['flatBoth'],count)
            result,passed=measure(self.z,selected,1,axis,.01)
            np.testing.assert_array_equal(passed,selected)
            self.assertEqual(result['agreeing'],count)
            self.assertAlmostEqual(result['p95'],0.)

    def test_missing_between_chord_samples_is_failure(self):
        selected,_=mask(self.view,2,1,.1)
        z=self.z.copy()
        z[3,5]=np.nan
        result,passed=measure(z,selected,2,1,.1)
        self.assertTrue(selected[3,6])
        self.assertFalse(passed[3,6])
        self.assertEqual(result['missing'],5)
        self.assertIsNone(result['p95'])
        self.assertEqual(result['holes']['largest'],5)

    def test_slope_and_source_disagreement(self):
        normal=self.normal.copy()
        normal[3,4]=[.8,0.,.6]
        selected,a=mask(replace(self.view,normal=normal.copy()),2,1,.1)
        self.assertFalse(selected[3,6])
        self.assertGreater(a['flatDepth'],a['flatBoth'])
        self.assertTrue(mask(self.view,1,0,.1)[0][3,6])
        normal[3,5]=0.
        self.assertFalse(mask(replace(self.view,normal=normal),2,1,.1)[0][3,8])
        z=self.z.copy()
        z[3,6]+=2.
        self.assertAlmostEqual(heights(z,1,0)[3,6],2.)
        self.assertFalse(mask(replace(self.view,z=z),1,0,.1)[0][3,6])


if __name__=='__main__':
    unittest.main()
