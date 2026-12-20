"""Independent camera costs, active inequalities and a consistent fixed point."""
from pathlib import Path
import sys
import unittest
from dataclasses import replace
import numpy as np
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from depth import fusion
from depth.rays import View,face_geometry
from depth.camera import Camera
from depth.continuation import Channels,joint,project,risk,solve
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'proof/78-depth'))
import mutual


class Descent(unittest.TestCase):
    def test_strict_direction_shares_descent_equally_when_disjoint(self):
        x,log=joint(sparse.eye(3),np.array([3.,-4.,0.]),
                             [[10.,0.,0.],[0.,.1,0.],[0.,0.,1.],[0.,.1,0.]])
        np.testing.assert_allclose(x,np.full(3,5/np.sqrt(3.)),atol=1.e-6)
        self.assertAlmostEqual(log['minimumCosine'],1./np.sqrt(3.),places=6)
        self.assertLess(log['upperCosine']-log['minimumCosine'],1.e-6)

    def test_strict_direction_preserves_the_original_metric_norm(self):
        H=np.array([[4.,1.],[1.,2.]])
        b=np.array([5.,-2.])
        x,log=joint(sparse.csc_matrix(H),b,[[1.,0.],[0.,1.],[1.,1.]])
        self.assertGreater(min(log['projected']),0.)
        self.assertAlmostEqual(x@H@x,b@np.linalg.solve(H,b))
        self.assertAlmostEqual(x[0]/x[1],1./np.sqrt(2.))

    def test_strict_direction_detects_opposite_and_zero_cones(self):
        x,log=joint(sparse.eye(2),np.array([1.,2.]),[[1.,0.],[-1.,0.],[0.,0.]])
        self.assertIn('fallback',log)
        np.testing.assert_allclose(x,[0.,2.],atol=1.e-12)
        y,info=joint(sparse.eye(2),np.zeros(2),[[0.,0.]])
        np.testing.assert_array_equal(y,0.)
        self.assertEqual(info['unconstrained'],[0.])

    def test_production_direction_matches_the_independent_pilot(self):
        for directions in ([[1.,0.],[0.,1.]],[[1.,0.],[-1.,0.],[0.,0.]],[[1.,0.],[1.,0.]]):
            args=(sparse.diags([4.,9.]),np.array([3.,-4.]),directions)
            x,a=joint(*args)
            y,b=mutual.project(*args)
            np.testing.assert_array_equal(x,y)
            self.assertEqual(a,b)
        with self.assertRaises(ValueError):
            joint(sparse.eye(2),np.ones(2),[[np.nan,1.]])

    def test_metric_projection_preserves_the_unconstrained_component(self):
        A=sparse.csc_matrix([[3.,1.],[1.,2.]])
        x,log=project(A,np.array([2.,-3.]),[[0.,1.],[0.,1.],[1.,0.],[0.,0.]])
        np.testing.assert_allclose(x,[2./3.,0.],atol=1.e-12)
        self.assertLess(min(log['unconstrained']),0.)
        self.assertGreaterEqual(min(log['projected']),-1.e-12)

    def test_opposite_demands_cannot_push_the_other_camera(self):
        A=sparse.eye(3)
        x,_=project(A,np.array([3.,1.,-2.]),[[.1,0.,0.],[-500.,0.,0.],[0.,1.,0.]])
        np.testing.assert_allclose(x,[0.,1.,-2.],atol=1.e-12)

    def setUp(self):
        self.v=np.array([[-10.,-9.,3.],[10.,-9.,2.],[10.,9.,2.],[-10.,9.,3.]])
        self.t=np.array([[0,1,2],[0,2,3]])
        self.axis=np.tile([0.,0.,1.],(4,1))
        self.maps=fusion.basis(self.axis)
        cam=Camera(np.eye(3),2.,[20.3,18.3,0.])
        y,x=np.indices((37,41))
        valid=(x>=2)&(x<=38)&(y>=2)&(y<=34)&(x+y!=18)
        view=View('arbitrary',cam,np.zeros(x.shape),valid)
        self.delta=np.array([-.3,.2,1.1,-.4])
        self.goal=self.v+self.axis*self.delta[:,None]
        self.view=replace(view,z=view.render(self.goal,self.t)[2])

    def test_blur_adjoint_and_signed_plane_derivative(self):
        n=face_geometry(self.v,self.t)[0]
        P=fusion.plane_rows(self.maps,self.t,n)
        opts=Channels(.7,((1.8,.4),(.7,.1)))
        before,g=risk(self.v,self.t,self.view,opts,derivatives=(n,P))
        self.assertTrue(all(x>0 for x in before))
        step=.005
        def values(gain):
            points=self.v+gain*fusion.apply(self.maps,self.delta)
            return np.array(risk(points,self.t,self.view,opts)[0])
        delta=(values(-step)-values(step))/(2*step)
        np.testing.assert_allclose(delta,np.array(g)@self.delta,rtol=4.e-4,atol=1.e-7)

    def test_perfect_input_stays_put_with_a_strong_shape_prior(self):
        out,log=solve(self.goal,self.t,[self.view],self.maps,prior=sparse.eye(4)*1000.)
        np.testing.assert_array_equal(out,self.goal)
        self.assertEqual(log,[dict(before={'arbitrary':[0.]},trials=[])])

    def test_penalty_recovers_the_shape_as_error_decreases(self):
        out,steps=solve(self.v,self.t,[self.view],self.maps,channels=Channels(0.,((1.,.2),)),
                        prior=sparse.eye(4)*80.)
        np.testing.assert_allclose(out,self.goal,atol=1.e-6)
        start=steps[0]['before']['arbitrary']
        weights=[]
        for entry in steps:
            if 'system' in entry:
                weights.append(entry['system']['regularisation'])
            if 'after' in entry:
                self.assertTrue(np.all(np.array(entry['after']['arbitrary'])<=start))
        self.assertLess(weights[-1],weights[0]*1.e-8)

    def test_already_exact_view_cannot_be_traded_for_a_conflict(self):
        z=self.view.z.copy()
        z[10:20,10:20]+=5
        copy=replace(self.view,name='other',z=z)
        out,log=solve(self.goal,self.t,[self.view,copy],self.maps)
        np.testing.assert_array_equal(out,self.goal)
        self.assertTrue(all('after' not in row for row in log))

    def test_rigid_insert_has_no_gradient(self):
        t=self.t
        other=(self.v+[0,0,10.],t)
        n=face_geometry(self.v,t)[0]
        P=fusion.plane_rows(self.maps,t,n)
        costs,g=risk(self.v,t,self.view,Channels(),derivatives=(n,P),occluder=other)
        self.assertGreater(costs[0],0.)
        np.testing.assert_array_equal(g[0],0.)

    def test_zero_view_missing_hit_and_invalid_input(self):
        v=self.v+[100.,0.,0.]
        costs,_=risk(v,self.t,self.view,Channels(1.,((1.5,.4),)))
        self.assertEqual(costs,[1.,1.])
        for options in (dict(protected=[]),dict(protected=['missing']),dict(iterations=0),
                        dict(prior=sparse.eye(6))):
            with self.assertRaises(ValueError):
                solve(self.v,self.t,[self.view],self.maps,**options)
        with self.assertRaises(ValueError):
            Channels(np.nan)
        with self.assertRaises(ValueError):
            Channels(0.,((0.,.3),))


if __name__=='__main__':
    unittest.main()
