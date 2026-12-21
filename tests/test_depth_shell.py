"""Known orthographic solid at multiple scales and a sensor with missing ranges."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"pipeline"), str(ROOT/".cache/surface80/deps")]
from depth.camera import Camera
from depth.shell.field import Exposure, field
from depth.shell.surface import exterior, topology


def sphere(radius=1.):
    y,x=(np.mgrid[0:121,0:121]-60)/45.
    centre=(np.array([.13,-.03,.22])*radius)
    mask=x*x+y*y<=1
    z=np.sqrt(np.maximum(0,1-x*x-y*y))
    maps=[]
    for i, rot in enumerate(((0,0),(0,90),(0,180),(0,-90),(90,0),(-90,0))):
        r=Rotation.from_euler("xy",rot,degrees=True).as_matrix()
        scale=45/radius
        c=Camera(r,scale,np.array([60.,60.,0])-(r@centre)*[scale,-scale,1])
        valid=mask.copy()
        if i==0:
            valid[:,51:65]=False
        depth=np.where(valid,z*radius,np.nan)
        maps.append(Exposure(str(i),c,mask,depth,np.dstack((x,-y,z)),valid))
    return maps,centre


class ShellTests(unittest.TestCase):
    def test_scale_and_missing_support(self):
        for r in (.37, 45.):
            with self.subTest(radius=r):
                sensors,centre=sphere(r)
                step=r/28.
                values,origin=field(sensors,step,r,jobs=1)
                v,t=exterior(values,origin,step)
                info=topology(v,t)
                self.assertTrue(info["closed"], info)
                self.assertEqual(info["euler"],2)
                self.assertLess(np.percentile(np.abs(np.linalg.norm(v-centre,axis=1)-r),95),step)
                self.assertLess(abs(info['volume']/(4*np.pi*r**3/3)-1),0.03)

    def test_only_accepted_samples_change_field(self):
        sensors,_=sphere(1.)
        a,_=field(sensors,.05,1.,jobs=2)
        sensors[0].z[~sensors[0].valid]=1234
        b,_=field(sensors,.05,1.,jobs=1)
        np.testing.assert_array_equal(a,b)

    def test_open_mesh_fails(self):
        _,centre=sphere()
        v=np.eye(3)+centre
        self.assertFalse(topology(v,np.int32([[0,1,2]]))["closed"])



class CalibrationTests(unittest.TestCase):
    def test_matched_rays_do_not_hide_losses_or_clip_conflicts(self):
        from dataclasses import replace
        from depth.shell.calibrate import Plate, paired_report
        sensors,_=sphere(1.)
        a = sensors[1]
        b = replace(a,name="duplicate")
        tiles = [Plate(e,1.,.04,2,True) for e in (a,b)]
        shifted=replace(a.camera,offset=a.camera.offset+[0.,0.,.75])
        report=paired_report(tiles,[a.camera,shifted])["duplicate"]
        self.assertGreater(report["matched"],20)
        self.assertEqual(report["lost"],0)
        self.assertLess(report["previous"]["depth"][1],1.e-6)
        np.testing.assert_allclose(report["adjusted"]["depth"],.75,atol=1.e-6)
        lost=replace(a.camera,offset=a.camera.offset+[160.,0.,0.])
        report=paired_report(tiles,[a.camera,lost])["duplicate"]
        self.assertEqual(report["matched"],0)
        self.assertGreater(report["lost"],20)
        self.assertEqual(report["adjusted"]["depth"],[])

    def test_source_calibration_recovers_mislabelled_translations(self):
        from dataclasses import replace
        from depth.shell.calibrate import bundle
        sensors,centre=sphere(1.)
        a=sensors[1]
        shift=np.array([3.,-4.,.14])
        # A sphere determines the camera-relative centre but not rotation.
        # Add differentiable asymmetric relief to constrain the rotation too.
        x,y=a.normal[:,:,:2].transpose(2,0,1)
        z=a.z+.09*np.sin(8*x+.4)*np.cos(8*y)
        dy,dx=np.gradient(np.where(a.valid,z,0.)*a.camera.scale)
        n=np.dstack((-dx,dy,np.ones_like(dy)))
        n/=np.linalg.norm(n,axis=2,keepdims=True)
        a=replace(a,z=z,normal=n)
        b=replace(a,name="shifted",camera=replace(a.camera,offset=a.camera.offset+shift))
        solved,report=bundle([a,b],1.,schedule=((.05,2,8),(.023,2,5)))
        self.assertIs(solved[0].camera,a.camera)
        p=report["paired"]["shifted"]
        self.assertGreater(p["matched"],50)
        self.assertLess(p["adjusted"]["depth"][0],.1*p["previous"]["depth"][0])
        pts=a.cloud(5)
        delta=solved[1].camera.project(pts)-a.camera.project(pts)
        self.assertLess(np.linalg.norm(np.median(delta,axis=0)),.1)
        np.testing.assert_allclose(solved[1].camera.project(centre),a.camera.project(centre),
                                   atol=.05)
        third=replace(b,name="incoming")
        prefix,info=bundle([*solved,third],1.,schedule=((.05,2,8),(.023,2,5)),fixed=2)
        self.assertIs(prefix[0],solved[0])
        self.assertIs(prefix[1],solved[1])
        np.testing.assert_array_equal(info["changes"][:2],np.zeros((2,7)))
        self.assertLess(float(np.median(np.abs(prefix[2].camera.project(pts)-a.camera.project(pts)))),.06)
        for bad in (0,-1,2,1.5):
            with self.assertRaises(ValueError):
                bundle([a,b],1.,fixed=bad)


class ReliefTests(unittest.TestCase):
    def test_flat_solution_preserved_and_local_normal_change_recovered(self):
        from depth.shell.normal_fit import elements
        from scipy.sparse.linalg import spsolve
        # A regular height field and a smooth, compact local perturbation.
        y,x = np.mgrid[-40:41, -40:41]/10.
        plane = np.float32(np.c_[x.ravel(),y.ravel(),np.zeros(x.size)])
        idx = np.arange(x.size).reshape(x.shape)
        a,b,c,d = [f.ravel() for f in (idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1])]
        t = np.int32(np.vstack([np.c_[a,b,c],np.c_[a,c,d]]))
        guide = np.zeros_like(plane)
        guide[:,2] = 1.
        mat,rhs,_ = elements(plane,t,guide,guide,10.)
        self.assertEqual(float(np.abs(rhs).max()),0.)
        bump = .25*np.exp(-(x*x+y*y)/(2*.65**2))
        slope = np.float32(np.c_[(x*bump/.65**2).ravel(),(y*bump/.65**2).ravel(),np.ones(x.size)])
        slope /= np.linalg.norm(slope,axis=1)[:,None]
        mat,rhs,_ = elements(plane,t,guide,slope,10.)
        delta = spsolve(mat,rhs).reshape(x.shape)
        self.assertAlmostEqual(float(delta[40,40] - delta[0,0]),.25,delta=.006)
        self.assertLess(float(np.max(np.abs(delta-delta.mean()-bump+bump.mean()))),.006)

    def test_missing_face_and_inverted_winding_are_detected(self):
        v=np.float32([[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
        t=np.int32([[2,1,0],[0,1,3],[1,2,3],[2,0,3]])
        self.assertTrue(topology(v,t)["closed"])
        self.assertFalse(topology(v,t[:-1])["closed"])
        t[2]=t[2,::-1]
        self.assertFalse(topology(v,t)["closed"])

