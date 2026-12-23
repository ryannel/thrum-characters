"""Verify the camera geometry, solver and known relief independent of Orla."""
import unittest

import numpy as np
from scipy import sparse
from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_patch_controls as controls
    from depth.integration import patches,ray_height


class Patches(unittest.TestCase):
    def test_tilt_sensitivity_at_off_axis_samples(self):
        points = np.array([[12.,7.],[35.,62.],[47.,9.]])
        gradients = np.array([[.2,-.12],[.4,.15],[-.61,-.3]])
        desired = np.array([[0.,0.,1.]]*3)
        for k in (0.,.75):
            c = camera(k)
            # Sample actual camera rays at a small separation, without
            # using the solver's conversion from slopes to unit vectors.
            def positions(move):
                u = points+move
                z = ray_height.decode(c,.1+(gradients@move)/c.scale)
                return c.unproject(np.column_stack((u,z)))
            def planes():
                a = positions(np.array([1.e-5,0.]))-positions(np.array([-1.e-5,0.]))
                b = positions(np.array([0.,-1.e-5]))-positions(np.array([0.,1.e-5]))
                n = np.cross(a,b)
                return n/np.linalg.norm(n,axis=1,keepdims=True)
            theta,derivative = patches.differential(c,points,planes(),desired)
            np.testing.assert_allclose(theta,np.arccos(planes()[:,2]))
            for j in (0,1):
                gradients[:,j] += 1.e-4
                plus = np.arccos(planes()[:,2])
                gradients[:,j] -= 2.e-4
                minus = np.arccos(planes()[:,2])
                gradients[:,j] += 1.e-4
                np.testing.assert_allclose((plus-minus)/2.e-4,derivative[:,j],atol=5.e-6)

    def test_angle_barrier_value_gradient_and_hessian(self):
        rng = np.random.default_rng(413)
        a = rng.normal(size=(11,4))*.2
        xy = [sparse.csr_matrix(q) for q in (a,np.roll(a,1,axis=0))]
        owner = np.repeat(np.arange(11),3)
        f = patches.Tilt(owner,np.ones(33)/3.,rng.normal(size=(33,2)),
                         rng.uniform(-.01,.01,33),*xy)
        x = rng.normal(size=4)*.03
        direction = rng.normal(size=4)
        cost,g,h = f.evaluate(x)
        delta = 1.e-7
        self.assertAlmostEqual(cost,f.evaluate(x,False))
        plus,u,_ = f.evaluate(x+delta*direction)
        minus,v,_ = f.evaluate(x-delta*direction)
        self.assertAlmostEqual((plus-minus)/(2.*delta),g@direction,places=8)
        np.testing.assert_allclose((u-v)/(2.*delta),h@direction,atol=1.e-8)

    def test_constant_log_offset_preserves_visible_normals(self):
        for k in (0.,.4):
            case,z = controls.fixture(k)
            cam = case["camera"]
            q = case["chart"].copy()
            q[:,2] = ray_height.decode(cam,ray_height.encode(cam,q[:,2])+.017)
            result = controls.face_geometry(cam.unproject(q),case["faces"])[0]
            np.testing.assert_allclose(result,case["planes"],atol=1.e-10)

    def test_known_peak_and_periodic_error(self):
        for k in (0.,.34):
            case,truth = controls.fixture(k)
            out = controls.inspect(case,truth)
            self.assertLess(out["joint"]["absoluteMm"][1],out["start"]["absoluteMm"][1]*.6)
            self.assertLess(abs(out["joint"]["ridgeUm"]-out["truth"]["ridgeUm"]),15.)
            self.assertGreater(out["single"]["phaseUm"],1000.)
            self.assertLess(out["joint"]["phaseUm"],1.)

    def test_two_depth_fields_with_the_same_false_peak(self):
        case,truth = controls.disagreement()
        result = controls.inspect(case,truth)
        self.assertGreater(result["angles"]["absoluteMm"][-1],1.)
        self.assertLess(result["joint"]["absoluteMm"][-1],.1)
        self.assertLess(abs(result["joint"]["ridgeUm"]-result["truth"]["ridgeUm"]),2.)
        with self.assertRaises(ValueError):
            patches.fit(**dict(case,tight=None),trust=1.)

    def test_detail_and_unsupported_rows_stay_unmeasured(self):
        case,_ = controls.fixture()
        # Insert a subpixel sample on a measured edge. It receives the
        # displacement without adding a range vote or changing the solve.
        initial,out,record = patches.fit(**case,trust=1.)
        middle = np.mean(case["chart"][[case["vertex"][64,71],case["vertex"][64,72]]],axis=0)
        case["chart"] = np.vstack((case["chart"],middle))
        after,z,check = patches.fit(**case,trust=1.)
        self.assertEqual(record,check)
        self.assertEqual(len(after),len(initial)+1)
        np.testing.assert_array_equal(initial,after[:-1])
        np.testing.assert_allclose(z[:-1],out,atol=1.e-14)
        self.assertNotEqual(z[-1],middle[-1])
        self.assertTrue((case["envelope"].ravel()[initial]>0.).all())

    def test_guard_does_not_ignore_a_disagreeing_triangle(self):
        v = np.array([0])
        faces = np.array([[0,1,2],[0,2,3]])
        planes = np.array([[0.,0.,1.],[0.,0.,1.]])
        u = planes[:1].copy()
        self.assertEqual(patches.consensus(v,planes,faces,u,u,1.)[0],1.)
        planes[1] = [np.sin(.08),0.,np.cos(.08)]
        self.assertEqual(patches.consensus(v,planes,faces,u,u,1.)[0],0.)

    def test_missing_collar_and_mixed_cameras(self):
        data,_ = controls.fixture()
        data["vertex"][4,5] = -1
        with self.assertRaises(ValueError):
            patches.fit(**data)
        data,_ = controls.fixture()
        data["chart"][:,0] += .02
        with self.assertRaises(ValueError):
            patches.fit(**data)
        data,_ = controls.fixture()
        data["normal"][11,22] = 0.
        with self.assertRaises(ValueError):
            patches.fit(**data)
