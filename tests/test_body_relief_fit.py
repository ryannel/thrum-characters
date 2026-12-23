"""Signed relief constraints on arbitrary projected triangles and a known surface."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from tests.body_imports import study_imports
from tests.test_body_sensor import camera,plane
with study_imports():
    import h3_relief_controls as controls
    import h3_profile_offsets as offsets
    from depth.integration import relief,projective


class ProfileEquations(unittest.TestCase):
    def test_projective_chord_on_independently_intersected_sloping_plane(self):
        for k in (0.,.9):
            c = camera(k)
            xy = np.array([[12.,11.],[12.,38.],[50.,11.]])
            tri = np.array([[0,1,2]])
            n = relief.unit(np.array([-.31,.22,.87]))
            z = plane(c,*xy.T,n)
            samples = np.stack((np.arange(19,28),np.full(9,17)),axis=1)
            g,ok = relief.derivatives(c,samples,np.tile(n,(9,1)))
            self.assertTrue(ok.all())
            v = relief.excursion(g[:,0][None],k)
            # Affine weights are independent of z. All points belong to
            # one large triangle so the endpoints share its three vertices.
            sel = samples[[0,4,8]]
            weights = np.linalg.solve(np.column_stack([xy,np.ones(3)]).T,
                                      np.column_stack([sel,np.ones(3)]).T).T
            C,b = relief.rows(c,tri,np.zeros((1,3),int),weights[None,:,1:],
                              np.array([[0,1,2]]),v,3)
            residual = C@projective.coordinates(c,z)-b
            self.assertLess(float(abs(residual[0])),1.e-6)
            self.assertEqual(C.nnz,3)

    def test_centre_excursion_and_sign_in_parallel_and_perspective(self):
        for k in (0.,.8):
            cam = camera(k)
            x = np.arange(-3,4)
            h = .07+.002*x-.00025*x*x
            z = relief.projective.coordinates(cam,-np.expm1(-k*h)/k if k else h)
            drop = relief.excursion((.002-.0005*x)[None],k)
            self.assertGreater(float(drop[0]),0.)
            self.assertAlmostEqual(float(drop[0]*(cam.scale+k*z[3])),
                                   float(z[3]-.5*(z[0]+z[-1])),places=13)
        with self.assertRaises(ValueError):
            relief.excursion(np.ones((4,4)),0.)

    def test_fixed_endpoint_contributes_to_local_target(self):
        C = sparse.csr_matrix([[-.5,1.,-.5,0.],[0.,-.5,1.,-.5]])
        keep = np.array([1,2])
        start = np.array([131.,152.,169.,181.])
        target = np.array([1.,-2.])
        A,b = relief.local_equations(C,target,start,keep)
        after = start.copy()
        after[keep] += [2.4,-3.3]
        np.testing.assert_allclose(A@after[keep]-b,C@after-target)

    def test_registration_residual_leaves_held_blocks_out(self):
        y,x = np.indices((50,64))
        expected = 1.7*((x+.5)/64-.5)-.9*((y+.5)/50-.5)-.2
        keep = (x//8+y//8)%2==0
        observed = np.where(keep,expected,34.)
        d,plane = offsets.tilt(observed,keep)
        np.testing.assert_allclose(d,[1.7,-.9,-.2],atol=1.e-12)
        np.testing.assert_allclose(plane,expected,atol=1.e-12)
        with self.assertRaises(ValueError):
            offsets.tilt(observed,y==10)

    def test_profile_gradient_and_positive_quadratic(self):
        start = np.array([8.,-10.,11.])
        def evaluate(w,full):
            value = .5*(w@w)
            return (value,w,sparse.eye(3)) if full else value
        base = SimpleNamespace(start=start,evaluate=evaluate,camera=camera())
        matrix = sparse.csr_matrix([[.48,-1.,.51],[-.99,.53,.45]])
        fit = relief.ProfileFit(base,matrix,np.array([1.2,-4.]),.48)
        v = np.array([.33,-.12,-.83])
        h = 1.e-5
        a,g,H = fit.evaluate(start,True)
        plus,b,_ = fit.evaluate(start+h*v,True)
        minus,c,_ = fit.evaluate(start-h*v,True)
        self.assertAlmostEqual(a,fit.evaluate(start,False))
        self.assertAlmostEqual((plus-minus)/(2*h),g@v,places=7)
        np.testing.assert_allclose((b-c)/(2*h),H@v,atol=1.e-8)
        self.assertGreater(v@(H@v),0.)

    def test_one_disputed_triangle_pins_both_sides_of_an_original_ray(self):
        tri = np.array([[0,1,2],[0,2,3],[2,4,3]])
        planes = np.array([[0.,0.,1.],[0.,.5,np.sqrt(.75)],[0.,0.,1.]])
        directions = np.tile([0.,0.,1.],(5,1))
        m = np.arange(5)==0
        np.testing.assert_array_equal(relief.disputed(tri,planes,m,directions,10.),[0,1,2,3])
        self.assertFalse(relief.disputed(tri,planes,~(np.arange(5)<4),directions,10.).size)

    def test_known_wave_and_a_false_normal_share_the_same_fit(self):
        for k in (0.,.34):
            report = controls.score(k)
            guarded = report["safespan"]
            self.assertLess(guarded["errorUm"],report["shortspan"]["errorUm"])
            self.assertGreater(guarded["ratio"],.7)
            self.assertLess(guarded["ratio"],1.)
            self.assertGreater(guarded["falseUm"],140.)

    def test_missing_support_cannot_create_directions(self):
        case,_,_ = controls.fixture()
        case["field"].fill(0.)
        idx,z,record = relief.adjust(**case)
        self.assertEqual((idx.size,z.size,record["pairs"]),(0,0,0))
        case["field"][0,0] = np.nan
        with self.assertRaises(ValueError):
            relief.adjust(**case)

    def test_gap_in_normal_field_excludes_crossing_chords(self):
        case,_,_ = controls.fixture()
        c = case["cam"]
        field = case["field"]
        field[:,32] = 0.
        tri = case["faces"]
        chart = case["chart"]
        rim = relief.boundary_edges(tri,len(chart))
        C,_ = relief.chords(c,chart,tri,field,rim)
        x = chart[:,0]
        self.assertGreater(C.shape[0],0)
        left = abs(C)@(x<32)
        right = abs(C)@(x>32)
        self.assertFalse(((left>1.e-6)&(right>1.e-6)).any())
