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
    import h3_profile_density as density
    from sculpt.surface import Surface
    from depth.integration import relief,projective,hinges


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


class AdjacentSlopes(unittest.TestCase):
    def test_subdivision_adds_neither_observations_nor_known_relief(self):
        for k in (0.,.34):
            job,_,_ = controls.fixture(k)
            active = density.interior(job)
            cam = job["cam"]
            xyz = cam.unproject(job["chart"])
            mesh = Surface(xyz,job["faces"],np.zeros(len(active)))
            refined,task = density.subdivide(mesh,job,active)
            self.assertGreater(len(refined.xyz),len(xyz))
            self.assertFalse(task["measured"][len(xyz):].any())
            np.testing.assert_array_equal(task["measured"][:len(xyz)],job["measured"])
            np.testing.assert_array_equal(refined.xyz[:len(xyz)],xyz)
            # New midpoints still lie on an original triangle. Test digital
            # coordinates directly, including the perspective denominator.
            data = task["chart"][len(xyz):]
            x,y = np.rint(2*data[:,:2]).astype(int).T
            ids = np.arange(len(active)).reshape(job["field"].shape[:2])
            i,j = ids[y//2,(x+1)//2],ids[(y+1)//2,x//2]
            w = projective.coordinates(cam,job["chart"][:,2])
            np.testing.assert_allclose(projective.coordinates(cam,data[:,2]),.5*(w[i]+w[j]),
                                       rtol=0.,atol=.00002)

    def test_exact_on_quadratic_log_heights_in_both_cameras(self):
        # The trapezoid rule is exact for each linear slope, including
        # on edges whose opposite vertex projects beyond the segment.
        y,x = np.indices((12,12))
        xy = np.array([[1.,2.],[5.,2.],[2.,5.],[9.,3.]])
        tri = np.array([[0,2,1],[1,2,3]])
        for k in (0.,.34):
            cam = camera(k)
            h = .07+.000025*(x**2-.7*x*y+.3*y**2)
            dx = .000025*(2.*x-.7*y)
            dy = .000025*(.6*y-.7*x)
            nz = 1.-k*((x-cam.center[0])*dx+(y-cam.center[1])*dy)
            norm = relief.unit(np.stack([-cam.scale*dx,cam.scale*dy,nz],axis=2))
            u,v = xy.astype(int).T
            log = h[v,u]
            z = -np.expm1(-k*log)/k if k else log
            start = projective.coordinates(cam,z)
            matrix,_ = projective.coefficients(xy,tri,cam)
            planes = projective.normals(matrix,start[tri])[0]
            A,b = hinges.rows(cam,xy,tri,norm,planes)
            self.assertEqual(A.shape,(1,4))
            np.testing.assert_allclose(A@start,b,atol=1.e-10)
            changed = start.copy()
            changed[-1] += .2
            self.assertGreater(float(abs((A@changed-b)[0])),.01)
            norm[2,1] = 0.
            self.assertEqual(hinges.rows(cam,xy,tri,norm,planes)[0].shape,(0,4))

    def test_interior_edges_only(self):
        f = np.array([[0,2,1],[1,2,3],[3,2,4]])
        i,j,k,l,a,b = hinges.pairs(f,5)
        self.assertEqual(set(zip(i,j)),{(2,1),(2,3)})
        for edge in zip(i,j,k,l,a,b):
            x,y,p,q,t,u = edge
            self.assertEqual(set(f[t]),{x,y,p})
            self.assertEqual(set(f[u]),{x,y,q})
        self.assertFalse(hinges.pairs(f[:1],5)[0].size)
        for bad in (f[[0,1,1]],np.array([[0,2,1],[2,1,3]]),np.array([[0,0,1]])):
            with self.assertRaises(ValueError):
                hinges.pairs(bad,5)

    def test_constraint_gains_and_known_shape(self):
        job,_,_ = controls.fixture()
        for bad in (dict(coupling=-.1),dict(normal_gain=np.nan),dict(falloff=0.)):
            with self.assertRaises(ValueError):
                relief.adjust(**job,**bad)
        report = controls.score(.34)
        self.assertGreater(report["hinges"]["ratio"],.7)
        self.assertLess(report["hinges"]["errorUm"],report["firmspan"]["errorUm"])
        self.assertGreater(report["hinges"]["falseUm"],140.)
