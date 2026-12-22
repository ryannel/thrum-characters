"""Cross-face fidelity in a projected patch with fixed open edges."""
import unittest

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_grazing_fit as fit
    from depth.integration import dihedral, projective, pinned
    from h3_grazing_audit import inspect_pairs


class Dihedrals(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([[12.,11.],[13.,11.],[12.,12.],[13.,12.]])
        self.tri = np.array([[0,3,1],[0,2,3]])
        self.z = np.array([-.012,.001,-.012,-.003])
        self.n = fit.unit(np.array([[-.9,.2,.1],[-.8,-.25,.4]]))

    def planes(self,k=.8):
        return projective.objective(self.xy,self.tri,camera(k),self.z,self.z,
                                     self.z,np.ones(4),self.n,gain=2.)

    def test_only_shared_edges(self):
        pairs = dihedral.adjacent(np.array([[0,3,1],[0,2,3],[2,4,5],[6,7,8]]))
        np.testing.assert_array_equal(np.sort(pairs,axis=1),[[0,1]])
        for f in ([[0,0,1]],[[1,2,3],[1,2,4]],[[0,1,2],[0,2,3],[0,2,4]]):
            with self.assertRaises(ValueError):
                dihedral.adjacent(np.array(f))

    def test_unrelated_faces_have_no_constraint(self):
        job = self.planes()
        for gain in (0.,-1.,np.nan):
            with self.assertRaises(ValueError):
                dihedral.preserve(job,gain)
        job.faces = np.array([[0,3,1],[4,2,3]])
        with self.assertRaises(ValueError):
            dihedral.preserve(job,4.)

    def test_analytic_gradient_at_shared_vertices(self):
        for k in (0.,.9):
            job = dihedral.preserve(self.planes(k),12.)
            w = job.start+np.array([.4,.15,-.02,.08])
            value,rhs,matrix = job.evaluate(w,True)
            self.assertAlmostEqual(value,job.evaluate(w,False))
            steps = 1.e-6*np.eye(4)
            approx = [(job.evaluate(w+s,False)-job.evaluate(w-s,False))/2.e-6 for s in steps]
            np.testing.assert_allclose(approx,rhs,rtol=1.e-6,atol=1.e-7)
            np.testing.assert_allclose(matrix.toarray(),matrix.toarray().T,atol=1.e-10)
            self.assertGreater(np.linalg.eigvalsh(matrix.toarray()).min(),0.)

    def test_less_weight_on_measured_folds(self):
        pair = self.planes()
        for floor in (0.,21.,np.inf):
            with self.assertRaises(ValueError):
                dihedral.preserve(pair,20.,floor=floor)
        steep = dihedral.preserve(pair,20.,floor=2.)
        pair.target[0] = pair.target[1]
        flat = dihedral.preserve(pair,20.,floor=2.)
        np.testing.assert_allclose(flat.weight,10.*steep.weight)

    def test_real_fold_has_no_flattening_force(self):
        planes = self.planes()
        n,_ = projective.normals(planes.matrix,planes.start[planes.faces])
        self.assertLess(float(n[0]@n[1]),.95)
        planes.target = n
        job = dihedral.preserve(planes,60.)
        value,rhs,_ = job.evaluate(job.start,True)
        self.assertAlmostEqual(value,0.)
        np.testing.assert_allclose(rhs,0.,atol=1.e-10)
        out,_ = pinned.solve(job,np.ones(4,bool))
        np.testing.assert_allclose(out,self.z,atol=1.e-12)

    def test_descent_and_fixed_boundary(self):
        job = dihedral.preserve(self.planes(),60.)
        free = np.array([False,True,False,True])
        out,trace = pinned.solve(job,free,passes=4)
        self.assertGreater(len(trace),1)
        self.assertTrue((np.diff(trace)<0).all())
        np.testing.assert_allclose(out[~free],self.z[~free],atol=1.e-12)

    def test_only_visible_interior_directions_survive_a_missing_depth(self):
        fg = np.ones((32,42),bool)
        fg[:,8] = False
        valid = np.zeros_like(fg)
        valid[15,9] = True
        primary = np.zeros(fg.shape+(3,),float)
        primary[15,9,2] = 1.
        raw = np.broadcast_to(fit.unit(np.array([1.,0.,.04])),primary.shape).copy()
        raw[14,17] = 0.
        support,out = fit.available(camera(1.),fg,valid,primary,raw)
        self.assertFalse(support[:,8].any() or support[15,11] or support[14,17])
        self.assertTrue(support[15,9] and support[15,16])
        self.assertFalse(support[15,32])  # Positive axial component, facing away on this ray.
        np.testing.assert_array_equal(out[15,9],primary[15,9])
        np.testing.assert_array_equal(out[15,16],raw[15,16])
        np.testing.assert_array_equal(valid.sum(),1)

    def test_folds_need_the_right_direction_on_both_faces(self):
        flat = np.array([[0.,0.,1.],[0.,0.,1.]])
        edges = np.array([[0,1]])
        for actual,large,kept in ((self.n,0,1),(self.n[::-1],0,0),(flat,0,0)):
            out = inspect_pairs(self.n,self.n,actual,edges)
            self.assertEqual((out["large"],out["repeated"],out["kept"]),(large,1,kept))
        self.assertEqual(inspect_pairs(flat,flat,self.n,edges)["large"],1)

    def test_shoulders_determine_both_windows(self):
        joints = np.zeros((17,3))
        joints[5:7,:2] = [[80,22],[20,20]]
        areas = fit.windows((90,100),joints)
        self.assertTrue(areas[0,30,20] and areas[1,32,80])
        self.assertFalse(areas[:,20].any() or areas[:,:,50].any() or areas[:,60:].any())
        joints[[5,6]] = joints[[6,5]]
        np.testing.assert_array_equal(fit.windows((90,100),joints),areas)
        with self.assertRaises(ValueError):
            fit.windows((90,100),np.zeros_like(joints))
