"""Check both the body constraints and local crease behaviour on known geometry."""
import copy
import unittest

import numpy as np
from scipy import sparse
from tests.body_imports import study_imports

with study_imports():
    import h3_patch_controls as controls
    from h3_bends_fit import bends, METHODS
    from h3_bends_edges import differences, report
    from h3_front_extend import combine


class Bends(unittest.TestCase):
    def test_adjacent_unknowns_correct_when_a_bound_is_active(self):
        matrix = sparse.csr_matrix([[2.,-1.],[-1.,2.]])
        low = np.array([-.2,-np.inf])
        high = np.array([.4,np.inf])
        for sign,bound in ((1.,.4),(-1.,-.2)):
            x = bends.solve_bounds(matrix,np.array([2.*sign,0.]),low,high)
            np.testing.assert_allclose(x,[bound,bound/2.])
        with self.assertRaises(ValueError):
            bends.solve_bounds(matrix,np.ones(2),np.ones(2),high)

    def test_first_and_mean_are_distinct_intervals(self):
        for k in (0.,.34):
            cam = controls.fixture(k)[0]["camera"]
            z = np.array([.12,.13,.14,.15])
            a = z+[.00081,.00072,.00091,.00049]
            b = z+[-.00031,-.004,.00093,.0005]
            lo,hi,use = bends.windows(cam,z,np.array([True,True,True,False]),a,b,.001)
            np.testing.assert_equal(use,[True,False,True,False])
            self.assertTrue(np.all(np.isneginf(lo[~use])) and np.all(np.isposinf(hi[~use])))
            w = bends.projective.coordinates(cam,z[use])
            np.testing.assert_allclose(lo[use]+w,bends.projective.coordinates(cam,np.maximum(a,b)[use]-.001))
            np.testing.assert_allclose(hi[use]+w,bends.projective.coordinates(cam,np.minimum(a,b)[use]+.001))

    def test_recover_known_curved_ridge_with_static_boundary(self):
        for k in (0.,.34):
            case,truth = controls.fixture(k)
            cam,faces = case["camera"],case["faces"]
            y,x = np.indices(truth.shape)
            base = truth-.000255*np.exp(-.5*((y-61-3*np.cos(x/27.))/1.55)**2)
            base += .000015*((x+y)%2*2-1)
            pts = cam.unproject(np.column_stack([x.ravel(),y.ravel(),base.ravel()])).astype("f").astype(float)
            measured = (x%4==0)&(y%4==0)
            rim = bends.pinned.boundary(faces,len(pts))
            u = np.arange(30,115)
            j = np.rint(61.+3.*np.cos(u/27.)).astype(int)
            def rise(z):
                return np.median((z[j,u]-.5*(z[j+2,u]+z[j-2,u])))*1.e6
            result = {}
            n = case["normal"]
            for key,options in METHODS.items():
                xyz,note = bends.adjust(cam,pts,faces,n,np.ones_like(measured),n.reshape(-1,3),
                         measured.ravel(),truth.ravel(),case["repeated"].ravel(),cam.scale,options=options)
                np.testing.assert_array_equal(xyz[rim],pts[rim])
                self.assertEqual(note["shared"],int(measured.sum()))
                z = xyz[:,2].reshape(base.shape)
                self.assertLess(float(np.abs(z-truth).mean()),np.abs(base-truth).mean())
                self.assertLess(abs(z[measured]-truth[measured]).max(),.001)
                result[key] = rise(z)
            self.assertLess(rise(base),result["localbend"])
            self.assertLess(2*result["localbend"],result["bends"])
            self.assertLess(result["bends"],rise(truth))

    def test_real_bend_is_free_but_reversal_is_counted(self):
        a,b = np.array([0]),np.array([1])
        q = np.array([[.6,0.,.8],[0.,0.,1.]])
        self.assertEqual(differences(q,q,a,b)[0],0.)
        x = report(differences(q,q[::-1],a,b),np.ones(1,bool))
        self.assertEqual(x["large"],1)

    def test_controlled_options(self):
        for key in ("screen","body","depth","bend","close","change","chord","interval"):
            with self.assertRaises(ValueError):
                bends.Options(**{key:-1})


def table(keys):
    methods = {k:{"build":k} for k in keys}
    return dict(front=dict(order=keys,choice=keys[-1],methods=methods,balance=methods,wider=methods,
                           optics=dict(charts=methods,lens=3.),relief=dict(methods=methods),
                           edges=dict(models=methods)))


class IncrementalReport(unittest.TestCase):
    def test_verified_control_combines_immutable_trials(self):
        left,right = table(["one","two"]),table(["two","three"])
        self.assertEqual(combine(left,right),table(["one","two","three"]))
        self.assertEqual(left,table(["one","two"]))
        for key in ("camera","mesh","anchor","extra"):
            bad = copy.deepcopy(right)
            if key=="camera":
                bad["front"]["optics"]["lens"] = 4.
            elif key=="mesh":
                bad["front"]["methods"]["two"]["build"] = "different"
            elif key=="anchor":
                bad["front"]["order"] = ["other","three"]
            else:
                bad["front"]["edges"]["models"]["four"] = {}
            with self.assertRaises(ValueError):
                combine(left,bad)
