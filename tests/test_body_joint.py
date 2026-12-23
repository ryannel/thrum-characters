"""An offset fit must hold the real open edges and preserve a known fine ridge."""
from dataclasses import replace
import unittest

import numpy as np

from tests.body_imports import study_imports

with study_imports():
    import h3_patch_controls as controls
    import h3_joint_phase as phase
    from depth.integration import joint


def fixture(k=.34):
    case, truth = controls.fixture(k)
    case.pop("envelope")
    case["tight"] = case["normal"].reshape(-1,3)
    return case,truth


class JointFieldTest(unittest.TestCase):
    def test_derivatives_and_subdivision(self):
        for k in (0.,.34):
            camera = fixture(k)[0]["camera"]
            params = joint.Options().parameters(camera)
            c = np.array([[.15,-.12],[-.1,.008]])
            normals = np.array([[0.,0.,1.],[0.,0.,1.]])
            planes = np.array([[.16,.06,1.],[-.15,.12,1.]])
            planes /= np.linalg.norm(planes,axis=1,keepdims=True)
            data = np.column_stack([np.array([[.4,-.92],[-1.2,.7]]),c,[1.,1.-k*.09]])
            xyz = np.array([[.1,.045],[.07,-.04],[.005,-.05]])
            val = None
            for copies in (1,2):
                owner = np.repeat([0,1],copies)
                first, coeff = joint.corners(c,owner,planes[owner],normals,normals)
                call = lambda a:joint._loss(first,coeff,data,*a,params)
                result, gradient = call(xyz)
                if val is not None:
                    self.assertAlmostEqual(result,val,places=11)
                    np.testing.assert_allclose(gradient,prior,atol=1.e-10)
                val, prior = result, gradient
                for pos in np.ndindex(xyz.shape):
                    step = np.zeros_like(xyz)
                    step[pos] = 1.e-6
                    numerical = (call(xyz+step)[0]-call(xyz-step)[0])/2.e-6
                    self.assertAlmostEqual(numerical,np.asarray(gradient)[pos],delta=.00015)
            first[1] = -1
            with self.assertRaises(ValueError):
                call(xyz)

    def test_known_peak_and_broad_error(self):
        for k in (0.,.34,1.3):
            case,truth = fixture(k)
            selected,z,stats = joint.fit(**case)
            before = case["z"]
            after = before.copy()
            after.ravel()[selected] = z
            self.assertTrue(stats["converged"])
            self.assertGreater(stats["improvement"],0.)
            self.assertFalse((np.isin(case["vertex"][[0,-1]],selected)).any())
            self.assertLess(np.mean(abs(after-truth)),.5*np.mean(abs(before-truth)))
            # The central fine ridge is real. Only the broad drift is an error.
            j,i = 58,80
            relief = lambda h:h[j,i]-.5*(h[j-2,i]+h[j+2,i])
            self.assertLess(abs(relief(after)-relief(truth)),5.e-6)

    def test_inferred_and_disputed_samples_stay_fixed(self):
        case,_ = fixture()
        case["vertex"][10:20,40:50] = -1
        case["tight"] = np.zeros(((case["vertex"]>=0).sum(),3))
        case["normal"][66,64] = [1.,0.,0.]
        ids,_,stats = joint.fit(**case, options=joint.Options(iterations=5))
        changed = np.isin(case["vertex"],ids)
        self.assertFalse(changed[65:68,63:66].any())
        self.assertFalse(changed[9:21,39:51].any())
        self.assertFalse(stats["converged"])

    def test_inconsistent_inputs(self):
        for invalid in [dict(spacing=1),dict(iterations=0),dict(depth_band_mm=0),
                        dict(guard=-1.),dict(body=np.nan)]:
            with self.assertRaises(ValueError):
                replace(joint.Options(),**invalid)
        case,_ = fixture()
        case["vertex"][6,6] = 0
        with self.assertRaisesRegex(ValueError,"measured rays"):
            joint.fit(**case)

class PhasePrediction(unittest.TestCase):
    def test_recovers_only_the_phase_and_preserves_a_sharp_shared_signal(self):
        y,x = np.indices((32,28))
        common = np.where(x < 14, -.1, .2) + (y==9)*.35
        v = (x-y)*np.pi*.5
        raw = np.stack([common+np.cos(v+i*np.pi*.5)+.37*(-1.)**(x+y+i) for i in range(4)])
        estimates = []
        for i in range(4):
            correction = phase.predict(np.roll(raw,-i,axis=0)[1:])
            np.testing.assert_allclose((raw[i]-correction)[2:-2,2:-2],common[2:-2,2:-2],atol=1.e-12)
            self.assertFalse(correction[:2].any())
            estimates.append(correction)
        np.testing.assert_allclose(np.sum(estimates,axis=0),0.,atol=1.e-12)

    def test_spectrum_keeps_only_complete_blocks(self):
        y,x = np.indices((17,20))
        valid = np.ones_like(y,bool)
        valid[1,2] = False
        d = np.sin((x-y)*np.pi*.5)
        d[1,2] = 100.
        values = phase.spectrum(d,valid)
        self.assertEqual(values['blocks'],19)
        self.assertEqual(values['diagonal'],1.)
        with self.assertRaises(ValueError):
            phase.predict(np.stack([d,d]))
