"""Directional support for high-frequency relief across one registered crop."""
import unittest
import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    from depth.integration import lines
    from h3_line_audit import changes,signature


class Evidence(unittest.TestCase):
    def setUp(self):
        y,x = np.mgrid[-40:41,-40:41]
        self.valid = np.full(y.shape,True)
        self.field = np.zeros(y.shape+(3,),float)
        self.field[...,2] = 1.
        self.field[...,1] = .08*np.sin(.6*y)
        self.field[...,2] = np.sqrt(1.-self.field[...,1]**2)

    def test_constant_gradient_and_missing_samples(self):
        v = np.zeros_like(self.field)
        v[...,1] = np.arange(81)*.001
        v[...,2] = 1.
        self.assertFalse(lines.confidence(v,self.valid).any())
        self.valid[40,41] = False
        self.field[40,41] = np.nan
        c = lines.confidence(self.field,self.valid)
        self.assertEqual(c[40,40],0.)
        self.assertGreater(c[20,40],.9)
        self.assertFalse(c[:15].any())

    def test_rotating_measurements_and_transposing_chart(self):
        theta = .81
        a,b = np.cos(theta),np.sin(theta)
        spin = np.array([[1,0,0],[0,a,b],[0,-b,a]])
        expected = lines.evidence(self.field,self.valid)
        changed = lines.evidence(self.field.swapaxes(0,1)@spin,self.valid.T)
        for u,v in zip(expected,changed):
            np.testing.assert_allclose(u,v.T,atol=1.e-10)
        self.assertGreater(expected[1][40,40],.99)
        self.assertGreater(lines.confidence(self.field,self.valid)[40,40],.99)

    def test_separate_a_line_from_a_faint_isolated_spot(self):
        y,x = np.mgrid[-40:41,-40:41]
        blob = np.zeros_like(self.field)
        blob[...,0] = x*.016*np.exp(-(x*x+y*y)/12.)
        blob[...,1] = y*.016*np.exp(-(x*x+y*y)/12.)
        blob[...,2] = np.sqrt(1.-np.sum(blob**2,axis=2))
        strength,confidence = lines.evidence(blob,self.valid)
        self.assertGreater(strength[40,40],0.)
        self.assertLess(confidence[40,40],.001)
        self.assertEqual(lines.confidence(blob,self.valid)[40,40],0.)

    def test_incidence_tracks_the_ray(self):
        cam = camera(.9)
        xy = np.array([cam.center,cam.center+[21.,11.]])
        a,b = (xy[1]-cam.center)*cam.inverse_distance/cam.scale
        v = np.array([[0.,0.,1.],[-a,b,1.]])
        np.testing.assert_allclose(lines.facing(cam,xy,v),1.)
        np.testing.assert_allclose(lines.facing(cam,xy,-v),-1.)
        self.assertLess(lines.facing(cam,xy,v[[0,0]])[1],1.)
        with self.assertRaises(ValueError):
            lines.facing(cam,xy,v[:1])

    def test_linear_turn_cancels_and_counts_missing_chords(self):
        y,x = np.indices(self.valid.shape)
        v = np.stack([.01*y,.01*x,np.ones_like(x)],axis=2)
        k = (x>15)&(y>15)&(x<65)&(y<65)
        np.testing.assert_allclose(signature(v,*np.nonzero(k)),0.,atol=1.e-10)
        obs = self.field.copy()
        obs[:36] = [0.,0.,1.]
        good = changes(obs,obs,obs,k)
        self.assertEqual(good["repeated"]["projection"],1.)
        self.assertEqual(good["repeated"]["median"],0.)
        self.assertEqual(good["quiet"]["p90"],0.)
        missing = obs.copy()
        missing[43:47] = 0.
        test = changes(obs,obs,missing,k)
        self.assertEqual(test["repeated"]["count"],good["repeated"]["count"])
        self.assertLess(test["repeated"]["seen"],good["repeated"]["seen"])
        with self.assertRaises(ValueError):
            changes(obs,obs,obs,self.valid)

    def test_invalid_folds(self):
        for args in (dict(large=1),dict(small=0),dict(radius=60)):
            with self.assertRaises(ValueError):
                lines.evidence(self.field,self.valid,**args)
        self.field[17,23] = np.nan
        with self.assertRaises(ValueError):
            lines.confidence(self.field,self.valid)
