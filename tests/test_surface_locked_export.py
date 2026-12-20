"""Observed samples survive quantization, silhouette edits and inferred caps."""
import unittest
from dataclasses import replace
import numpy as np
from tests.test_surface_rim_transport import scene
from depth.section import Sensor
from depth.camera import Camera
from preserve_hits import render
from locked_export import stored, encoded, constrain, conflicts


class ExportBoundaries(unittest.TestCase):
    def test_inferred_occlusion_is_a_loss(self):
        old = np.array([4, -1, 5, -1, 2, -1, 10, 4])
        new = np.array([-1, 6, -1, 8, 3, -1, 5, 9])
        mask = np.array([True, True, False, False, True, True, True, True])
        ids, stats = conflicts(old, new, mask, 8)
        np.testing.assert_array_equal(ids, [4, 8, 9])
        self.assertEqual(stats, dict(lost=1, added=1, spill=1, withdrawn=1, obscured=1, uncovered=1))
        with self.assertRaises(ValueError):
            conflicts(old, new[:-1], mask, 8)

    def test_coordinate_precision_and_unchanged_samples(self):
        from scipy.spatial.transform import Rotation
        for size in (0.03, 1.0, 62.5):
            R = Rotation.from_rotvec([.2, -.3, .11]).as_matrix()
            c = Sensor(R, 192 / size, [77.1, 69.5, 0.1], [80., 80.], .07/size, 1.07)
            q = np.random.default_rng(16).uniform(3., 156., (320,3)).astype('f')
            q[:,2] *= size / 160.
            world = np.float32(c.unproject(q))
            self.assertTrue(np.any(np.float32(c.project(world))!=q))
            delta = np.zeros_like(world)
            delta[4:,1] += .007 * size
            new = encoded(c, q, world, world + delta)
            np.testing.assert_array_equal(new[:4], q[:4])
            np.testing.assert_array_equal(new[4:], np.float32(c.project(world + delta))[4:])
            spent, screen = stored(c, new)
            expected = np.float32(np.float32(c.unproject(new)) * .001) * 1000.
            np.testing.assert_array_equal(expected, spent)
            np.testing.assert_array_equal(screen, c.unproject(np.float32(c.project(spent))))
            with self.assertRaises(ValueError):
                encoded(c, q, world, world[:-1])

    def test_preserve_first_hits_at_every_scale_and_in_both_paths(self):
        for size in (.03, 1., 62.5):
            scale = size/30.
            v,t,n,e = scene(0,scale=scale)
            ref = Camera(np.eye(3), 2./scale, [80.29,80.31,0.])
            q = np.float32(ref.project(v))
            x = np.float32(ref.unproject(q))
            proposal = x.copy()
            proposal[n:,0] += 3*scale
            proposal[:n,2] += scale
            rows = []
            for candidate in (x,proposal):
                dest,info=constrain(ref,q,t,len(t),candidate,[e],size,passes=6)
                tmp = np.float32(ref.project(dest))
                rows.append(tmp)
                self.assertEqual(info['remaining'],0)
                for a,b in zip(stored(ref,q),stored(ref,tmp)):
                    np.testing.assert_array_equal(render(a,t,e)>=0,render(b,t,e)>=0)
            np.testing.assert_array_equal(rows[0],q)
            self.assertTrue(np.all(rows[1][:n,2]>q[:n,2]+.99*scale))
            self.assertGreater(float((rows[1][n:,0]-q[n:,0]).max()), 3.)

    def test_uncorrected_trial_never_passes(self):
        v,t,n,e=scene(0)
        ref=e.camera
        q=np.float32(ref.project(v))
        moved=v.copy()
        moved[n:,0]+=3
        with self.assertRaises(ValueError):
            constrain(ref,q,t,len(t),moved,[e],30.,passes=0)
        with self.assertRaises(ValueError):
            constrain(ref,q,t,len(t),moved,[e,replace(e)],30.)

