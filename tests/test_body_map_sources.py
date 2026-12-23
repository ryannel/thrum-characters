"""The observation archive must stay independent of the scoring mask."""
import base64
import unittest

import numpy as np

from tests.body_imports import study_imports
with study_imports():
    import h3_map_sources as maps


class NativeMapTests(unittest.TestCase):
    def test_account_for_every_source_point(self):
        initial = np.zeros((11,11),bool)
        initial[1:10,1:10] = True
        visible = initial.copy()
        visible[1,1] = False
        visible[0,2] = True
        nz = np.ones(initial.shape,float)
        z = nz.copy()
        nz[4,4] = .16
        z[5,5] = .1
        keep = np.zeros_like(initial)
        keep[3:8,3:8] = True
        keep[4,4] = keep[5,5] = False
        groups,centre = maps.classify(visible,initial,nz,z,keep)
        self.assertEqual(centre,1.)
        self.assertEqual(groups[1,1],1)
        self.assertEqual(groups[0,2],2)
        self.assertEqual(groups[1,2],3)
        self.assertEqual(groups[4,4],4)
        self.assertEqual(groups[5,5],5)
        self.assertEqual(sum(maps.counts(groups).values()),initial.size)
        with self.assertRaises(ValueError):
            maps.classify(visible,initial,nz,z,visible)

    def test_original_values_survive_including_background_and_extremes(self):
        n = np.arange(18,dtype="f").reshape(2,3,3)[:,::-1]
        z = np.array([[.2,-6.,-11.],[24.,1.,.12]],dtype="f")
        flags = np.array([[0,1,2],[4,5,7]],dtype="uint8")
        raw = base64.b64decode(maps.pack(n,z,flags))
        saved = np.frombuffer(raw[:16*z.size],dtype="<f4").reshape(*z.shape,4)
        np.testing.assert_array_equal(saved[...,:3],n)
        np.testing.assert_array_equal(saved[...,3],z)
        self.assertEqual(raw[16*z.size:],flags.tobytes())
        bad = z.copy()
        bad[0,1] = np.nan
        for args in ((n,bad,flags),(n,z.astype(float),flags),(n,z,flags+2)):
            with self.assertRaises(ValueError):
                maps.pack(*args)

    def test_windows_share_centres_without_duplicate_columns(self):
        w,h = maps.SIZE
        first = maps.window((2,5),(0,0,w/2,h))
        second = maps.window((2,5),(w/2,0,w,h))
        self.assertTrue((first^second).all())
        self.assertTrue(second[:,2].all())
