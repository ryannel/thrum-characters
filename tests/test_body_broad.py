"""Coarse changes to the first open surface, without smoothing its measured planes."""
from dataclasses import replace
import unittest

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_broad_audit as audit
    import h3_range_origin as origin
    from depth.integration import broad,projective,fan


class GridTests(unittest.TestCase):
    def test_partition_including_image_corners(self):
        points = np.array([[0,0],[22,32],[17,14],[.35,11.5]])
        grid = broad.lattice(points,(33,23),8)
        np.testing.assert_allclose(grid@np.ones(grid.shape[1]),1.)
        self.assertGreaterEqual(grid.data.min(),0.)
        # Linear precision avoids artificial bends under a uniform tilt.
        y,x = np.indices((33//8+5,23//8+5))
        np.testing.assert_allclose(grid@((x+y-2)*8.).ravel(),points.sum(axis=1),atol=1.e-10)

    def test_fixed_ring_and_taper(self):
        y,x = np.indices((11,11))
        points = np.column_stack((x.ravel(),y.ravel()))
        free = ((x>0)&(y>0)&(x<10)&(y<10)).ravel()
        grid = broad.basis(points,x.shape,free,4)
        weight = grid@np.ones(grid.shape[1])
        np.testing.assert_array_equal(weight[~free],0.)
        np.testing.assert_allclose(weight.reshape(x.shape)[5,:6],[0.,.25,.5,.75,1.,1.])

    def test_bad_positions(self):
        for p in ([-1,4],[12,3],[2,2.2],[0,9]):
            with self.assertRaises(ValueError):
                broad.basis(np.array([p]),(9,12),np.array([True]),4)


def sample():
    xy = np.array([[0,0],[0,8],[8,8],[8,0],[4,4]],float)
    tri = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    z = np.full(5,.04)
    cam = camera(.9)
    normal = np.tile([0.,0.,1.],(5,1))
    planes = projective.objective(xy,tri,cam,z,z,z,np.ones(5),normal[:4],length=.001,gain=0.)
    strength = planes.screen.copy()
    planes.screen *= .1
    guarded = fan.constrain(planes,normal)
    job = broad.Intervals(guarded,z+.0015,z+.0011,strength)
    return xy,job


class OriginTests(unittest.TestCase):
    def test_constant_offset_uses_calibration_blocks_only(self):
        target = np.zeros((40,80))
        estimate = target+.003
        train = np.indices(target.shape)[1]<40
        estimate[~train] += .0005
        row = origin.origin(estimate,target,train,~train)
        self.assertEqual(row["raw"]["within"],0)
        self.assertEqual(row["shiftMm"],3.)
        self.assertEqual(row["relative"]["mm"],[.5,.5])
        self.assertEqual(row["chords"]["16"]["mm"],[0.,0.])
        self.assertEqual(row["chords"]["32"]["count"],640)
        with self.assertRaises(ValueError):
            origin.origin(estimate,target,train,train)

    def test_skip_missing_span(self):
        use = np.ones((1,10),bool)
        use[0,4] = False
        self.assertEqual(origin.chord(np.zeros_like(use),use,4)["count"],1)
        with self.assertRaises(ValueError):
            origin.chord(np.zeros_like(use),use,9)


class IntervalTests(unittest.TestCase):
    def test_exact_derivative_in_perspective(self):
        _,job = sample()
        w = job.prior.start+np.arange(5)*.019
        value,grad,h = job.evaluate(w,True)
        self.assertAlmostEqual(job.evaluate(w,False),value,10)
        numeric = [(job.evaluate(w+e,False)-job.evaluate(w-e,False))/2.e-6
                   for e in np.eye(5)*1.e-6]
        np.testing.assert_allclose(grad,numeric,atol=1.e-6)
        np.testing.assert_allclose(h.toarray(),h.toarray().T,atol=1.e-12)
        self.assertGreater(np.linalg.eigvalsh(h.toarray()).min(),0.)

    def test_no_pull_inside_both_intervals(self):
        _,job = sample()
        job = replace(job,first=np.full(5,.0395),repeated=np.full(5,.0404))
        w = job.prior.start
        self.assertEqual(job.evaluate(w,False),job.prior.evaluate(w,False))
        np.testing.assert_allclose(job.evaluate(w,True)[1],job.prior.evaluate(w,True)[1])

    def test_gross_disagreement_has_less_influence(self):
        _,job = sample()
        near = job.evaluate(job.prior.start,True)[1]
        far = replace(job,first=job.first+.02,repeated=job.repeated+.02)
        self.assertLess(np.linalg.norm(far.evaluate(job.prior.start,True)[1]),np.linalg.norm(near))

    def test_descending_with_fixed_vertices(self):
        xy,job = sample()
        matrix = broad.basis(xy,(9,9),np.array([False]*4+[True]),4)
        z,history = broad.solve(job,matrix)
        np.testing.assert_allclose(z[:4],.04)
        self.assertGreater(z[4],.04)
        self.assertLess(z[4],.0415)
        self.assertGreater(len(history),1)
        self.assertTrue((np.diff(history)<0).all())

    def test_reject_incomplete_pair(self):
        _,job = sample()
        for arg in ({"knee":0.},{"fraction":1.1},{"first":job.first[1:]},
                    {"repeated":job.repeated*np.nan},{"strength":-job.strength}):
            with self.assertRaises(ValueError):
                replace(job,**arg)

    def test_match_same_ray(self):
        first = np.array([-.001,.002,.001,.0])
        repeated = np.array([0.,0.,.002,.0005])
        stats = audit.agreement(first,repeated,np.array([5.,4.,3.,5.1]))
        self.assertEqual((stats["normal"],stats["both"],stats["repeated"],stats["joint"]),(3,2,2,1))
        with self.assertRaises(ValueError):
            audit.agreement(first,repeated,np.array([5.,4.,3.,np.nan]))
