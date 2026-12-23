"""Calibrated viewer cross sections through a real mesh or a saved measurement."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera, plane

with study_imports():
    import h3_front_sections as cuts
    import h3_relief_profiles as profiles
    from depth.integration import ray_height


class Sections(unittest.TestCase):
    def test_derivatives_match_independent_plane_intersections_in_both_axes(self):
        for k in (0.,.85,1.8):
            cam = camera(k)
            n = np.array([-.31,.27,.87])
            n /= np.linalg.norm(n)
            xy = np.array([[10.,6.],[25.,22.],[40.,48.]])
            d,ok = cuts.derivatives(cam,xy,np.tile(n,(len(xy),1)))
            self.assertTrue(ok.all())
            for j in (0,1):
                h = 1.e-4
                delta = np.eye(2)[j]*h
                a,b = (ray_height.encode(cam,plane(cam,*p.T,n)) for p in (xy-delta,xy+delta))
                np.testing.assert_allclose(d[:,j],(b-a)/(2*h),atol=5.e-12)
        d,ok = cuts.derivatives(camera(0.),np.zeros((2,2)),np.array([[1.,0.,.01],[0.,0.,0.]]))
        self.assertFalse(ok.any())
        self.assertFalse(d.any())

    def test_guard_pins_open_rim_but_allows_shared_diagonal(self):
        xy = np.array([[4.,4.],[24.,4.],[24.,24.],[4.,24.]])
        mesh = SimpleNamespace(xyz=xy,faces=np.array([[0,1,2],[0,2,3]]))
        rim = cuts.boundaries(mesh)
        self.assertEqual(len(rim),4)
        self.assertFalse([0,2] in rim.tolist())
        mark = cuts.guard(xy,rim,(28,28))
        self.assertTrue(mark[4,14] and mark[14,24])
        self.assertFalse(mark[14,14] or mark[0,0])
        mesh.faces = np.vstack([mesh.faces,[2,0,3]])
        with self.assertRaises(ValueError):
            cuts.boundaries(mesh)

    def test_sparse_tiles_keep_coordinates_and_samples_at_partial_right_edge(self):
        records = []
        def seal(cache,value):
            records.append(value)
            return str(len(records))
        with patch.object(cuts,"sealed",seal):
            b = cuts.BLOCK
            xy = np.array([[b+1,b+2],[8,1],[2,1]])
            cols = np.array([[1,2],[3,4],[5,6]])
            row = cuts.tile(None,(b+3,b+2),[0,0,98,99],xy,cols)
            self.assertEqual(row["tiles"],{"0-0":"1","1-1":"2"})
            self.assertEqual(records[0]["values"],[[5,6],[3,4]])
            self.assertEqual(records[1],dict(x=b,y=b,w=2,h=3,index=[5],values=[[1,2]]))
            with self.assertRaises(ValueError):
                cuts.tile(None,(b+3,b+2),[],np.repeat(xy[:1],3,axis=0),cols)

class CrossChecks(unittest.TestCase):
    def test_signed_chord_recovers_concavity_in_metric_height(self):
        for k in (0.,.9):
            c = camera(k)
            x = np.arange(-4,5,dtype=float)
            # A quadratic log height has a linear derivative. The trapezoid
            # rule is exact and the gradient includes a nonzero constant tilt.
            z = ray_height.decode(c,.13+.002*x+.0001*x*x)
            du = .002+.0002*x
            result = profiles.relief(du[None],z[4:5],k)
            self.assertAlmostEqual(float(result[0]),z[4]-.5*(z[0]+z[8]),places=13)
            flipped = profiles.relief(-du[::-1][None],z[4:5],k)
            np.testing.assert_allclose(flipped,result)
        with self.assertRaises(ValueError):
            profiles.relief(du[None,1:],z[4:5],0.)

    def test_dip_is_not_a_ridge_and_quiet_controls_are_reported(self):
        a = np.array([-.001,.001,0.,.0009,-.002,.00001])
        b = np.array([-.001,.002,0.,.0001,.002,.00001])
        m = np.array([.001,.001,.0002,.0003,.002,.00002])
        r = profiles.grade(a,b,{"fake":m})
        self.assertEqual((r["valid"],r["repeated"],r["quiet"]),(6,2,2))
        s = r["methods"]["fake"]
        self.assertEqual((s["same"],s["similar"],s["strongOnQuiet"]),(1,1,1))
