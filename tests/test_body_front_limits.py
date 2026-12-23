"""Independent straight-plane and interrupted-chord controls."""
import unittest

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera,plane

with study_imports():
    import h3_front_limits as limits
    from depth.integration import compatibility as check, ray_height


class Conditions(unittest.TestCase):
    def test_known_oblique_plane_in_both_directions(self):
        for k in (0.,.85,1.3):
            cam = camera(k)
            n = np.array([-.31,.29,1.])
            a = np.array([[3.,5.],[24.,73.],[9.,51.],[10.,4.]])
            b = a+np.array([[1.,-1.],[0.,1.],[-1.,0.],[1.,1.]])
            def height(xy):
                return ray_height.encode(cam,plane(cam,*xy.T,n))
            normals = np.tile(n,(len(a),1))
            for x,y in ((a,b),(b,a)):
                lo,hi,empty = check.bounds(cam,x,y,normals,normals,degrees=.001,span=1.)
                true = height(y)-height(x)
                self.assertFalse(empty.any())
                self.assertTrue(((lo<=true)&(true<=hi)).all())
                self.assertLess((hi-lo).max(),1.e-6)

    def test_angular_interval_and_incompatible_endpoints(self):
        a,b = np.array([[0,0],[1,1]]),np.array([[1,0],[0,1]])
        n = np.array([[0.,0.,1.],[0.,0.,1.]])
        t = n.copy()
        t[1,1] = .25
        lo,hi,empty = check.bounds(camera(0.),a,b,n,t,degrees=5.,span=.5)
        self.assertAlmostEqual(hi[0],np.tan(np.deg2rad(5.))/128.)
        self.assertAlmostEqual(lo[0],-hi[0])
        self.assertEqual(empty.tolist(),[False,True])
        with self.assertRaises(ValueError):
            check.bounds(camera(),a,b,n,t*0.,degrees=2.,span=.1)

    def test_no_step_across_subdivision_or_hole(self):
        area = np.array([[1,1,1,0],[1,0,1,0]],bool)
        tri = np.array([[1,0,3],[2,1,5],[2,5,4]])
        result = check.links(area,tri)
        self.assertTrue(result[0,0,0] and result[0,0,1] and result[0,1,3])
        self.assertTrue(result[0,1,0] and result[0,2,1])
        self.assertFalse(result[0,1,2])
        np.testing.assert_array_equal(result,check.links(area,tri[:,::-1]))
        self.assertEqual(result.sum(),5)

    def test_local_steps_pass_but_longer_path_fails(self):
        # A horizontal normal allows 0.6835 mm per step. With 1 mm slack
        # at each end, a 1.5 mm ramp first becomes impossible at length 3.
        z = np.arange(8)[None,:]*.0015
        v = np.ones_like(z,bool)
        edges = np.zeros(z.shape+(4,),bool)
        edges[:,:-1,0] = True
        def count():
            return check.paths(camera(0.),z-.001,z+.001,
                               np.broadcast_to([0.,0.,1.],z.shape+(3,)),v,edges,steps=6)
        result = count()
        self.assertEqual(result["impossibleEdges"],0)
        self.assertEqual(result["byLength"],[0,0,2,0,0,0])
        self.assertEqual(result["occupied"],8)
        edges[0,1,0] = False
        v[0,5] = False
        self.assertEqual(count()["disjoint"],0)
        edges[0,-1,0] = True
        with self.assertRaises(ValueError):
            count()

    def test_disjoint_breakdown_includes_misses_and_never_awards_a_conflict(self):
        v = np.ones(7,bool)
        used = v.copy()
        used[1] = False
        z = np.array([.001,0.,.0011,.0011,0.,.0021,.001])
        other = np.array([0.,0.,-.001,0.,0.,.0004,-.001])
        angle = np.array([0.,0.,20.,5.,6.,10.,5.])
        note = limits.partition(z,other,angle,used,v)
        self.assertEqual(note,dict(valid=7,success=2,conflict=1,missing=1,depthOnly=1,
                                   normalOnly=1,combined=1,first=2,repeat=3))
