"""Visible planes beside the unmeasured jaw connector."""
import unittest
import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_chin_fit as chin
    import h3_chin_audit as check
    from depth.integration import pinned,projective
    from sculpt.surface import Surface


class DepthTests(unittest.TestCase):
    def test_move_only_towards_agreement(self):
        z = np.zeros(3)
        a = np.array([-.002, .010, .025])
        b = np.array([-.002,-.010, .002])
        ref = chin.ranges(z,a,b)
        np.testing.assert_array_equal(chin.ranges(z,b,a),ref)
        np.testing.assert_allclose(ref,[-.0004,0.,0.],atol=1.e-10)

    def test_reject_incomplete_observation(self):
        values = np.ones(3)
        for bad in (values[:2],values*float("inf"),np.ones((3,1))):
            with self.assertRaises(ValueError):
                chin.ranges(values,values,bad)

    def test_new_planes_receive_both_direction_derivatives(self):
        xy = np.array([[0,0],[0,20],[20,20],[20,0],[10,10]],float)
        tri = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        z = np.array([0.,0.,0.,0.,.002])
        cam = camera(.9)
        normal = np.tile([0.,0.,1.],(5,1))
        points = cam.unproject(np.column_stack((xy,z)))
        free = np.array([False]*4+[True])
        result,costs = chin.fit(cam,cam.project(points),points,tri,free,np.zeros(5),~free,
                                (z[:4],z[:4]),normal,normal[:4],False)
        self.assertLess(costs[-1],costs[0])
        np.testing.assert_array_equal(result[:4],z[:4])
        self.assertLess(abs(result[4]),z[4])


class VisibleBank(unittest.TestCase):
    def setUp(self):
        self.cam = camera(.5)
        y,x = np.indices((5,5))
        xy = np.column_stack((x.ravel(),y.ravel()))*8.
        w = .15*xy[:,0]-.03*xy[:,1]+1.
        xyz = self.cam.unproject(np.column_stack((xy,w/(self.cam.scale+self.cam.inverse_distance*w))))
        a = np.arange(25).reshape(5,5)[:-1,:-1].ravel()
        faces = np.vstack([np.column_stack((a,a+5,a+6)),np.column_stack((a,a+6,a+1))])
        self.mesh = Surface(xyz,faces,np.zeros(25))
        self.edge = x.ravel()>=3
        self.active = np.arange(25)==12

    def test_midpoints_preserve_the_original_projection_and_plane(self):
        expected = pinned.boundary(self.mesh.faces,25)
        for distance in (None,np.ones(25)):
            mesh,edge = chin.divide(self.cam,self.mesh,self.edge,self.active,25,distance=distance)
            np.testing.assert_array_equal(pinned.boundary(mesh.faces,len(edge)),expected)
            np.testing.assert_array_equal(mesh.faces[edge[mesh.faces].all(axis=1)],
                                          self.mesh.faces[self.edge[self.mesh.faces].all(axis=1)])
            np.testing.assert_allclose(mesh.xyz[:25],self.mesh.xyz,atol=1.e-7)
            self.assertGreater(len(edge),25)
            self.assertFalse(edge[25:].any())
            x,y,z = self.cam.project(mesh.xyz).T
            np.testing.assert_allclose(projective.coordinates(self.cam,z),.15*x-.03*y+1.,atol=.00005)

    def test_first_row_is_close_to_strip_only_on_incident_edges(self):
        points = np.array([[0.,0.,1.],[2.,0.,3.],[0.,2.,5.]])
        faces = np.array([[0,1,2]])
        edge = np.array([True,False,False])
        mid = np.array([[1.,0.,2.],[0.,1.,3.],[1.,1.,4.]])
        chin.inset_edges(points,mid,faces,edge,~edge,np.ones(3))
        np.testing.assert_array_equal(mid,[[.25,0.,1.25],[0.,.25,1.5],[1.,1.,4.]])
        with self.assertRaises(ValueError):
            chin.inset_edges(points,mid,faces,edge,~edge,np.ones(3))

    def test_open_edges_and_connector_cannot_be_split(self):
        for i in (0,13):
            with self.assertRaises(ValueError):
                chin.divide(self.cam,self.mesh,self.edge,np.arange(25)==i,25)


class AlongCurve(unittest.TestCase):
    def test_count_only_changes_within_each_trace(self):
        normal = np.tile([0.,0.,1.],(3,10,1))
        normal[1] = [1.,0.,0.]
        np.testing.assert_array_equal(check.turns(normal),np.zeros(27))
        self.assertEqual(check.stats(normal,normal,normal)["pairs"],27)

    def test_real_turns_do_not_count_as_excess(self):
        a = np.tile([0.,0.,1.],(2,6,1))
        b = a.copy()
        b[0,2] = [.4,0.,.92]
        self.assertEqual(check.stats(b,a,a)["large"],2)
        self.assertEqual(check.stats(b,b,a)["large"],0)
        self.assertEqual(check.stats(b,a,b)["large"],0)

    def test_reject_a_single_sample(self):
        with self.assertRaises(ValueError):
            check.turns(np.zeros((8,1,3)))
