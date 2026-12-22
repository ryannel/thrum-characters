"""Visible edge and direction controls with a known camera, no private assets."""
import unittest
from dataclasses import replace
import numpy as np
from tests.body_imports import study_imports
from tests.test_body_front_transfer import fixture, transfer

with study_imports():
    import h3_front_folds as f


class Folds(unittest.TestCase):
    def test_grid_vertices_start_the_cut_face_without_reversing_winding(self):
        triangles=np.array([[8,0,1],[9,8,2],[9,1,7],[6,2,3],[8,9,10],[3,9,4]])
        result=f.anchor_faces(triangles,count=6,uncut=8)
        np.testing.assert_array_equal(result,[[0,1,8],[2,9,8],[1,7,9],[6,2,3],[8,9,10],[4,3,9]])
        np.testing.assert_array_equal(f.anchor_faces(result,6,8),result)

    def test_derivative_and_positive_curvature(self):
        rng=np.random.default_rng(864)
        g=rng.normal(size=(27,2))
        axes=f.unit(np.c_[rng.normal(size=(27,2)),np.linspace(.1,1.,27)])
        value,grad,diag,cross=f.direction_terms(g,axes)
        self.assertTrue((value>0).all())
        self.assertTrue((diag[:,0]*diag[:,1]>cross**2).all())
        eps=1.e-6
        for axis in np.eye(2):
            diff=(f.direction_terms(g+eps*axis,axes)[0]-f.direction_terms(g-eps*axis,axes)[0])/(2*eps)
            np.testing.assert_allclose(diff,grad@axis,rtol=2.e-6,atol=2.e-7)
        with self.assertRaises(ValueError):
            f.direction_terms(g,-axes)
        # Signs are different in screen x and screen y.
        true=f.unit(np.c_[-g[:,0],g[:,1],np.ones(len(g))])
        np.testing.assert_allclose(f.direction_terms(g,true)[0],0.,atol=1.e-12)

    def test_turn_preserves_camera_and_axes(self):
        v=fixture()
        y,x=np.nonzero(v.valid)
        h,w=v.z.shape
        xyz=v.camera.unproject(np.column_stack([x,y,v.z[y,x]]))
        for sign in (-1,1):
            edge=f.Crossing(np.arange(12,21) if sign>0 else np.arange(20,11,-1),np.full(9,15.2),sign)
            chart,z,n,path=f.turn(v,v.z,v.normal,edge)
            projected=chart.camera.project(xyz)
            i,j=np.rint(projected[:,:2]).astype(int).T
            np.testing.assert_array_equal(z[j,i],v.z[y,x])
            np.testing.assert_array_equal(n[j,i],v.normal[y,x][:,[1,0,2]]*[sign,-sign,1])
            np.testing.assert_allclose(path.distance(i,j),edge.distance(x,y),atol=1.e-8)
            self.assertEqual(z.shape,(w,h))
            np.testing.assert_array_equal(chart.valid[chart.foreground],v.valid[v.foreground])
        with self.assertRaises(ValueError):
            f.Crossing(np.array([1,4]),np.ones(2),1)

    def test_luminance_alone_is_insufficient(self):
        y,x=np.indices((120,180))
        rim=(x<148)&(x>16)&(y>4)&(y<110)
        g=np.where((y>63)&(x>=33),76,123)
        rgb=np.repeat(g[...,None],3,axis=-1).astype("uint8")
        z=np.where((y>63)&(x>=33),-.00015*(x-12),.0)
        v=replace(fixture(),z=z,normal=np.broadcast_to([0.,0.,1.],rgb.shape),foreground=rim,valid=rim)
        edge,=f.crossings(v,rgb,z)
        self.assertEqual((edge.x[-1],edge.sign),(148,1))
        np.testing.assert_allclose(edge.y,63.5,atol=.0001)
        self.assertFalse(f.crossings(v,rgb,z*0))
        self.assertFalse(f.crossings(v,rgb*0,z))
        self.assertFalse(f.crossings(v,rgb,z*.15))
        with self.assertRaises(ValueError):
            f.crossings(v,rgb.astype(float),z)

    def test_solve_moves_only_the_selected_heights(self):
        v=fixture()
        mesh=transfer.sheet(v,v.z)
        path=f.fold.Track(17,38,np.linspace(15.35,15,22),1)
        data=f.fold.stencil(v,mesh,path,radius=8)
        y,x=np.indices(v.z.shape)
        normals=f.unit(np.dstack([-.3+.1*np.sin(x),-.4+.3*np.cos(y),np.ones_like(x)]))
        result,costs=f.angular(v,v.z,normals,path,data,length=.004)
        self.assertLess(costs[-1],costs[0])
        np.testing.assert_array_equal(result.xyz[:,:2],data["points"][:,:2])
        fixed=data["ids"][~data["free"]]
        np.testing.assert_array_equal(result.xyz[fixed],data["points"][fixed])

    def test_reversed_pairs_or_shifted_projection_fail(self):
        mesh=f.Surface(np.array([[0.,0.,.1],[0.,0.,.2],[1.,0.,.4]]),np.array([[0,1,2]]),np.zeros(3))
        self.assertEqual(f.separation(mesh,np.array([[0,1]]),1)["pairs"],1)
        for pair in ((1,0),(0,2),(1,1)):
            with self.assertRaises(ValueError):
                f.separation(mesh,np.array([pair]),1)
