"""Keep a fitted crown in contact with the lip when reducing the mesh."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from dental_lod import compact,outline,silhouette_cost,simplify
from mesh import Mesh


class DentalOutline(unittest.TestCase):
    def test_notch_survives_inside_the_convex_hull(self):
        # A notch on the bottom edge between two crowns is visible in
        # vertical sections. The two hidden vertices are inside the strip.
        xy=np.array([[0,0],[1,.5],[2,0],[2,3],[0,3],[1,1],[1,2.]],float)
        tri=np.array([[0,1,5],[1,2,5],[0,5,4],[5,6,4],[5,2,6],[2,3,6],[3,4,6]])
        for flip in (1.,-1.):
            for view in (xy,xy[:,::-1]):
                np.testing.assert_array_equal(outline(flip*view+7.,tri),
                                              [1,1,1,1,1,0,0])
        self.assertFalse(outline(xy,tri[:0]).any())

    def test_separate_jaws_and_sides_do_not_hide_each_other(self):
        v=np.array([[0.,0.,0.],[2.,1.,2.],[2.,2.,2.],[0.,3.,0.],[.6,1.5,1.]])+[1.,0.,0.]
        tri=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        part=silhouette_cost(v,tri,np.zeros(len(v),bool))
        self.assertTrue(part[:4].any())
        self.assertFalse(part[-1].any())
        # The second section hides the entire smaller section in profile.
        for sign in (-1,1):
            data=np.vstack((v,v*[sign,2.,2.]))
            jaw=np.repeat([False,sign==1],len(v))
            cost=silhouette_cost(data,np.vstack((tri,tri+len(v))),jaw)
            np.testing.assert_array_equal(part,cost[:len(v)])

    def test_projection_prefers_the_only_silhouette_point(self):
        # A nearly flat roof above a square prism. Its ridge has no
        # incident seam or texture cue. Penalise its projected motion.
        grid=np.linspace(-2.,2.,5)
        y,x=np.meshgrid(grid,grid)
        v=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        v[len(v)//2,2]=.04
        cells=np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel()
        t=np.vstack([cells[:,None]+[0,1,6],cells[:,None]+[0,6,5]])
        attr=np.ones((len(v),5))
        support=np.zeros_like(v)
        support[len(v)//2]=[1.,0.,1.]
        first=simplify(v,t,attr,len(t)-12,support=support)
        again=simplify(v,t,attr,len(t)-12,support=support)
        np.testing.assert_array_equal(first,again)
        self.assertLess(len(first),len(t))
        self.assertIn(len(v)//2,first)
        np.testing.assert_array_equal(simplify(v,t,attr,len(t)),t)

    def test_small_mesh_needs_no_new_geometry_or_motion(self):
        v=np.array([[1.,0.,1.],[2.,1.,1.],[1.,2.,3.],[1.,0.,3.]])
        tri=np.array([[1,2,3],[2,0,3],[3,0,1],[0,2,1]])
        m=Mesh('Teeth',v,tri,np.zeros((4,2)),tri,'Teeth',np.ones((4,1)),
               {'jawOpen':np.ones_like(v)},colors=np.ones((4,3)))
        out=compact(m,distant_origin=np.zeros(3))
        for field in ('f','ft','v','uv','colors'):
            np.testing.assert_array_equal(getattr(out,field),getattr(m,field))
        self.assertIs(out.shapes,m.shapes)


if __name__=='__main__':unittest.main()
