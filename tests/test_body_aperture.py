"""Only split, unmeasured finger edges can move in a hand-gap review."""
from types import SimpleNamespace
import unittest

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera,plane

with study_imports():
    import h3_gap_audit as audit
    from depth.integration import aperture
    from depth.rays import face_geometry


class OpeningTests(unittest.TestCase):
    def setUp(self):
        self.gap=aperture.Opening((20,20),(1,1))
        self.pts=np.array([[0,1],[1,0],[.25,.25],[.5,.5],[.75,.75],
                           [.25,.25],[.5,.5],[.75,.75]])+self.gap.origin
        self.faces=np.array([[0,3,2],[0,4,3],[1,5,6],[1,6,7]])
        self.support=np.array([1,1,0,0,0,0,0,0])

    def test_only_singletons_with_a_unique_diagonal_exit(self):
        f=np.zeros((40,40),bool)
        f[7:24,6:26]=True
        f[20,20]=False
        f[21:,21:]=False
        self.assertEqual(list(aperture.contacts(f)),[self.gap])
        self.assertEqual(list(aperture.contacts(f[::-1,::-1])),
            [aperture.Opening((19,19),(-1,-1))])
        f[21,19]=False
        self.assertFalse(list(aperture.contacts(f)))
        f[20,19]=False
        self.assertFalse(list(aperture.contacts(f)))

    def test_colour_must_support_a_continuous_path_between_two_banks(self):
        rgb=np.full((160,160,3),220,"u1")
        y,x=np.ogrid[:160,:160]
        rgb[abs(x-y)>5]=[175,120,105]
        self.assertTrue(aperture.inspect(rgb,self.gap,4.).clear)
        rgb[82:85,82:85]=[175,120,105]
        self.assertFalse(aperture.inspect(rgb,self.gap,4.).clear)
        self.assertFalse(aperture.inspect(rgb*0,self.gap,4.).clear)
        with self.assertRaises(ValueError):
            aperture.inspect(rgb,aperture.Opening((0,0),(1,1)),4.)

    def model(self,c):
        z=plane(c,*self.pts.T,np.array([.2,-.5,.8]))
        z[[1,5,6,7]]-=.020
        return c.unproject(np.column_stack([self.pts,z]))

    def test_world_planes_kept_under_perspective(self):
        for k in (0.,.9):
            c=camera(k)
            xyz=self.model(c)
            cut=aperture.trim(c,xyz,self.faces,self.gap,.4,self.support)
            np.testing.assert_array_equal(xyz[:2],cut.xyz[:2])
            n=face_geometry(xyz,self.faces)[0][cut.parent]
            np.testing.assert_allclose(face_geometry(cut.xyz,cut.faces)[0],n,atol=1.e-12)
            self.assertTrue((cut.fraction>0).all())
            self.assertTrue((np.bincount(cut.parent,weights=cut.fraction)<1).all())
            self.assertEqual(len(np.unique(cut.faces)),len(cut.xyz))
            local=self.gap.local(c.project(cut.xyz)[:,:2])
            d=local[:,0]-local[:,1]
            self.assertTrue((d[cut.faces[:2]]<0).all())
            self.assertTrue((d[cut.faces[2:]]>0).all())

    def test_support_and_welds_block_trim(self):
        c=camera()
        xyz=self.model(c)
        with self.assertRaises(ValueError):
            aperture.trim(c,xyz,self.faces,self.gap,.4,np.ones(len(xyz)))
        welded=self.faces.copy()
        welded[welded==6]=3
        with self.assertRaises(ValueError):
            aperture.trim(c,xyz,welded,self.gap,.4,self.support)
        with self.assertRaises(ValueError):
            aperture.trim(c,xyz,self.faces[:,::-1],self.gap,.4,self.support)

class Scores(unittest.TestCase):
    def test_scored_points_outside_the_photo_mask_are_explicit(self):
        old=np.array([[True,True],[False,True]])
        new=np.array([[True,False],[True,False]])
        score=np.array([[True,True],[True,False]])
        alpha=np.array([[255,0,0,0],[255,255,255,0]],dtype="u1")
        q=audit.compare_grids({"raw":old},{"raw":new},{"raw":([2,2],[1,0,3,2])},
                               {"raw":score},alpha)["raw"]
        self.assertEqual(q["lostScored"],1)
        self.assertEqual(q["addedScored"],1)
        self.assertEqual(q["priorMissing"],1)
        self.assertEqual(q["missInside"],1)
        self.assertEqual(q["missOutside"],1)

    def test_protect_an_existing_score_when_the_matte_excludes_it(self):
        cam=camera()
        size=(128,192)
        mask=np.zeros(size[::-1],bool)
        score=mask.copy()
        score[23,18]=True
        xy=np.array([[16.,20.],[16.,27.],[24.,20.],[24.,27.]])
        mesh=SimpleNamespace(xyz=cam.unproject(np.column_stack([xy,np.zeros(4)])))
        st=SimpleNamespace(view=SimpleNamespace(camera=cam),mask=mask,mesh=mesh)
        part=SimpleNamespace(ids=np.arange(4),allowed=np.ones(4,bool),
                             tri=np.array([[0,1,2],[3,2,1]]))
        photo=SimpleNamespace(image=np.zeros(audit.SIZE[::-1],"u1"))
        check=audit.a.preserve_agreements(st,part,photo,size,score=score)
        self.assertEqual(len(check(mesh.xyz)),0)
        xy[[0,1],0]=20.
        reduced=cam.unproject(np.column_stack([xy,np.zeros(4)]))
        self.assertEqual(len(audit.a.preserve_agreements(st,part,photo,size)(reduced)),0)
        self.assertGreater(len(check(reduced)),0)
        with self.assertRaises(ValueError):
            audit.a.preserve_agreements(st,part,photo,size,score=score.T)
