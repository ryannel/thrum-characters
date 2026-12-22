"""Visible edge tests on analytic surfaces, including a one-pixel gap."""
from dataclasses import replace
import unittest
import numpy as np

from tests.body_imports import study_imports
from tests.test_body_front_transfer import fixture, review, transfer, face_geometry
with study_imports():
    import h3_front_occlusion as fold
    import h3_occlusion_audit as audit


class Overlap(unittest.TestCase):
    def setUp(self):
        v=fixture()
        self.start,self.end=17,38
        self.track=fold.Track(self.start,self.end,np.linspace(15.35,15,self.end-self.start+1),1)
        y,x=np.indices(v.valid.shape)
        bank=(y>self.start)&(x>15)
        z=v.z+np.where(v.foreground&bank,(y-self.start)*.45/1024,0.).astype("f")
        normal=transfer.unit(np.dstack([-.3+0.*x,-.4+.45*bank,np.ones_like(x)]))
        self.view=replace(v,z=z,normal=normal,valid=v.foreground)
        self.mesh=transfer.sheet(self.view,z)

    def test_projected_cut_has_two_heights_and_one_connected_surface(self):
        v=self.view
        stencil=fold.stencil(v,self.mesh,self.track,radius=8)
        m,gap=fold.solve(v,v.z,v.normal,self.track,stencil,length=.004)
        self.assertTrue(np.all(gap>0))
        left,right=stencil["pairs"].T
        self.assertTrue(np.array_equal(m.xyz[left,:2],m.xyz[right,:2]))
        info=m.topology()
        self.assertEqual(info["components"],1)
        self.assertEqual(info["nonmanifoldEdges"],0)
        # Two banks plus the split edge on the original exterior.
        self.assertEqual(info["boundaryEdges"]-self.mesh.topology()["boundaryEdges"],2*len(left)+1)
        h=v.z.copy()
        h[v.foreground]=m.xyz[:int(v.foreground.sum()),2]
        review.check_projection(v,m,h)
        self.assertTrue(np.all(face_geometry(m.xyz,m.faces)[0][:,2]>0))

    def test_an_interior_stop_must_not_tear_a_hole(self):
        bad=fold.Track(17,26,np.full(10,15.25),1)
        with self.assertRaisesRegex(ValueError,"silhouette"):
            fold.stencil(self.view,self.mesh,bad,radius=8)
        with self.assertRaises(ValueError):
            fold.Track(17,26,np.full(10,15.25),0)

    def test_a_smooth_plane_cannot_trigger_a_cut(self):
        v=fixture()
        self.assertEqual(fold.tracks(v,v.z,v.normal,threshold=5,above=2),[])
        with self.assertRaisesRegex(ValueError,"No supported"):
            fold.occlude(v,self.mesh,np.zeros(len(self.mesh.xyz)),v.z,v.normal)

    def test_require_a_long_jump_a_turn_and_an_exterior_gap(self):
        y,x=np.indices((112,126))
        shape=(x>3)&(x<120)&(y>4)&(y<107)
        mask=shape&~((x==62)&(y>=76))
        z=np.where((x>=62)&(y>=20),.06,0.)
        n=np.stack([np.where(x>=62,-.8,.8),y*0.,np.ones_like(z)*.6],axis=2)
        v=replace(self.view,z=z,normal=n,foreground=mask,valid=mask)
        arc,=fold.tracks(v,z,n)
        self.assertEqual((arc.start,arc.end,arc.side),(8,76,1))
        refined=fold.joint_trace(arc,n,z)
        self.assertEqual(refined.curve[-1],62.)
        self.assertTrue(np.allclose(refined.curve[5:-8],61.5,atol=.2))
        self.assertFalse(fold.tracks(replace(v,foreground=shape,valid=shape),z,n))
        flat=np.broadcast_to([0.,0.,1.],n.shape)
        self.assertFalse(fold.tracks(v,z,flat))
        with self.assertRaisesRegex(ValueError,"No direction"):
            fold.joint_trace(arc,flat,z)

    def test_matched_reference_uses_the_same_unchanged_source(self):
        v=self.view
        data=fold.stencil(v,self.mesh,self.track,cut=False,radius=8)
        unchanged,gap=fold.solve(v,v.z,v.normal,self.track,data,length=.004)
        self.assertEqual(len(gap),0)
        self.assertTrue(np.array_equal(unchanged.faces,self.mesh.faces))
        self.assertTrue(np.array_equal(unchanged.xyz[:,:2],self.mesh.xyz[:,:2]))
        _,areas=audit.domains(v,[self.track])
        self.assertFalse((areas["centre"]&areas["flanks"]).any())
        self.assertTrue(np.array_equal(areas["whole"]&~v.valid,np.zeros_like(v.valid)))
