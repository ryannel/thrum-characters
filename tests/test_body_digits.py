"""Visible overlaps in a synthetic front. No private inputs."""
from dataclasses import replace
import unittest

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_front_transfer import fixture, transfer, review, face_geometry

with study_imports():
    import h3_digit_fit as fit
    import h3_digit_tracks as tracks
    from depth.integration import contact


class Trace(unittest.TestCase):
    def setUp(self):
        y,x = np.indices((65,61))
        self.x,self.y = x,y
        normal = np.stack([np.where(x<30,.8,-.8),0.*y,0.*x+.6],axis=2)
        depth = np.where(x<30,.65,.62)
        self.field = tracks.Window("hand",(0,0,61,65),normal,depth,x>=0,x.shape,(61,65))

    def test_require_turn_and_verified_depth_order(self):
        f = self.field
        curve,data = tracks.follow(f,30.,40)
        self.assertEqual((curve.start,curve.end,curve.side),(15,40,1))
        self.assertEqual(data["votes"],50)
        self.assertEqual(curve.curve[-1],30.)
        opposite = replace(f,raw_z=-f.raw_z)
        self.assertEqual(tracks.follow(opposite,30.,40)[0].side,-1)
        flat = np.broadcast_to([0.,0.,1.],f.normal.shape)
        self.assertIsNone(tracks.follow(replace(f,normal=flat),30.,40))
        uncertain = replace(f,raw_z=f.raw_z*np.where(self.y<28,1.,-1.))
        self.assertIsNone(tracks.follow(uncertain,30.,40))
        self.assertIsNone(tracks.follow(replace(f,raw_z=self.y*0.),30.,40))

    def test_mapped_sample_centres_and_box(self):
        f = replace(self.field,box=(40,50,162,180),size=(200,200),shape=(100,100))
        self.assertEqual(f.bounds().tolist(),[20,25,81,90])
        np.testing.assert_array_equal(f.read(self.x,np.array([20.,40.,80.]),45.),[0,20,60])
        np.testing.assert_array_equal(f.read(self.y,np.array([20.,40.,80.]),45.),[20]*3)

    def test_open_gap_starts_once_and_crop_border_does_not_count(self):
        mask = (self.x>3)&(self.x<58)&(self.y>5)
        mask &= ~((self.y>=40)&(self.x==30))
        self.assertEqual(tracks.gaps(mask,self.field.bounds()),[(30.,40)])
        self.assertFalse(tracks.gaps(mask,(30,0,61,65)))


class Diagonal(unittest.TestCase):
    def test_interior_and_ambiguous_stops(self):
        mask = np.ones((8,8),bool)
        with self.assertRaises(ValueError):
            contact.diagonal(mask,3,3)
        mask[3,3] = mask[4,2] = mask[4,4] = False
        with self.assertRaises(ValueError):
            contact.diagonal(mask,3,3)
        mask[4,3] = False
        self.assertEqual(contact.diagonal(mask,3,3),0)

    def test_no_bridge_or_new_missing_pixel_in_either_direction(self):
        for step in (1,-1):
            v = fixture()
            y,x = np.indices(v.z.shape)
            mask = v.foreground | ((y>=38)&(y<56)&(x==15))
            mask &= ~(((y==38)&(x==15))|((y>38)&(x==15+step)))
            self.assertEqual(contact.diagonal(mask,15,38),step)
            view = replace(v,foreground=mask,valid=mask)
            model = transfer.sheet(view,v.z)
            line = tracks.Track(17,38,np.linspace(15.35,15,22),1)
            data = fit.split(view,model,line,cut=True)
            self.assertGreater(data["diagonal"],1)
            i,j = data["pairs"].T
            np.testing.assert_array_equal(data["points"][i],data["points"][j])
            actual = replace(model,xyz=data["points"],faces=data["t"],
                             prior=np.zeros(len(data["points"]),"f"))
            review.check_projection(view,actual,v.z)
            self.assertTrue((face_geometry(actual.xyz,actual.faces)[0][:,2]>0).all())
            self.assertEqual(actual.topology()["nonmanifoldEdges"],0)
            self.assertEqual(actual.topology()["components"],1)
            # Every new position on the final diagonal is on an open edge.
            # The two sides have no direct adjacency across this entire cell.
            xy = v.camera.project(actual.xyz)[:,:2]
            dx,dy = (xy-[15.,38.]).T
            inside = (step*dx>=0)&(step*dx<=1)&(dy>=0)&(dy<=1)
            cells = actual.faces[inside[actual.faces].all(axis=1)]
            sides = (dx-step*dy)[cells]
            self.assertFalse(((sides.min(axis=1)<-1.e-6)&(sides.max(axis=1)>1.e-6)).any())
