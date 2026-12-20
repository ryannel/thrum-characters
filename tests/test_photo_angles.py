"""Small offline regression cases for the portrait-only path."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from clay import frame, margins, texture, metrics
from clay.observations import checked, dense_inputs
from clay.project import Camera
from conform import Fit
from turnaround import cardinal


def projections():
    # Varied zoom, roll and cross-axis rotation with non-nominal yaw and pitch.
    rng=np.random.default_rng(77)
    xyz=rng.normal(size=(478,3))*[20,25,11]
    xyz[[468,473]]=[[-32,0,0],[32,0,0]]
    truth=[[24,2,-3],[-38,-4,4],[3,12,1],[-1,-23,-2]]
    images={}
    for i,(name,angle) in enumerate(zip(cardinal.VIEWS_WITH_FACE,[[0,0,0],*truth])):
        az,el,tilt=angle
        R=Rotation.from_euler('ZXY',[tilt,el,-az],degrees=True).as_matrix()
        images[name+'_xy']=(xyz@R.T)[:,:2]*(1+.21*i)*[1,-1]+[400-i*31,240+i*7]
    return images,truth


class CameraFit(unittest.TestCase):
    def test_scaled_translated_and_tilted_views(self):
        images,truth=projections()
        poses,_,_,cloud,norm=cardinal.landmarks(images)
        np.testing.assert_allclose(poses,truth,atol=.00001)
        held=cardinal.predict_held_sites(poses,cloud,norm)
        np.testing.assert_allclose(held,0,atol=1.e-6)
        self.assertTrue(set(cardinal.CHECK).isdisjoint(cardinal.FIT))

    def test_held_sites_cannot_improve_their_own_camera(self):
        images,truth=projections()
        images['below_xy'][cardinal.CHECK]+=20
        poses,_,_,cloud,norm=cardinal.landmarks(images)
        np.testing.assert_allclose(poses,truth,atol=.00001)
        self.assertGreater(cardinal.predict_held_sites(poses,cloud,norm)[3],.1)

    def test_degenerate_faces_and_incomplete_observations(self):
        images,_=projections()
        images['below_xy']*=0
        with self.assertRaisesRegex(ValueError,'Degenerate'):
            cardinal.landmarks(images)
        del images['below_xy']
        with self.assertRaisesRegex(ValueError,'below'):
            cardinal.landmarks(images)
        with self.assertRaisesRegex(ValueError,'outline'):
            cardinal._frame({'rear_edges':np.ones((20,2))},'rear')

    def test_frame_composition_includes_cross_axis_tilt(self):
        relative=[28.,9.,-3.]
        z=7.
        az,el,roll=frame.reframe(relative,z)
        cam=Camera(0,0,1,-az,el,roll)
        np.testing.assert_allclose(cam.R,Camera(0,0,1,-28,9,-3).R@Camera(0,0,1,0,0,z).R,atol=1.e-12)
        self.assertEqual(frame.reframe(relative,0.),relative)


def symmetric(roll):
    p=np.zeros((478,2))
    for k,(a,b) in enumerate(frame.ORBIT+frame.TEMPLE+frame.MANDIBLE+frame.RESERVED):
        d=20+k
        p[[a,b]]=[[-d,14-7*k],[d,14-7*k]]
    return ((p@frame.basis(roll).T)*[1,-1]+[110,200])*3.6


class FrontalAxis(unittest.TestCase):
    def test_positive_negative_and_scale(self):
        for tilt in (6.2,-4.5):
            p=symmetric(tilt)
            data=frame.infer(p)
            self.assertTrue(data['accepted'])
            self.assertAlmostEqual(data['rollDeg'],tilt)
            np.testing.assert_allclose(frame.leveled(p,tilt),symmetric(0),atol=1.e-10)

    def test_real_asymmetry_is_not_a_camera_rotation(self):
        p=symmetric(0.)
        p[np.ravel(frame.RESERVED),0]+=23
        self.assertEqual(frame.infer(p)['rollDeg'],0.)
        self.assertIs(frame.leveled(p,0.),p)
        # Even with a consistent upper tilt, applying it to already level
        # lower features would make them worse. The independent veto wins.
        p=symmetric(3.)
        p[np.ravel(frame.RESERVED)]=symmetric(0.)[np.ravel(frame.RESERVED)]
        self.assertEqual(frame.infer(p)['rollDeg'],0.)

    def test_pixel_round_trip(self):
        item=SimpleNamespace(scale=1040.,eye_y=6.9,center=np.array([501.,473.]),portrait_rotation=frame.basis(-5.4))
        px=np.array([[110.,250.],[600.,193.]])
        np.testing.assert_allclose(Fit.pixels(item,Fit.to_world(item,px)),px)

    def test_same_photo_does_not_get_a_second_roll_on_bake(self):
        front=SimpleNamespace(cam=Camera(99.5,179.5,3.,0.,0.,5.),w=220,h=310)
        p=symmetric(5.)
        front.points=(p+.5)/4-.5
        front.cam.x,front.cam.y=front.points[[468,473]].mean(0)
        span=np.ptp(frame.leveled(front.points,5.)[[468,473],0])/front.cam.scale
        np.testing.assert_allclose(texture.correspondence(front,p,span,ref_roll=5.),0.,atol=1.e-9)


class Limits(unittest.TestCase):
    def test_loss_of_depth_does_not_change_one_denominator(self):
        def result(x):
            return dict(relativeDepthMm=dict(mean=x,median=x))
        a={'left45':result(2.),'below':result(19.)}
        b={'left45':result(3.),'below':{}}
        common,lost,first,second=metrics.paired_values(a,b)
        self.assertEqual(common['relativeDepthMm'],['left45'])
        self.assertEqual(lost,{'relativeDepthMm':['below']})
        self.assertEqual([first['relativeDepthMm'],second['relativeDepthMm']],[2.,3.])

    def test_guide_or_second_input_cannot_pose_as_one_portrait(self):
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            front=folder/'front.png'
            front.write_bytes(b'portrait')
            sheet=folder/'sheet.jpg'
            sheet.write_bytes(b'sheet')
            meta={'inputs':{'front.png':sha256(front.read_bytes()).hexdigest(),'guide.png':'foo'},
                  'sha256':sha256(sheet.read_bytes()).hexdigest()}
            (folder/'sheet.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'conditioning'):
                checked(sheet,front)
            with self.assertRaisesRegex(ValueError,'conditioning'):
                dense_inputs(folder,None,folder,outline_only=True)

    def test_geometry_does_not_read_rejected_pixels_for_texture(self):
        with self.assertRaisesRegex(ValueError,'cannot supply skin'):
            texture.sources(None,None,{'reference':{'outlineOnly':True}},None,None,None,None)

    def test_subdivision_contact_localises_without_erasing_other_motion(self):
        points=np.array([[0,0,0],[1,0,0],[0,1,0],[.2,.2,1],[.5,.2,1],[.2,.4,2],
                         [10,0,0],[11,0,0],[10,1,0]],float)
        tri=np.arange(9).reshape(3,3)
        stencil=sparse.eye(9,format='csr')
        goal=points.copy()
        goal[3:5,2]=-1.
        goal[6:,1]+=3.
        result,r=margins.backtrack(points,goal,stencil,tri,stencil)
        self.assertGreater(r['before'],0)
        self.assertEqual(r['after'],0)
        self.assertGreater(r['gain'],0)
        np.testing.assert_array_equal(result[6:],goal[6:])
        self.assertIs(margins.backtrack(points,result,stencil,tri,stencil)[0],result)


if __name__=='__main__':
    unittest.main()
