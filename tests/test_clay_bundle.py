"""Small offline regression cases for the ten-camera rig and material transfer."""
from pathlib import Path
import sys
import unittest
import tempfile
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from base import unit
from clay import actor, bundle, texture, assemble, curves
from clay.observations import Panel, DENSE
from clay.project import Camera
from raster import raster
from orbital import RINGS
from mesh import Mesh


class Pose(unittest.TestCase):
    def test_inverse_camera_matches_export_viewer(self):
        points=np.array([[19.,24.,12.],[-74.,21.,-69.],[5.,-83.,5.]])
        for yaw,pitch,roll in ((-42,2,2),(127,-4,1),(0,28,-1),(-180,6,0)):
            c=Camera(208,206,2.1,yaw,pitch,roll)
            a=c.project(points)
            relative=(a-[c.x,c.y,0])/[c.scale,-c.scale,1]
            r=Rotation.from_euler('YXZ',[-yaw,-pitch,-roll],degrees=True)
            np.testing.assert_allclose(r.apply(relative)-[0,0,80],points,atol=1.e-10)
            self.assertAlmostEqual(np.linalg.det(c.R),1.)
            np.testing.assert_allclose(Camera(*c.as_array()).R,c.R)
        self.assertEqual(len(Camera(1,1,1,1,1).as_array()),5)

    def test_guide_does_not_exchange_anatomical_sides(self):
        panels={k:SimpleNamespace() for k in DENSE}
        bundle.guided_angles(panels)
        self.assertEqual([o.angles[0] for o in panels.values()],[0,-45,-90,-135,180,135,90,45,0,0])
        self.assertEqual([panels[k].angles[1] for k in ('above','below')],[30,-30])

    def test_pooling_stops_at_zoom_disagreement(self):
        def case(zoom):
            p={key:SimpleNamespace(cam=Camera(70,80,scale,y,0),top=10)
               for key,scale,y in [('front',1.,0),('left',1.01,-90),('right',zoom,90)]}
            bundle.guided_angles(p)
            a=bundle.priors(p)
            self.assertEqual(a['front'][2],1.)
            return a['right'][2]
        self.assertEqual(case(1.02),1.01)
        self.assertEqual(case(1.16),1.16)

    def test_unknown_jaw_still_uses_forehead_and_back(self):
        v=np.array([[0,40,4],[0,-75,-5],[0,-70,-120]])
        np.testing.assert_allclose(bundle.weights(v,0.,60.),[1,0,1.])
        np.testing.assert_allclose(bundle.weights(v,1.,60.),[1,1,1.])

    def test_uniform_surface_depth_cannot_drive_view(self):
        # A sloping plane whose true range is known in arbitrary map units.
        y,x=np.mgrid[-52:53:4,-52:53:4]
        grid=np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel()
        t=np.vstack([np.c_[grid,grid+1,grid+x.shape[1]],
                     np.c_[grid+1,grid+x.shape[1]+1,grid+x.shape[1]]])
        v=np.c_[x.ravel(),y.ravel(),.35*x.ravel()]
        n=unit(np.tile([-.35,0,1.],(len(v),1)))
        mask=np.zeros((140,140),bool)
        mask[16:-16,16:-16]=1
        panel=Panel('front',np.zeros((140,140,3),'B'),mask)
        panel.cam=Camera(70,70,1.,0,0)
        pos=panel.cam.project(v)
        def run(depth):
            panel.depth=depth
            return bundle.depth_planes(panel,v,t,n,(pos,*raster(pos,t,140)),np.ones(len(v)),60.)
        raw=np.broadcast_to(np.arange(140,dtype='f')/40.+.25,mask.shape).copy()
        self.assertIsNone(run(None))
        self.assertIsNone(run(raw*0))
        self.assertIsNone(run(-raw))
        i,plane,delta,weight,report=run(raw)
        self.assertGreater(len(i),100)
        self.assertLess(float(abs(delta).max()),.0001)
        self.assertAlmostEqual(report['rangeScale'],14.,places=4)
        self.assertTrue(np.all(weight>0))

    def test_seating_with_no_spill_is_unchanged(self):
        eyes=[]
        landmarks=np.zeros((478,2))
        front=SimpleNamespace(cam=Camera(100,80,1.,0.,0.))
        for sign,(a,b,c) in zip((-1,1),RINGS):
            center=np.array([sign*29.,0.,0.])
            for row,up in ((a,1),(b,-1)):
                theta=np.linspace(0,np.pi,len(row))
                p=np.c_[sign*13*np.cos(theta),up*14*np.sin(theta),np.zeros(len(theta))]
                landmarks[row]=front.cam.project(center+p)[:,:2]
            eyes.append((center,np.array([13.,14.,11.]),[c]))
        v=np.array([[-10.,-50.,-45.],[5.,-55.,-45.],[0.,-50.,-50.]])
        result,records=curves.seat(v,np.array([[0,1,2]]),eyes,front,landmarks,60.)
        for record in records:
            self.assertEqual(record['after'],record['before'])


class Transfer(unittest.TestCase):
    def test_move_all_three_sites_only_when_predictive(self):
        for motion in ([2.,-3.],[-5.,0.]):
            shift,info=actor.consensus_translation([motion]*3)
            np.testing.assert_allclose(shift,motion)
            self.assertEqual(info['gain'],1.)
        for motion in ([[0.,0.]]*3,[[0.,0.],[8.,0.],[0.,0.]],
                       [[-1.,0.],[1.,0.],[0.,0.]],[[0.,1.],[0.,2.],[0.,.2]]):
            shift,info=actor.consensus_translation(motion)
            np.testing.assert_array_equal(shift,[0.,0.])
        with self.assertRaises(ValueError):
            actor.consensus_translation([[np.nan,1.]]*3)

    def test_no_frontal_wrap_under_chin(self):
        p=np.float32([[0.,-81.,-7.],[5.,-19.,0.]])
        n=unit(np.float32([[.81,-.56,-.1],[.2,.1,.97]]))
        def vote(name,yaw):
            camera=Camera(180,120,1.,yaw,0)
            o=SimpleNamespace(name=name,cam=camera,rot=camera.R.astype('f'),w=360,h=360,
                              warp=np.zeros((120,120,2),'f'),sdf=np.ones((360,360),'f')*20,
                              buffer=np.full((360,360),-10000.,'f'))
            return texture.projection(o,p,n,60.)[1]
        front=vote('front',0.)
        side=vote('left',-90.)
        self.assertEqual(front[0],0.)
        self.assertGreater(side[0],.25)
        self.assertGreater(front[1],1.)
        self.assertEqual(side[1],0.)

    def test_coverage_cannot_bleed_white_into_neck(self):
        rgb=np.full((129,153,3),255,'uint8')
        confidence=np.zeros(rgb.shape[:2],'f')
        rgb[:34,16:-12]=[98,82,66]
        confidence[:34,16:-12]=.9
        confidence[34,53]=.002
        out=texture.extend_colour(rgb,confidence)
        np.testing.assert_array_equal(out,np.broadcast_to([98,82,66],rgb.shape))
        self.assertEqual(np.count_nonzero(confidence[35:]),0)
        np.testing.assert_array_equal(texture.extend_colour(rgb,np.ones_like(confidence)),rgb)
        with self.assertRaises(ValueError):
            texture.extend_colour(rgb,np.zeros_like(confidence))

    def test_mesh_roundtrip_binds_fitted_geometry_and_motion(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            v=np.eye(3)
            f=np.array([[0,1,2]])
            part=Mesh('Face',v,f,v[:,:2],f,'Skin',np.ones((3,1)),{'jawOpen':v*.5})
            record=dict(parts=assemble.save_meshes(folder,[part]),geometry=assemble.sha(folder/'geometry.npz'))
            other=assemble.load_meshes(folder,record)[0]
            np.testing.assert_array_equal(other.v,part.v)
            np.testing.assert_array_equal(other.shapes['jawOpen'],v*.5)
            with (folder/'geometry.npz').open('ab') as stream:
                stream.write(b'x')
            with self.assertRaises(ValueError):
                assemble.load_meshes(folder,record)


if __name__=='__main__':
    unittest.main()
