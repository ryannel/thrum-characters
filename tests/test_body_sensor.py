"""Calibrated single-view height fields on synthetic sloping and flat surfaces."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_front_transfer import fixture

with study_imports():
    import h3_sensor_height as sensor
    import h3_sensor_fit as model
    import h3_sensor_bounds as bounds
    import h3_front_observe as observed
    from depth.integration import ray_height
    from depth.section import Portrait
    from depth.rays import View


def camera(k=.8):
    return Portrait(np.eye(3),128.,[23.,30.,0.],[20.,27.],k)


def plane(cam, u, v, n):
    """Intersect world rays with a fixed plane, independently of log heights."""
    a = cam.unproject(np.stack((u,v,np.zeros_like(u)),axis=-1))
    b = cam.unproject(np.stack((u,v,np.ones_like(u)),axis=-1))
    return (.09-a@n)/((b-a)@n)


class Height(unittest.TestCase):
    def test_roundtrip_and_domain(self):
        z = np.linspace(-.1,.3,97)
        for k in (0.,1.e-12,.3,2.7):
            c = camera(k)
            h = ray_height.encode(c,z)
            np.testing.assert_allclose(ray_height.decode(c,h),z,atol=2.e-15)
            if not k:
                np.testing.assert_array_equal(z,h)
        for q in ([2.],[np.nan]):
            with self.assertRaises(ValueError):
                ray_height.encode(camera(),np.array(q))
        with self.assertRaises(ValueError):
            ray_height.encode(fixture().camera,z)
        with self.assertRaises(ValueError):
            ray_height.decode(replace(camera(),offset=[0.,0.,1.]),z)

    def test_analytic_tangent_and_crop_at_the_same_centres(self):
        cam = camera()
        n = np.array([-.31,.29,1.])
        n /= np.linalg.norm(n)
        v,u = np.mgrid[:60,:46].astype(float)
        field = np.broadcast_to(n,(60,46,3))
        q,grazing = ray_height.slopes(cam,field,v.shape)
        self.assertFalse(grazing.any())

        def height(x,y):
            return ray_height.encode(cam,plane(cam,x,y,n))
        step = 1.e-4
        dx = (height(u+step,v)-height(u-step,v))*cam.scale/(2*step)
        dy = (height(u,v+step)-height(u,v-step))*cam.scale/(2*step)
        np.testing.assert_allclose(-q[...,0]/q[...,2],dx,atol=1.e-9)
        np.testing.assert_allclose(q[...,1]/q[...,2],dy,atol=1.e-9)
        sub = np.s_[3:25,9:29]
        local,_ = ray_height.slopes(cam,field[sub],v.shape,size=(92,120),box=(18,6,58,50))
        np.testing.assert_array_equal(q[sub],local)
        near = np.array([[[1.,0.,0.]]])
        self.assertTrue(ray_height.slopes(cam,near,v.shape,box=(40,1,44,55))[1].all())
        with self.assertRaises(ValueError):
            ray_height.slopes(cam,near,v.shape,box=(40,1,47,51))

    def test_projective_interpolation_lands_on_known_plane(self):
        c = camera()
        n = np.array([-.4,.1,1.])
        v,u = np.mgrid[:60,:46].astype(float)
        z = plane(c,u,v,n)
        example = sensor.sensor(replace(fixture(),z=z,
            normal=np.broadcast_to(n/np.linalg.norm(n),(*z.shape,3))),c)
        corners = np.array([[0,0],[0,59],[45,0],[45,59]])
        x,y = corners.T
        xyz = c.unproject(np.column_stack([corners,z[y,x]]))
        hit,_,depth = example.render(xyz,np.array([[0,1,2],[2,1,3]],np.int32))
        self.assertTrue((hit[1:-1,1:-1]>=0).all())
        np.testing.assert_allclose(depth[1:-1,1:-1],z[1:-1,1:-1],atol=2.e-7)
        self.assertEqual(bounds.contradiction(example,margin=0.)['incompatible'],0)

    def test_parallel_bound_and_mixed_sign_interval(self):
        v = fixture()
        z = v.z.copy()
        z[6::3,8::4] += .02
        v = replace(v,z=z)
        cam = Portrait(v.camera.R,v.camera.scale,v.camera.offset,[21.,29.],0.)
        for eps in (0.,.001):
            expected = observed.contradiction(v,margin=eps)
            found = bounds.contradiction(sensor.sensor(v,cam),margin=eps)
            for k in ('inside','valid','incompatible','oneOrMoreDegrees','worstDegrees'):
                self.assertEqual(found[k],expected[k])
            self.assertGreater(found['incompatible'],0)
        axis = np.array([[0.,0.,1.]])
        edges = [np.array([[1.,0.,k]]) for k in (-1.,2.)]
        self.assertEqual(bounds.best_cosine(axis,edges)[0],0.)
        self.assertAlmostEqual(bounds.best_cosine(axis,edges[:1])[0],2**-.5)
        with self.assertRaises(ValueError):
            bounds.best_cosine(axis,[axis*0.])

    def test_alternating_blocks_isolate_depth_dependent_lens(self):
        y,x = np.mgrid[:256,:224]
        q = 2+.3*np.sin(x/12.+y/60.)
        xyz = np.stack([q*(x-104.)/360,q*(y-135.)/360,q],axis=-1)
        example = View("Front",fixture().camera,q,np.ones_like(q,bool))
        cam,held,info = sensor.location(example,xyz,amount=.5)
        np.testing.assert_allclose(cam.center,[104,135])
        self.assertAlmostEqual(cam.inverse_distance,.5*cam.scale/360)
        self.assertEqual(info["held"],int(held.sum()))
        self.assertFalse(held[8,8])
        self.assertTrue(held[9,105])
        self.assertEqual(info["pinholePx"][0],0.)
        self.assertGreater(info["parallelPx"][0],1.)
        with self.assertRaises(ValueError):
            sensor.location(example,xyz*[.98,1.,1.],amount=.5)
        with self.assertRaises(ValueError):
            sensor.location(example,xyz,amount=1.2)

    def test_background_direction_must_reach_the_exterior(self):
        mask = np.zeros((96,160),bool)
        mask[4:91,14:64] = True
        mask[4:91,95:141] = True
        n = np.zeros((*mask.shape,3),'f')
        n[...,1] = 1.
        n[mask] = [0.,0.,1.]
        n[89:91,19:30] = n[83:86,20:30] = n[30:34,14:18] = [0.,1.,0.]
        joints = np.ones((17,2))*67
        fields = {k:(n[:,a:a+80],None,(a,0,a+80,96))
                  for a,k in ((0,"foot0"),(80,"foot1"))}
        with patch.object(model.fit,"SIZE",(160,96)):
            selected = model.reject_floor(mask,joints,fields)
            with self.assertRaises(ValueError):
                model.reject_floor(mask,np.zeros_like(joints),fields)
        self.assertTrue(mask[90,22])
        self.assertFalse(selected[90,22])
        self.assertTrue(selected[84,22])
        self.assertTrue(selected[31,14])
        self.assertEqual((selected!=mask).sum(),22)
