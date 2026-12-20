"""Falsify impossible outlines without supplying any ranges or shape."""
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from depth.camera import Camera
from depth.visual_hull import Bounds,Outline,vertices


def panel(name,yaw=0.,pitch=0.,roll=0.,*,width=7,up=8,offset=0.,unit=1.,y=0.):
    mask = np.zeros((28,32),bool)
    mask[14-up:15+up,16-width:17+width] = True
    R = Rotation.from_euler('ZXY',[roll,pitch,yaw],degrees=True).as_matrix()
    camera = Camera(R,1/unit,np.array([16.+offset,14.+y,32.*unit]))
    return Outline.from_mask(name,camera,mask),mask


class VisualHull(unittest.TestCase):
    def test_depth_free_bound_on_box_needs_oblique_pair(self):
        src,mask = panel('A',width=9)
        b,_ = panel('B',45,width=5)
        c,_ = panel('C',-45,width=5)
        for q in ([b],[c]):
            bounds = Bounds.collect(q,pixels=0.)
            self.assertTrue(bounds.feasible(src)[mask].all())
        bounds = Bounds.collect([b,c],pixels=0.)
        allowed = bounds.feasible(src)
        self.assertEqual(int((mask&~allowed).sum()),4*17)
        proof = bounds.witness(src,mask)
        self.assertEqual(len(proof['constraints']),2)
        self.assertAlmostEqual(proof['required'],9/np.sqrt(2.)-5.)
        self.assertTrue(bounds.feasible(src,proof['required'])[mask].all())
        self.assertFalse(bounds.feasible(src,proof['required']-.001)[mask].all())

    def test_parallel_sides_and_full_world_unit_change(self):
        for unit in (.001,1.,1000.):
            a,mask = panel('A',unit=unit)
            b,_ = panel('B',0.,offset=4.,unit=unit)
            out = Bounds.collect([b],pixels=1.)
            rec = out.witness(a,mask)
            self.assertAlmostEqual(rec['required']/unit,3.)
            self.assertEqual(len(rec['constraints']),1)
            self.assertEqual(int((mask&~out.feasible(a,2.*unit)).sum()),17)
            self.assertTrue(out.feasible(a,3.*unit)[mask].all())

    def test_open_direction_and_crop_are_not_phantom_constraints(self):
        a,mask=panel('A')
        b,m=panel('B',0.,up=4)
        open_down = Bounds.collect([b],pixels=0.,opening=[0.,-1.,0.])
        self.assertTrue(open_down.feasible(a)[20,16])
        self.assertFalse(open_down.feasible(a)[7,16])
        m[18:,9:24]=True
        cropped = Outline.from_mask('C',b.camera,m)
        self.assertGreaterEqual((cropped.supports()[0]@np.array([0.,1.,0.])).min(),0.)
        self.assertEqual(vertices(mask).shape,(4,2))

    def test_every_integer_pixel_matches_independent_interval_intersection(self):
        a,mask = panel('A',12,-3,14,offset=-3,y=-6)
        others = [panel(name,*angle)[0] for name,angle in
                  [('B',(42,4,0)),('C',(169,-12,-12)),('D',(-58,61,23))]]
        h,w = mask.shape
        y,x = np.indices((h,w))
        base = a.camera.unproject(np.column_stack([x.ravel(),y.ravel(),np.zeros(h*w)]))
        for opening in (None,[0.,-1.,0.]):
            out = Bounds.collect(others,pixels=.25,opening=opening)
            dots = out.normals@a.camera.R[2]
            for extra in (0.,.5,2.4):
                rhs=out.heights+out.padding+extra-base@out.normals.T
                upper = (rhs[:,dots>0]/dots[dots>0]).min(1)
                lower = (rhs[:,dots<0]/dots[dots<0]).max(1)
                np.testing.assert_array_equal(out.feasible(a,extra).ravel(),lower<=upper)

    def test_certificate_matches_independent_linear_program(self):
        a,mask = panel('A',71,13,16,width=12)
        others = [panel('B',2,14,3,width=5)[0],panel('C',138,8,2,width=7)[0],
                  panel('D',-147,14,3,width=8)[0]]
        out = Bounds.collect(others,pixels=.15)
        report = out.witness(a,mask)
        values = []
        for x,y in a.pixels:
            plane = a.camera.unproject(np.array([x,y,0.]))
            mat = np.column_stack((out.normals@a.camera.R[2],-np.ones(len(out.heights))))
            rhs = out.heights+out.padding-out.normals@plane
            ans = linprog([0.,1.],mat,rhs,bounds=(None,None))
            self.assertTrue(ans.success)
            values.append(ans.x[1])
        self.assertAlmostEqual(max(values),report['gap'])
        self.assertGreater(report['required'],0.)
        for k,r in enumerate(report['constraints']):
            self.assertGreaterEqual(r['weight'],0.)
        p = np.asarray(report['zero'])
        d = sum(np.array(q['normal'])*q['weight'] for q in report['constraints'])
        h = sum(q['weight']*(q['padding']+q['support']) for q in report['constraints'])
        for z in (-1.e5,0.,1.e5):
            self.assertAlmostEqual(d@(p+z*a.camera.R[2])-h,report['gap'])

    def test_validation(self):
        a,m = panel('A')
        with self.assertRaises(ValueError):
            Bounds.collect([a,a],pixels=0.)
        with self.assertRaises(ValueError):
            Bounds.collect([a],pixels=0.).feasible(a)
        with self.assertRaises(ValueError):
            Outline.from_mask('B',a.camera,np.zeros_like(m))
        with self.assertRaises(ValueError):
            Bounds.collect([a],pixels=0.,opening=np.zeros(3))
