"""Paired projections must not conceal a failing tooth or a worse region."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('scripts','pipeline')]
from inspect_arch import quadrants,compare
from check_smile_pressure import errors
from inspect_speech import exposed,steps


class Arch(unittest.TestCase):
    def setUp(self):
        centres=np.array([[x,y,0.] for y in (1.,-1.) for x in range(-7,7)])
        self.p=(centres[:,None,:]+[[0.,0.,0.],[.75,0.,0.],[0.,.75,0.]]).reshape(-1,3)
        self.t=np.arange(len(self.p)).reshape(-1,3)
        self.d={'jawOpen':np.where(self.p[:,1:]<0.,.1,0.)}

    def test_quadrants_do_not_depend_on_arch_offset_or_triangle_order(self):
        groups=quadrants(self.p+[10.,0.,0.],self.t[::-1],self.d)
        self.assertEqual(list(map(len,groups)),[7]*4)
        for g,start in zip(groups,[7,0,21,14]):
            np.testing.assert_array_equal(g[::-1],self.t[start:start+7])

    def test_disconnect_and_cross_jaw_rejected(self):
        d=np.zeros_like(self.p)
        with self.assertRaises(ValueError):quadrants(self.p,self.t,{'jawOpen':d})
        d[0]=1.
        with self.assertRaises(ValueError):quadrants(self.p,self.t,{'jawOpen':d})
        self.t[-1,0]=self.t[0,0]
        with self.assertRaises(ValueError):quadrants(self.p,self.t,self.d)

    def test_other_quadrant_cannot_hide_a_lost_tooth(self):
        f=quadrants(self.p,self.t,self.d)
        current=(self.p,f)
        self.assertEqual(compare(current,current,0.,12)['differenceMm2'],0.)
        # A corresponding tooth in the other row overlaps on screen.
        v=self.p.copy()
        v[42:,1]+=2.
        row=[*f]
        row[0]=row[0][1:]
        a=compare((v,f),(v,row),0.,12)
        self.assertGreater(a['missingMm2'],0.)
        self.assertEqual(a['extraMm2'],0.)
        self.assertEqual(a['depthMaeMm'],0.)
        b=compare((v,row),(v,f),0.,12)
        self.assertEqual(a['missingMm2'],b['extraMm2'])
        with self.assertRaises(ValueError):compare(current,(v,row[:3]),0.,12)
        with self.assertRaises(ValueError):compare(current,current,0.,0)


class Pressure(unittest.TestCase):
    def test_mask_preserves_worse_pixels_ties_and_unsigned_extremes(self):
        before=np.array([255,0,0,4],dtype=np.uint8)
        after=np.array([0,5,0,7],dtype=np.uint8)
        target=np.zeros_like(before)
        result=errors(before,after,target,np.array([True,True,True,False]))
        self.assertEqual(result['samples'],3)
        self.assertEqual(result['before']['peak'],255)
        self.assertEqual(result['after']['peak'],5)
        self.assertEqual([result[k] for k in ('improved','same','worse')],[1,1,1])
        empty=errors(before,after,target,np.zeros(4,bool))
        self.assertEqual(empty['samples'],0)
        self.assertIsNone(empty['before'])
        self.assertIsNone(empty['after'])


class FirstHitMotion(unittest.TestCase):
    def setUp(self):
        self.tri=np.array([[0,1,2]])
        self.p=np.array([[-2.,-3.,1.],[2.,-3.,1.],[0.,3.,1.]])
        self.start=dict(Mouth=(self.p,self.tri),Face=(self.p*[6.,6.,0.],self.tri))

    def test_record_both_ends_even_when_a_visible_cheek_disappears(self):
        finish={**self.start,'Mouth':(self.p+[3.,4.,-2.],self.tri)}
        a=exposed(self.start,0,0,4)
        b=exposed(finish,0,0,4)
        for first,last in (steps(self.start,finish,a,b)['Mouth'],
                           steps(finish,self.start,b,a)['Mouth'][::-1]):
            self.assertEqual(first['peakMm'],5.)
            self.assertEqual(first['rmsMm'],5.)
            self.assertIsNone(last)

    def test_depth_only_motion_has_no_screen_step_until_the_camera_turns(self):
        finish={**self.start,'Mouth':(self.p+[0.,0.,4.],self.tri)}
        for angle,value in [(0,0.),(-30,2.),(30,2.)]:
            a=exposed(self.start,angle,0,4)
            b=exposed(finish,angle,0,4)
            for record in steps(self.start,finish,a,b)['Mouth']:
                self.assertEqual(record['peakMm'],value)
                self.assertEqual(record['rmsMm'],value)
