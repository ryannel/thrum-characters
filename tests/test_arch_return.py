"""An obscured enamel edge or a lonely photograph cannot reshape the bite."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from arch_return import observed,upper_bound
from dentition import Arch
from occlusal import MAX_TURN_RATE


def shot(name,extent=50.,h=1.,error=.4,translate=0.):
    # The enamel is measured from the leftmost to rightmost supported
    # column. There is one extra cell of uncertainty at each end.
    x=np.arange(-extent*.5,extent*.5+.1*h,h)+translate
    a,b=-32.+translate,32.+translate
    data=np.c_[x,4.-.03*x,-3.-.03*x]
    return dict(source=name+'.png',alignmentMm=error,mouth=dict(
        left=a,right=b,confidence=.9,lips=np.zeros((4,1+round((b-a)/h))),
        regions=dict(maxilla=data)))


def subject(extent=50.):
    stimuli={k:shot(k,extent) for k in ('full','laugh','stretch')}
    size=[[8.,6.,7.,7.,7.,10.,10.],[9.]*7]
    spec=dict(upperSize=size,upperCurve=[.018,.032,14.],visibleArchWidth=extent,biteRise=1.2)
    return SimpleNamespace(identity={'regions':{'teeth':{}}},studies=stimuli,
                           cfg={'age':.5,'dentition':spec},dental_origin=np.zeros(3))


def placed(arch):
    s=np.linspace(-55.,55.,2201)
    return arch.place(s,np.sin(s),np.cos(s))


class Exposure(unittest.TestCase):
    def test_distance_is_translation_and_reflection_invariant(self):
        for dx in (0.,-37.,83.):
            a=shot('full',translate=dx)
            self.assertEqual(observed(a,42.),(50.,52.4))
            m=a['mouth']
            m['left'],m['right']=-m['right'],-m['left']
            m['regions']['maxilla']=m['regions']['maxilla'][::-1]*[-1.,1.,1.]
            self.assertEqual(observed(a,42.),(50.,52.4))

    def test_sampling_and_registration_have_independent_allowances(self):
        for spacing,error in ((.5,.1),(1.,.1),(2.,.7)):
            bounds=observed(shot('full',h=spacing,error=error),42.)
            self.assertAlmostEqual(bounds[1],50.+2*spacing+error)

    def test_skips_unsupported_edges_and_bad_grids(self):
        base=shot('full')
        cases=[{},dict(prior=True),dict(alignmentMm=1.1),dict(alignmentMm=float('nan'))]
        self.assertIsNone(observed(None,42.))
        for extra in cases[1:]:
            self.assertIsNone(observed({**base,**extra},42.))
        self.assertIsNone(observed(shot('full',extent=40.),42.))
        self.assertIsNone(observed(shot('full',extent=62.),42.))
        for mutate in ('gap','reverse','sliver','one_side','bad','few','zero'):
            a=copy.deepcopy(base)
            row=a['mouth']['regions']['maxilla']
            if mutate=='gap':row=np.delete(row,11,0)
            if mutate=='reverse':row=row[::-1]
            if mutate=='sliver':row[-1,1]=row[-1,2]+.15
            if mutate=='one_side':row=row[10:]
            if mutate=='bad':row[6,0]=np.inf
            if mutate=='few':row=row[:2]
            if mutate=='zero':row[9,1]=row[9,2]
            a['mouth']['regions']['maxilla']=row
            with self.subTest(case=mutate):self.assertIsNone(observed(a,42.))

    def test_one_duplicate_or_disagreement_is_insufficient(self):
        first=shot('full')
        for other in (first,None,shot('laugh',extent=54.),dict(prior=True),
                      {**shot('laugh'),'mouth':{**first['mouth'],'confidence':.38}}):
            self.assertIsNone(upper_bound(dict(full=first,laugh=other),42.))
        width,observations=upper_bound(dict(full=first,laugh=shot('laugh',extent=52.)),42.)
        self.assertEqual(width,54.4)
        self.assertEqual(set(observations),{'full','laugh'})


class ArchGeometry(unittest.TestCase):
    def test_preserve_spans_arc_length_and_mandible(self):
        face=subject()
        prior=copy.deepcopy(face)
        prior.studies={}
        a,b=Arch(prior,False),Arch(face,False)
        self.assertIsNone(a.bend)
        self.assertIsNotNone(b.bend)
        np.testing.assert_array_equal(placed(a)[700:1501],placed(b)[700:1501])
        np.testing.assert_array_equal(placed(Arch(prior,True)),placed(Arch(face,True)))
        np.testing.assert_allclose(np.hypot(np.diff(b.x),np.diff(b.z)),np.diff(b.s),atol=1.e-10)
        self.assertTrue(np.all(np.diff(b.x)>0.))
        self.assertTrue(np.all(np.diff(b.z)<0.))
        change=b.bend
        self.assertGreater(change['firstMolarBeforeMm'],change['firstMolarAfterMm'])
        self.assertGreaterEqual(change['firstMolarAfterMm'],change['limitMm'])
        self.assertLessEqual(change['extraRadiansPerMm']+.032,MAX_TURN_RATE)
        np.testing.assert_array_equal(placed(b),placed(Arch(face,False)))

    def test_preserve_supported_width_compact_and_art_direction(self):
        for key in ('wide','sparse','casual','authored','overspecified','missing'):
            f=subject(60. if key=='wide' else 50.)
            if key=='sparse':f.studies={'stretch':shot('stretch')}
            if key=='casual':f.identity['captureMode']='compact'
            if key=='authored':f.identity['regions']['teeth']['upperCurve']={'override':[.02,.04,14.]}
            if key=='overspecified':f.cfg['dentition']['adjust']={'UL2':{'depth':.1}}
            if key=='missing':del f.cfg['dentition']['upperSize']
            expected=copy.deepcopy(f)
            expected.studies={}
            with self.subTest(case=key):
                arch=Arch(f,False)
                self.assertIsNone(arch.bend)
                np.testing.assert_array_equal(placed(arch),placed(Arch(expected,False)))
