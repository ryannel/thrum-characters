"""Camera translation, conflicting dental evidence and a single rigid bite."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from bite_registration import apply,common,frame
from stretch_enamel import curve_estimate,central_pair


class RegisteredArches(unittest.TestCase):
    def setUp(self):
        self.x=np.arange(-21.,21.,.625)
        self.p=np.random.default_rng(42).normal(size=(30,3))*10.

    def solve(self,shift=-1.38,angle=.043,other=None,faces=None,confidence=.84,noise=.64):
        x=self.x
        y=x*angle+shift
        z=x*(angle if other is None else other)+.27
        return common((x,y),(x,z),[angle,angle] if faces is None else faces,8.,noise,confidence)

    def test_reflection_and_inverse_sign(self):
        a=self.solve()
        b=self.solve(1.38,-.043)
        self.assertTrue(-1.38<a['liftMm']<-.5)
        self.assertTrue(0.<a['rollRad']<.043)
        self.assertEqual(-a['rollRad'],b['rollRad'])
        self.assertEqual(-a['liftMm'],b['liftMm'])

    def test_one_rigid_seat_preserves_every_contact(self):
        def distances(p):return np.linalg.norm(p[:,None]-p[None,:],axis=-1)
        seat=self.solve()
        q=np.concatenate([apply(k,seat) for k in np.split(self.p,[9,15,23])])
        np.testing.assert_array_equal(q,apply(self.p,seat))
        np.testing.assert_allclose(distances(q),distances(self.p),atol=1.e-12)
        np.testing.assert_array_equal(q[:,2],self.p[:,2])
        self.assertIs(apply(self.p,None),self.p)

    def test_uncertainty_is_retained_and_the_roll_starts_continuously(self):
        span=2*min(abs(self.x[abs(self.x)<20.].min()),abs(self.x[abs(self.x)<20.].max()))
        slope=np.sqrt(2.)*.64/span
        a=self.solve(-1.38,slope+.0002)
        b=self.solve(-1.38,slope-.0002)
        self.assertAlmostEqual(a['liftMm'],-(1.38-.64)*.84,places=4)
        self.assertEqual(b['rollRad'],0.)
        self.assertTrue(0.<a['rollRad']<.0002)
        self.assertLess(abs(a['liftMm']-b['liftMm']),1.e-4)

    def test_upper_height_does_not_depend_on_jaw_excursion(self):
        x=self.x
        estimates=[common((x,.052*x-1.6),(x,.052*x+d),[.05,.05],8.,.65,.91)
                   for d in (-4.,0.,6.)]
        self.assertEqual(len({(v['liftMm'],v['rollRad']) for v in estimates}),1)

    def test_agree_before_removing_tilt(self):
        for other,faces in ((-.05,None),(.0,None),(.2,None),(.043,[]),
                            (.043,[None,.05]),(.043,[.05,-.05])):
            with self.subTest(other=other,faces=faces):
                self.assertIsNone(self.solve(.23,other=other,faces=faces))
        self.assertIsNone(self.solve(.22,.012))
        self.assertIsNone(self.solve(.22,.043,noise=2.))
        self.assertIsNone(self.solve(confidence=.27))
        self.assertIsNone(self.solve(-4.,0.))

    def test_sparse_missing_and_corrupt_evidence_abstain(self):
        x=self.x
        full=(x,.04*x-1.4)
        for mask in (x>0,x<0,abs(x)<9,x>-.3,abs(x)>10.):
            partial=(x[mask],full[1][mask])
            self.assertIsNone(common(full,partial,[.041,.042],8.,.6,.9))
            self.assertIsNone(common(partial,full,[.041,.042],8.,.6,.9))
        y=full[1].copy()
        y[22]=np.nan
        self.assertIsNone(common((x,y),full,[.04,.04],8.,.6,.9))
        self.assertIsNone(common((x,np.sin(x)*4.),full,[.04,.04],8.,.6,.9))
        self.assertIsNone(frame({}))

    def test_origin_does_not_specify_the_incisor(self):
        # The same photograph and mask can be registered anywhere in the
        # pupil frame. The observed triplet must move with the mouth.
        labels=np.zeros((340,650),'B')
        labels[50:136,245:406]=1
        edge=np.arange(-23,23,.625)
        def band(fit,record,x,y):
            g=sum(np.exp(-((x-offset)/.29)**2) for offset in (-8.,0.,8.))
            return np.broadcast_to(np.uint8(220.-116.*g)[None,:,None],(len(y),len(x),3)).copy()
        for center in (-11.75,0.,6.7):
            M=np.array([[.1,0],[0,-.1],[center-32.5,0.]])
            data={'maxilla':np.c_[edge+center,edge*0+8.,edge*0]}
            with patch('crown_study.face_patch',side_effect=lambda f,r,x,y:band(f,r,x-center,y)):
                result=central_pair(None,{'mouth':{}},labels,np.zeros(2),np.array([650,340]),
                                    M,data,center=center)
            self.assertIsNotNone(result)
            np.testing.assert_allclose(result['xMm'],np.array([-8.,0.,8.])+center,atol=.11)

    def test_lateral_coverage_moves_with_the_mouth(self):
        prior={'upperCurve':dict(value=[.018,.030,14.]),'lowerCurve':dict(value=[.021,.034,12.])}
        def propose(center):
            row=[[x+center,8.,2.] for x in np.linspace(-23,23,71)]
            return curve_estimate(dict(confidence=.88,edges=dict(maxilla=row),mouthCenterMm=center),prior)
        reference=propose(0.)
        self.assertTrue(reference)
        self.assertEqual(propose(-9.),reference)
        self.assertEqual(propose(13.),reference)
