"""An ear and a temple can have the same silhouette normal at their junction."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from pinna_join import edge,supported
from temple_return import crowded,turn


class PinnaJoin(unittest.TestCase):
    @staticmethod
    def profile(rate,loss=0.,dx=0.,dy=0.):
        y,x=np.indices((int(35*rate),int(35*rate)))/rate
        h=y-16.-dy
        temple=14.+dx-.05*h-loss*np.clip(1.+h/5.,0.,1.)
        return (x<temple)|((x<24.+dx)&(h>=0.))

    def test_taper_visible_in_both_front_views_despite_a_registration_offset(self):
        for rate in (6,9,13):
            face=self.profile(rate)
            for dx,dy in ((0.,0.),(.85,1.3),(-1.5,-1.7)):
                data=crowded(face,self.profile(rate,1.1),self.profile(rate,1.,dx,dy),
                             rate,rate,rate,10.)
                self.assertIsNotNone(data)
                row,observed,col,first,second,ids=data
                self.assertGreaterEqual(len(ids),5)
                self.assertTrue(np.all(first[ids]<observed[ids]))
                self.assertTrue(np.all(second[ids]<observed[ids]))

    def test_temple_taper_preserves_an_open_gap_and_rejects_unpaired_occlusion(self):
        rate=9.
        face=self.profile(rate)
        narrow=self.profile(rate,1.)
        offset=self.profile(rate,dx=-1.5)
        for a,b,c in [(face,face,face),(narrow,face,face),(face,narrow,face),
                      (face,narrow,offset),(face,narrow,self.profile(rate,1.,dy=6.)),
                      (face,self.profile(rate,.08),narrow)]:
            self.assertIsNone(crowded(a,b,c,rate,rate,rate,10.))
        for cropped in (np.ones_like(face),np.zeros_like(face),face[:,120:129]):
            self.assertIsNone(turn(cropped,rate,10.))

    @staticmethod
    def shape(defect=1.,shift=.9,rate=8.):
        x=np.arange(0.,13.,1./rate)
        dist=np.maximum(0.,8.-x)
        target=.1*(x-6.)**2
        y=target-defect*np.clip((4.-x)/3.,0.,1.)
        return dict(x=x,dist=dist,observed=y,target=target,guide=target+shift,
                    weight=np.ones_like(y),px=rate,pitch=rate,rim=10.)

    def test_follow_the_second_edge_below_overlapping_temple(self):
        src=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,-1,-1],[-1,-1,-1],
                      [-1,1,-1],[1,1,-1],[1,1,-1]],float)
        y,_,ok=edge(src,np.array([5.7,4.7,5.]),2.)
        np.testing.assert_array_equal(ok,[True,True,False])
        np.testing.assert_allclose(y[:2],[5.5,4.5])

    def test_relative_drop_in_either_direction_at_different_scales(self):
        for rate in (5.,8.,12.):
            for defect in (-1.5,1.5):
                for shift in (-1.4,1.9):
                    trial=self.shape(defect,shift,rate)
                    indices,offset=supported(**trial)
                    self.assertAlmostEqual(offset,shift)
                    self.assertGreaterEqual(np.ptp(trial['x'][indices]),5./rate)
                    self.assertLess(trial['x'][indices].max(),4.)

    def test_no_movement_if_rim_already_matches_or_shift_is_global(self):
        for shift in (-2.,0.,1.4):
            self.assertIsNone(supported(**self.shape(0.,shift)))
        self.assertIsNone(supported(**self.shape(.12)))

    def test_inconsistent_occluded_or_missing_references_do_not_authorise_a_move(self):
        for kind in ('opposite','covered','missing','lost','separated'):
            r=self.shape()
            if kind=='opposite':r['guide']+=2.*(r['observed']-r['target'])
            if kind=='covered':r['guide'][r['x']<4.]=np.nan
            if kind=='missing':r['guide'][:]=np.nan
            if kind=='lost':r['weight'][r['x']<4.]=0.
            if kind=='separated':r['weight'][::3]=0.
            self.assertIsNone(supported(**r))

    def test_few_guide_samples_or_no_free_rim_leave_the_ear_unchanged(self):
        q=self.shape()
        q['dist'][:]=7.
        self.assertIsNone(supported(**q))
        q=self.shape()
        q['guide'][:]=q['guide']+7.
        self.assertIsNone(supported(**q))
