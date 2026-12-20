"""Neutral and moving cut edges have separate failure modes."""
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from base import triangles
from conform import neighbor, fit_margins
from pressure import retain_advance,roll_clearance
from swept import contacts


class LipReduction(unittest.TestCase):
    def test_distance_levels_retain_both_fitted_rolls_through_the_corner(self):
        from types import SimpleNamespace
        from base import catmull,subset
        from conform import islands
        from distance import topology,transition
        from lip_seal import margins

        f,ft,tag=islands()
        ids,j,cage,texture=subset(f,ft,tag==0)
        vertices,full=catmull(len(ids),cage)
        _,charts=catmull(len(j),texture,False)
        _,_,_,refined,split=topology(SimpleNamespace(f=full))
        keep,t=transition(full,refined,split)
        _,uv=transition(charts,refined,split)
        self.assertEqual(t.shape,uv.shape)
        self.assertLess(len(keep),vertices.shape[0])
        # A seal alone is insufficient. Every original triangle on the
        # pressure-tested strip must survive, including edge midpoints on
        # the outer bend. A long diagonal through these can expose a void.
        original=triangles(full)
        surviving={tuple(tri) for tri in keep[t]}
        for roll in margins(ids,cage,False,band=True):
            eligible=original[np.isin(original,roll).all(1)]
            self.assertTrue(len(eligible))
            self.assertTrue(np.isin(roll,keep).all())
            self.assertFalse({tuple(tri) for tri in eligible}-surviving)


class LocalClearance(unittest.TestCase):
    def setUp(self):
        quad=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],float)
        self.pos=np.vstack([quad*1.5,quad+[0,0,.2]])
        self.f=np.arange(8).reshape(2,4)
        self.t=triangles(self.f)
        self.W=neighbor(8,self.f)

    def test_mask_requires_both_evidence_and_an_actual_fold(self):
        ids=np.arange(8)
        move=self.pos*0.
        move[4,2]=-.3
        clear=move*.5
        for sign in (-1,1):
            p=self.pos*[sign,1,1]+[3,-1,15]
            for width in (.65,2.1):
                rim=[(ids,np.full(8,width),1.)]
                accepted,record=fit_margins(p,self.f,self.W,clear.copy(),np.ones(8),rim)
                np.testing.assert_array_equal(accepted,clear)
                self.assertFalse(record[0]['reweighted'])
                # The cage intersects, yet Catmull–Clark rounds its
                # single projecting corner clear of the second surface.
                transient=move*.79
                keep,record=fit_margins(p,self.f,self.W,transient.copy(),np.ones(8),rim)
                self.assertGreater(record[0]['proposed'],0)
                self.assertEqual(record[0]['refined'],0)
                np.testing.assert_array_equal(keep,transient)
                safe,report=fit_margins(p,self.f,self.W,move.copy(),np.ones(8),rim)
                self.assertGreater(report[0]['proposed'],0)
                self.assertEqual(report[0]['remaining'],0)
                self.assertFalse(contacts([p,p+safe],self.t,[[0,1]]).any())
                if width<1.:np.testing.assert_array_equal(safe,0.)
                else:self.assertGreater(abs(safe[4,2]),0.)

    def test_roll_relaxes_only_an_intersecting_displacement(self):
        move=self.pos*0.
        move[4,2]=-.3
        good=move*.5
        untouched,result=roll_clearance(self.pos,good,self.t,self.W)
        self.assertIs(untouched,good)
        self.assertEqual(result['steps'],0)
        fixed,result=roll_clearance(self.pos,move,self.t,self.W)
        self.assertGreater(result['before'],0)
        self.assertEqual(result['after'],0)
        self.assertFalse(contacts([self.pos,self.pos+fixed],self.t,[[0,1]]).any())
        np.testing.assert_array_equal(fixed[:4],0.)
        self.assertLess(fixed[4,2],0.)

    def test_intermediate_crossing_is_not_a_valid_stroke(self):
        # Both endpoints clear. A rigid translation cannot be fixed by
        # smoothing the displacement, so leave a visible failure.
        move=self.pos*0.
        move[4:,2]=-.4
        self.assertFalse(contacts([self.pos,self.pos+move],self.t,[[0,0],[1,1]]).any())
        unchanged,result=roll_clearance(self.pos,move,self.t,self.W)
        self.assertIs(unchanged,move)
        self.assertGreater(result['after'],0)

    def test_jaw_stroke_clears_the_opposing_lip_and_keeps_tooth_clearance(self):
        # An incisor pressing on one lip in an open vowel also moves
        # the same vertex in a closed-mouth jaw advance.
        original=self.pos*0.
        original[0,2]=.35
        for scale in (.48,1.,2.3):
            move=original*scale
            rest=self.pos*scale+[12.,2.,-30.]
            relaxed,report=roll_clearance(rest,move,self.t,self.W)
            self.assertGreater(report['before'],0)
            self.assertLess(relaxed[0,2],move[0,2])
            held,report=roll_clearance(rest,move,self.t,self.W,translation=True)
            self.assertEqual(report['after'],0)
            self.assertGreaterEqual(held[0,2],move[0,2]-1.e-10)
            self.assertGreater(held[4,2],0.)
            self.assertFalse(contacts([rest,rest+held],self.t,[[0,1]]).any())
            np.testing.assert_array_equal(held[:,:2],move[:,:2])
            clear=move*.45
            self.assertIs(roll_clearance(rest,clear,self.t,self.W,translation=True)[0],clear)

    def test_split_material_boundary_is_pinned_through_either_filter(self):
        # A separate lining uses the preconditioned cage movement. Both
        # the smoothing and retained forward pressure reach this border.
        pinned=np.array([1,2,3,7])
        for i,depth,translation in ((4,-.30,False),(0,.35,True)):
            move=np.zeros_like(self.pos)
            move[i,2]=depth
            free,_=roll_clearance(self.pos,move,self.t,self.W,translation=translation)
            self.assertTrue(free[pinned].any())
            held,report=roll_clearance(self.pos,move,self.t,self.W,
                                       translation=translation,pinned=pinned)
            self.assertGreater(report['before'],0)
            self.assertEqual(report['after'],0)
            np.testing.assert_array_equal(held[pinned],move[pinned])
            self.assertFalse(contacts([self.pos,self.pos+held],self.t,[[0,1]]).any())
            unchanged,report=roll_clearance(self.pos,move,self.t,self.W,
                                            translation=translation,pinned=np.arange(len(move)))
            self.assertIs(unchanged,move)
            self.assertGreater(report['after'],0)

    def test_clearance_transfer_is_local_and_never_uses_a_retreat_as_pressure(self):
        rest=np.vstack([self.pos,self.pos+[15.,0.,0.]])
        move=rest*0.
        move[0,2]=.3
        trial=move.copy()
        trial[0,2]=.14
        trial[3,0]=.015
        resolved=retain_advance(rest,move,trial,self.t)
        np.testing.assert_array_equal(resolved[8:],trial[8:])
        np.testing.assert_array_equal(resolved[:,:2],trial[:,:2])
        self.assertAlmostEqual(resolved[4,2],.16)
        self.assertIs(retain_advance(rest,trial,move,self.t),move)
        move=self.pos*0.
        move[:4,2]=.4
        result,report=roll_clearance(self.pos,move,self.t,self.W,translation=True)
        self.assertIs(result,move)
        self.assertGreater(report['after'],0)

    def test_cornea_inside_a_closed_chord(self):
        from lid_envelope import reserve
        # Both endpoints clear the cornea. Their connecting line does not.
        path=np.array([[-2.,0.,13.18],[2.,0.,13.18]])
        gaze=np.array([0.,0.,1.])
        self.assertTrue((np.linalg.norm(path,axis=1)>13.25).all())
        np.testing.assert_allclose(reserve(path,12.,gaze),.07)
        self.assertLessEqual(max(reserve(path,12.,[1.,0.,0.])),0.)
        self.assertLessEqual(max(reserve(path+[0.,0.,.1],12.,gaze)),0.)

    def test_only_the_two_corners_are_extrema_after_globe_clearance(self):
        from lid_envelope import ordered_lift
        line=np.array([[-12.02,0.,-.1],[-12.,0.,0.],[0.,0.,12.],
                       [12.,0.,0.],[12.003,0.,-.1]])
        amount=np.array([.01,.22,.11,.17,.05])
        for side in (-1,1):
            p=line*[side,1.,1.]
            move=ordered_lift(p,amount,side)
            self.assertTrue((side*np.diff((p+move)[:,0])>0.).all())
            self.assertTrue((np.linalg.norm(p+move,axis=1)>=np.linalg.norm(p,axis=1)+amount-1e-10).all())
            np.testing.assert_array_equal(ordered_lift(p,amount*0.,side),0.)

    def test_normal_volume_cannot_refold_an_earlier_clear_lid(self):
        from lid_envelope import limit_volume
        from types import SimpleNamespace
        mesh=SimpleNamespace(v=self.pos*.01,f=self.f,shapes={})
        ids=np.arange(8).reshape(2,4)
        d=np.zeros((2,4))
        d[1,0]=-.3
        safe=d*.5
        for side in ('Left','Right'):
            def guard(offset):
                return limit_volume(mesh,np.zeros(3),side,ids,'eyeBlink'+side,offset)
            accepted,result=guard(safe)
            self.assertIs(accepted,safe)
            self.assertEqual(result,{})
            change,result=guard(d)
            self.assertGreater(result['newIntervals'],0)
            self.assertLess(abs(change[1,0]),.2)
            self.assertGreater(abs(change[1,0]),0.)
            self.assertEqual(guard(change)[1],{})


if __name__=='__main__':unittest.main()
