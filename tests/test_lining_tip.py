"""A moving cheek can clear its teeth while leaving the tip unsupported."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'pipeline'),str(ROOT/'scripts')]
import lining_tip as repair
from check_corners import backing
from corner_check import TIP_MM
from voice_lining import row_clearance


class TipTest(unittest.TestCase):
    def test_strip_measure_matches_exported_profile_with_sharp_and_sloping_edges(self):
        for rate in (8,13):
            y,x=np.indices((rate*21,rate*23))/rate
            for slope in (0.,.07,.23):
                lip=(x>=2.)&(x<20.-slope*abs(y-8.))&(abs(y-9.)<6.)
                lip[2:4,-3:]=True
                measure=row_clearance(lip,rate,tip_mm=TIP_MM)
                for k in (0.,1.4,2.1,4.):
                    void=lip&((x<20.-k-.19*(y-8.)**2)|(abs(y-5.)<.6))
                    state=backing(lip,void,rate)
                    fraction,width,notch,area=measure(void)
                    self.assertAlmostEqual(width,state['centralMm'],delta=.000051)
                    self.assertAlmostEqual(notch,max(state['upperNotchMm'],state['lowerNotchMm']),delta=.000051)
                    self.assertAlmostEqual(area,state['tipAreaMm2'],delta=.000051)
                    self.assertAlmostEqual(area*fraction,state['tipSkyMm2'],delta=.000051)

    def test_changing_one_frame_cannot_buy_a_larger_gap_or_disturb_small_openings(self):
        rows=np.array([[.09,2.01,0.,1.],[.05,2.,0.,12.],[.051,2.01,0.,10.],[0.,1.99,0.,12.]])
        self.assertEqual(list(repair.profile_loss(rows)>0.),[False,False,True,True])

    def test_displacements_are_deterministic_local_and_mirrored(self):
        nodes=np.arange(54).reshape(-1,3)
        u=nodes//3
        base=np.ones((54,3))
        base[nodes[0:4]]=0.
        mask=nodes%7!=2
        def run(s):return np.array(list(repair.alternatives((s,None,nodes,u),base,mask,4)))
        motion=run(1)
        self.assertEqual(motion.shape,(16,*nodes.shape,3))
        self.assertFalse(motion[:,~mask].any())
        self.assertFalse(motion[:,:4].any())
        self.assertGreater(abs(motion).max(),0.)
        self.assertLess(np.linalg.norm(motion,axis=-1).max(),TIP_MM)
        np.testing.assert_array_equal(motion,run(1))
        np.testing.assert_array_equal(motion,run(-1)*[-1.,1.,1.])
        def refined(s):
            return np.array(list(repair.variations((s,None,nodes,u),base,mask,run(s),1,4)))
        extra=refined(1)
        self.assertFalse(extra[:,~mask].any())
        self.assertFalse(extra[:,:4].any())
        self.assertGreater(abs(extra-motion).max(),0.)
        self.assertLessEqual(np.linalg.norm(extra,axis=-1).max(),TIP_MM+1.e-10)
        np.testing.assert_array_equal(extra,refined(1))
        np.testing.assert_array_equal(extra,refined(-1)*[-1.,1.,1.])

    def test_motion_samples_include_release_up_to_last_active_frame(self):
        def poses(n):
            return {'turn':[dict(weight=i/n) for i in range(n+1)]}
        with patch.object(repair,'paths',poses):
            anchors,inside=repair.window('turn',17,24)
            self.assertEqual(len(anchors),8)
            self.assertEqual(len(inside),56)
            self.assertEqual(sorted(w['weight'] for w in anchors+inside),[i/200 for i in range(136,200)])
            anchors,inside=repair.window('turn',24,25)
            self.assertEqual(len(inside),7)
            self.assertEqual(anchors[-1]['weight'],1.)

    def test_subframe_miss_cannot_be_cancelled_by_a_better_endpoint(self):
        a=np.array([[.0798,2.6,1.25,9.59375,0.]*2]*3)
        b=a.copy()
        b[:,0]=.012
        self.assertEqual(repair.residual(a,b,8),0.)
        b[1,0]=31./(9.59375*64.)
        self.assertGreater(repair.residual(a,b,8),0.)
        b[1,0]=.012
        for k in (4,9):
            b[1,k]=1.
            self.assertEqual(repair.residual(a,b,8),1.)
            b[1,k]=0.
        original=np.zeros((3,3,5))
        raised=original.copy()
        for k in (0,2,3,4):
            raised[1,2,k]=1./(64 if k in (0,3) else 8)
            self.assertEqual(repair.hidden(original,raised),0.)
            raised[1,2,k]*=2.
            self.assertGreater(repair.hidden(original,raised),0.)
            raised[1,2,k]=0.

    def test_one_missing_intermediate_camera_blocks_the_fit(self):
        from types import SimpleNamespace
        nodes=np.arange(15).reshape(-1,3)
        mesh=np.ones((15,3))
        rail=(-1,None,nodes,nodes//3)
        hook=lambda *args: (.075,2.2,0.,10.,0.)*2
        layer=SimpleNamespace(faces=np.zeros((0,3),int))
        with patch.object(repair,'views',side_effect=[hook,hook,None]), \
                patch.object(repair,'layers_for',return_value=[(layer,None,np.array([],bool))]), \
                patch.object(repair,'alternatives') as search:
            result=repair.seat({'Mouth':(mesh,None,{'__lining_jaw':mesh})},rail,None,0,
                               'jaw','__lining_jaw',[{'__lining_jaw':1.}],
                               extra=[{'__lining_jaw':.97}])
            self.assertIsNone(result)
            search.assert_not_called()

    def test_locked_or_absent_rows_cannot_gain_a_new_delta(self):
        nodes=np.arange(15).reshape(-1,3)
        base=np.ones((len(nodes.ravel()),3))
        rail=(1,None,nodes,nodes//3)
        self.assertEqual(list(repair.alternatives(rail,base,np.zeros_like(nodes,bool),1)),[])
        data={'Mouth':(base,None,{'__lining_A':base})}
        self.assertIsNone(repair.seat(data,rail,None,0,'A','__liningTurn_A',[]))

    def test_good_or_unconfirmed_corners_leave_all_vertices_untouched(self):
        nodes=np.arange(15).reshape(-1,3)
        base=np.ones((len(nodes.ravel()),3))
        poses=[dict(__lining_jaw=1.)]
        mesh={'Mouth':(base,None,{'__lining_jaw':base})}
        for gap in (0.,.08):
            def camera(*args):
                return lambda step,report: (gap if args[-1]==8 else 0.,2.2,0.,20.)
            with patch.object(repair,'views',camera),patch.object(repair,'layers_for') as solve:
                self.assertIsNone(repair.seat(mesh,(1,None,nodes,nodes//3),None,0,
                                              'jaw','__lining_jaw',poses))
                solve.assert_not_called()
            self.assertTrue((base==1.).all())

    def test_existing_ray_is_protected_even_if_total_area_improves(self):
        y,x=np.indices((132,144))
        window=(y>23)&(y<120)&(x>16)&(x<120)
        measure=row_clearance(window,8,tip_mm=TIP_MM)
        old=window&(x<103)
        new=window&(x<99)
        first=np.tile(measure(old,old),2)
        good=measure(new,old)
        self.assertTrue(repair.supports(first,good*2))
        new[68,104]=True
        bad=measure(new,old)
        self.assertLess(bad[0],first[0])
        self.assertFalse(repair.supports(first,bad+good))
        self.assertFalse(repair.supports(first,good+bad))

    def test_contact_and_occlusion_cannot_be_traded_between_sides_or_cameras(self):
        base=(.07,2.4,1.1,10.,0.)
        good=(.02,2.6,.8,10.,0.)
        loss=(.01,2.1,.8,10.,0.)
        self.assertTrue(repair.supports(base*2,good*2))
        self.assertFalse(repair.supports(base*2,good+loss))
        self.assertFalse(repair.supports(base*2,loss+good))
