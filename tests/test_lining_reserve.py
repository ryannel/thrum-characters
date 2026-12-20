"""An existing jaw swing can occupy the space required by a rising vowel."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from lining_clearance import Clearance
from lining_reserve import GAP_MM,KEYS,fit,safe_fraction,shorter_swing,accepts_fold


class Swing(unittest.TestCase):
    key='__liningArc_jaw'

    def setUp(self):
        p=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        self.tri=np.array([[0,1,2]])
        self.arc=np.broadcast_to([0.,0.,.5],p.shape).copy()
        self.frames=[{self.key:0.},{self.key:1.},{self.key:0.}]
        self.links=np.array([[0,1],[1,2]])
        self.paths=(self.frames,self.links,[('jaw',0),('jaw',1)])
        self.data={k:(p+6.,self.tri,{}) for k in ('Gingiva','Tongue','Face')}
        # The cusp starts behind the wall, follows it and returns. Reducing
        # the swing by 100% collides even though both endpoints are clear.
        cusp=p*.3+[.05,.05,-.3]
        self.data.update(Mouth=(p,self.tri,{self.key:self.arc}),
                         Teeth=(cusp,self.tri,{self.key:self.arc.copy()}))
        self.rails=[(1,None,self.tri,np.ones_like(self.tri)*25.)]

    def test_reference_requires_identical_rest_and_topology(self):
        from types import SimpleNamespace
        from buccal import matching_fold,solve_key
        a,b,d=self.data['Mouth']
        mesh=SimpleNamespace(v=a.copy(),f=b.copy())
        source=a,b,d
        self.assertIsNone(matching_fold(None,mesh))
        self.assertIs(matching_fold(source,mesh),d)
        mesh.f=mesh.f[:,::-1]
        self.assertIsNone(matching_fold(source,mesh))
        mesh.f=b
        mesh.v[1,2]+=.0001
        self.assertIsNone(matching_fold(source,mesh))
        id_args=self.data,[],a,d,3.
        self.assertNotEqual(solve_key(*id_args),solve_key(*id_args,reference=d))

    def test_reuse_checks_pinned_contacts_and_the_intervals_between_clear_endpoints(self):
        frames=[{},{KEYS[0]:1.},{}]
        links=self.links
        trial=np.zeros((len(KEYS),1,3,3))
        trial[0,0]=self.arc
        with patch('lining_reserve.channel_paths',return_value=(frames,links,[])):
            self.assertTrue(accepts_fold(self.data,self.tri,trial,3))
            self.assertFalse(accepts_fold(self.data,self.tri,-trial,3))
            # A pure arc can be unsafe even if the primary move is safe.
            trial[1,0]=-self.arc*2.
            frames[1][KEYS[1]]=1.
            self.assertFalse(accepts_fold(self.data,self.tri,trial,3))
            frames[1].pop(KEYS[1])
            v,t,d=self.data['Teeth']
            self.data['Teeth']=v+[0.,0.,.299],t,d
            self.assertFalse(accepts_fold(self.data,self.tri,trial,3))

    def test_reuse_needs_profile_and_front_evidence_at_both_scales(self):
        good=(0.,4.,0.,5.,0.,0.,4.,0.,5.,0.)
        bad=(.3,1.,0.,5.,0.,0.,4.,0.,5.,0.)
        seq=[{KEYS[0]:1.}]*4
        def verify(last=good,front=0.):
            def measure(*args,**kwargs):
                if 'row_width' in kwargs and len(args)==4:return lambda *a:(.5,1.3,1.)
                return lambda x,report=False:(0.,3.2,0.) if report else front
            def hook(result):
                return lambda x,report=False:result if report else 0.
            with patch('voice_lining.fit',return_value={}), \
                patch('lining_reserve.paths',return_value=dict(A=seq,surprise=seq,hinge=seq)), \
                patch('lining_reserve.accepts_fold',return_value=True), \
                patch('lining_reserve.evaluate',side_effect=measure), \
                patch('lining_reserve.reserves',return_value=[]), \
                patch('lining_tip.views',side_effect=[hook(good)]*5+[hook(last)]):
                return fit(self.data,self.rails,lambda w:[None],steps=3,reference={KEYS[0]:self.arc})
        self.assertFalse(verify(bad))
        self.assertFalse(verify(front=-100.))
        np.testing.assert_array_equal(verify()[KEYS[0]],self.arc)

    def test_jaw_candidate_preserves_a_supported_side_and_checks_both_actions(self):
        from lining_reserve import JAW,jaw_support
        rail=self.rails[0]
        ref={k:self.arc.copy() if i%2==0 else self.arc*0. for i,k in enumerate(JAW)}
        local=np.stack([ref[k][rail[2]] for k in JAW])*.5
        good=(0.,4.,0.,5.,0.,0.,4.,0.,5.,0.)
        # A distant cheek can hide the missing near wall completely.
        open_side=(1.,0.,0.,5.,0.,0.,4.,0.,5.,0.)
        track={'jaw':[{JAW[0]:1.}],'hinge':[{JAW[2]:1.}]}
        def replay(prior,*,last=good,clear=True,render=0.,source=ref):
            def hook(result):
                return lambda move,report=False:result if report else render
            start=good if prior is local else open_side
            with patch('lining_reserve.paths',return_value=track), \
                patch('lining_reserve.accepts_fold',return_value=clear) as guard, \
                patch('lining_tip.views',side_effect=[hook(start)]+[hook(good)]*3+[hook(last)]) as check:
                outcome=jaw_support(self.data,rail,None,0,3,source,prior)
                return outcome,guard.call_count,[a.args[5] for a in check.call_args_list]
        old,calls,rates=replay(local)
        self.assertIs(old,local)
        self.assertEqual((calls,rates),(0,[8]))
        for prior in (None,local*0.):
            accepted,calls,rates=replay(prior)
            np.testing.assert_array_equal(accepted,local*2.)
            self.assertEqual((calls,rates),(1,[8,8,13,8,13]))
            self.assertIs(replay(prior,last=open_side)[0],prior)
            self.assertIs(replay(prior,clear=False)[0],prior)
            self.assertIs(replay(prior,render=-100.)[0],prior)
            self.assertIs(replay(prior,source={JAW[0]:self.arc})[0],prior)

    def test_hinge_can_intersect_a_cusp_even_when_the_registered_jaw_clears(self):
        from lining_reserve import JAW
        frames=[{JAW[0]:1.},{JAW[1]:1.,JAW[3]:1.},{JAW[2]:1.}]
        trial=np.zeros((4,1,3,3))
        trial[0,0]=trial[2,0]=self.arc
        with patch('lining_reserve.channel_paths',return_value=(frames,self.links,[])):
            self.assertTrue(accepts_fold(self.data,self.tri,trial,3,JAW))
            trial[3,0]=-self.arc*2.
            self.assertFalse(accepts_fold(self.data,self.tri,trial,3,JAW))

    def test_only_accept_tested_reductions(self):
        accepted=[]
        def check(f):
            if f>.31:return False
            accepted.append(f)
            return True
        fraction=safe_fraction(check,3.)
        self.assertIn(fraction,accepted)
        self.assertLess(3.*(.31-fraction),GAP_MM)
        self.assertEqual(safe_fraction(lambda a:False,1.),0.)
        self.assertEqual(safe_fraction(lambda a:True,1.),1.)
        self.assertEqual(safe_fraction(lambda a:True,GAP_MM),0.)

    def test_hold_both_endpoints_preserve_clearance_and_leave_input_alone(self):
        with patch('lining_reserve.channel_paths',return_value=self.paths):
            key,ids,change=shorter_swing(self.data,self.tri,self.key,53)
            self.assertIsNone(shorter_swing(self.data,self.tri,'missing',53))
        self.assertEqual(key,self.key)
        guard=Clearance(self.data,self.frames,self.links,self.tri,margin=GAP_MM)
        self.assertFalse(guard.test().any())
        motion=np.zeros_like(guard.base)
        motion[1,ids]=change
        self.assertFalse(guard.test(motion).any())
        self.assertTrue(guard.test(motion*1.1).any())
        self.assertTrue(np.all(change[:,:,2]<0.))
        np.testing.assert_array_equal(motion[[0,2]],0.)
        np.testing.assert_array_equal(self.arc[:,2],.5)

    def test_pinned_or_already_supported_patch_does_not_move(self):
        v,t,d=self.data['Teeth']
        self.data['Teeth']=(v+[0.,0.,.299],t,d)
        with patch('lining_reserve.channel_paths',return_value=self.paths):
            self.assertIsNone(shorter_swing(self.data,self.tri,self.key,53))
        for fitted in (True,False):
            old={KEYS[0]:self.arc} if fitted else {}
            with patch('voice_lining.fit',return_value=old),patch('lining_reserve.paths',return_value={'A':[{}]}), \
                patch('lining_reserve.evaluate',return_value=lambda *a:(0.,3.2,0.)),patch('lining_reserve.reserves') as retry:
                self.assertIs(fit(self.data,self.rails,lambda w:[None]),old)
                retry.assert_not_called()

    def test_decline_an_ineffective_or_single_resolution_repair(self):
        proposal=(self.key,self.tri,-self.arc[self.tri]*.2)
        ok=(0.,3.,0.,5.,0.,0.,3.,0.,5.,0.)
        short=(0.,1.4,0.,5.,0.,0.,3.,0.,5.,0.)
        def try_motion(after):
            with patch('voice_lining.fit',side_effect=[{},{KEYS[0]:self.arc}]), \
                patch('lining_reserve.paths',return_value={'A':[{}]}), \
                patch('lining_reserve.evaluate',return_value=lambda *a:(.4,1.3,1.)), \
                patch('lining_reserve.reserves',return_value=[proposal]), \
                patch('lining_tip.views',side_effect=[lambda *a:ok,lambda *a:after]):
                return fit(self.data,self.rails,lambda w:[None])
        self.assertFalse(try_motion(short))
        result=try_motion(ok)
        np.testing.assert_allclose(result[self.key],self.arc*.8)
        np.testing.assert_array_equal(self.data['Mouth'][2][self.key],self.arc)
