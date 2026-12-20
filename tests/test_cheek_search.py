"""An infeasible single pose must not exhaust the mixed-path search."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from buccal import pair_fit


class PathGuard:
    def __init__(self):
        self.base=np.zeros((4,3,3))
        self.links=np.array([[0,1],[2,3],[1,3]])
        self.swept=[]

    def test(self,move):
        # The jaw moving too far is sufficient to fail any partner.
        # A separate mixed contact depends on both motions together.
        x=move[1,0,0]
        y=move[3,0,1]
        self.swept.append((x,y))
        return np.array([x>1.,False,x+y>1.5])[:,None]

    def interval(self,i,j):
        def rejects(motion):
            if (i,j)==(0,1):return motion[1,0]>1.
            if (i,j)==(1,3):return motion[0,0]+motion[1,1]>1.5
            raise AssertionError('No witness on an independently clear hinge')
        class Witness:
            base=np.zeros((2,3,3))
            def test(self,delta):return np.array([[rejects(delta.reshape(2,-1))]])
            def witness(self,nodes,locked):return rejects
        return Witness()


class CheekSearch(unittest.TestCase):
    def choose(self,xs,ys):
        guard=PathGuard()
        weights=[{}, {'__lining_jaw':1.}, {}, {'__lining_hinge':1.}]
        def moves(samples,axis):
            for i,amount in enumerate(samples):
                delta=np.zeros((1,3,3))
                delta[0,:,axis]=amount
                yield -i,delta,np.zeros_like(delta)
        result=pair_fit(guard,weights,[list(moves(xs,0)),list(moves(ys,1))],
                        np.array([[0,1,2]]),np.array([False]),('jaw','hinge'))
        return result,guard.swept

    def test_invalid_isolated_moves_do_not_count_again_for_every_partner(self):
        # Swapping the number of partners must not change feasibility.
        for count in (1,100):
            bundle,checks=self.choose([2.]*94+[1.],[.4]*count)
            self.assertIsNotNone(bundle)
            self.assertEqual(checks[-1],(1.,.4))
            self.assertLessEqual(len(checks),3)

    def test_preserve_first_match_and_check_a_mixed_path(self):
        a,b=self.choose([.9,.8],[.4,.1])
        self.assertEqual(b,[(.9,.4)])
        self.assertTrue(np.all(a[0,:,:,0]==.9))
        result,checks=self.choose([.9],[.7,.45])
        self.assertEqual(checks,[(.9,.7),(.9,.45)])
        self.assertTrue(np.all(result[2,:,:,1]==.45))
        self.assertIsNone(self.choose([.9],[.7,.8])[0])
        self.assertIsNone(self.choose([2.],[.1])[0])
