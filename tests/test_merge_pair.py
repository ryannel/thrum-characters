"""Camera feasibility, unchanged geometry, incompatible inputs and stage history."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from depth.camera import Camera
from depth.rays import View
from depth.detail import decompose
from depth.lenses import fit_support, reachable
from depth.merge import SensorPair, extend_normals
from depth.section import Portrait
from depth.overlap import slope_map
from depth.membrane import solve
from depth.contacts import ordered
from importlib.util import module_from_spec,spec_from_file_location

spec=spec_from_file_location('surface_stages',ROOT/'proof/80-surface/stages.py')
stages=module_from_spec(spec)
spec.loader.exec_module(stages)


def pose(scale=1.):
    return Camera(np.eye(3),scale,[4.,3.,1.])


def pair():
    h,w=7,9
    y,x=np.indices((h,w))
    z=np.ones_like(x,'f')
    visible=z>0
    q=np.c_[x.ravel(),y.ravel(),z.ravel()].astype('f')
    n=np.zeros((h,w,3),'f')
    n[...,2]=1.
    first=View('a',pose(),z,visible,n)
    rot=Rotation.from_euler('y',-37,degrees=True).as_matrix()
    second=View('b',Camera(rot,1.,[4.,3.,1.]),z,visible,n)
    return SensorPair(5.,q,np.zeros((0,3),'i'),np.zeros_like(q,'uint8'),first,second,
                      visible,visible,n,n,dict(z=z,raw=z,mask=visible))


class CameraSupport(unittest.TestCase):
    def test_strict_on_either_end_and_invalid_values(self):
        for bad in ([24.,-.1],[.1,24.],[.1,np.nan],[0.]):
            self.assertFalse(reachable(dict(support=bad)))
        self.assertTrue(reachable(dict(support=[.13,-.11])))

    def test_same_camera_left_untouched(self):
        fit={'support':[.03,.04],'first':pose().record()}
        with patch('depth.lenses.global_fit') as run:
            out=fit_support(pair(),np.eye(3),fit)
        run.assert_not_called()
        self.assertEqual(out['first'],fit['first'])

    def test_last_attempt_is_evaluated(self):
        bad = {'support':[0.,1.]}
        last = {'support':[0.,.1]}
        with patch('depth.lenses.global_fit',side_effect=[bad,bad,last]) as fit:
            result = fit_support(pair(),np.eye(3),bad)
        self.assertEqual(len(result['attempts']),4)
        self.assertEqual(result['support'],last['support'])
        self.assertEqual(fit.call_count,3)

    def test_infeasible_camera_must_refit_or_stop(self):
        initial={'support':[24.,0.]}
        with patch('depth.lenses.global_fit',return_value={'support':[0.,0.]}) as run:
            ans=fit_support(pair(),np.eye(3),initial)
        self.assertEqual(ans['attempts'],[[24.,0.],[0.,0.]])
        run.assert_called_once()
        with patch('depth.lenses.global_fit',return_value=initial):
            with self.assertRaises(ValueError):fit_support(pair(),np.eye(3),initial)


class Geometry(unittest.TestCase):
    def test_scale_and_exact_solution(self):
        for scale in [.1,1.,20.]:
            x,y=np.meshgrid(np.arange(20),np.arange(16))
            z=((.22*x+.12*y)/scale).astype('f')
            n=np.broadcast_to(np.float32([-.22,.12,1]),(*z.shape,3))
            cam=Portrait(np.eye(3),scale,[5,6,0],[4,6],0)
            a,b,_=slope_map(cam,z,n)
            result=solve(z,np.ones_like(z),[a[:,:-1],b[:-1]],
                         [np.ones_like(a[:,:-1]),np.ones_like(b[:-1])])
            np.testing.assert_allclose(z,result,atol=1.e-5/scale)

    def test_matched_regions_are_one_to_one(self):
        score=np.array([[3.,0.,0.],[8.,0.,0.],[0.,1.,0.],[0.,0.,5.]])-.1
        self.assertEqual(sorted(ordered(score)),[(1,0),(2,1),(3,2)])

    def test_never_change_known_normals(self):
        p=pair()
        rgb=np.arange(p.mask.size*3,dtype='uint8').reshape((*p.mask.shape,3))
        valid=p.mask.copy()
        valid[2,3]=False
        field=dict(normal=rgb,normalValid=valid)
        pre=rgb.copy()
        extend_normals(p,field,field)
        np.testing.assert_array_equal(p.n.reshape(rgb.shape)[valid],rgb[valid])
        np.testing.assert_array_equal(pre,rgb)

    def test_detail_analysis_keeps_observations_and_their_domain(self):
        a=pair()
        true=a.oa.normal.copy()
        normal=true.copy()
        z=a.oa.z.copy()
        valid=a.mask.copy()
        valid[2,3]=False
        normal[2,3]=0.
        guide,amount=decompose(normal,z,valid,1.,5.)
        np.testing.assert_array_equal(guide,normal)
        self.assertFalse(amount.any())
        self.assertTrue((z==1).all())

    def test_detail_prior_respects_units(self):
        z=np.ones((80,80),'f')
        n=np.zeros((*z.shape,3),'f')
        n[...,2]=1.
        n[35:45,26:54:2,0]=.6
        n[35:45,27:55:2,0]=-.6
        n/=np.linalg.norm(n,axis=2,keepdims=True)
        guide,w=decompose(n,z,z>0,5.,62.5)
        self.assertGreater(w[40,40],.45)
        self.assertLess(abs(guide[40,40,0]),abs(n[40,40,0]))
        other,t=decompose(n,z*.1,z>0,50.,6.25)
        np.testing.assert_allclose(guide,other,atol=1.e-6)
        np.testing.assert_allclose(w,t,atol=1.e-6)


class History(unittest.TestCase):
    def test_never_interleave_captures_or_missing_angles(self):
        first=dict(used=['front'],key='f',stage=1,sheet='a')
        both=dict(used=['front','left45'],key='b',stage=2,sheet='a')
        series=stages.upsert([first],both)
        with self.assertRaises(ValueError):stages.upsert(series,dict(both,sheet='b'))
        with self.assertRaises(ValueError):stages.upsert([first],dict(both,stage=3))
        with self.assertRaises(ValueError):stages.upsert([first],dict(both,used=['front','front']))
        update=stages.upsert(series,dict(both,key='c'))
        self.assertEqual([k['key'] for k in stages.sequence(update,'a')],['f','c'])
        self.assertTrue(update[1]['previous'])
        self.assertEqual(update[1]['key'],'b')

