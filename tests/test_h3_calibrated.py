"""Synthetic tests for calibration, profile checks and edge diagnostics."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np


FOLDER=Path(__file__).resolve().parents[1]/'proof'/'83-body'
with patch.object(sys,'path',[str(FOLDER),str(FOLDER.parents[1]/'pipeline'),*sys.path]):
    study={p.stem for p in (FOLDER.parent/'82-references').glob('*.py')}
    previous={k:sys.modules.pop(k) for k in study if k in sys.modules}
    try:
        import h3_calibrated as fit
        import h3_front_fit as frontal
        import h3_proportions as shape
        import h3_leg_cameras as legs
        import h3_folds as folds
        import h3_locks as locks
        import h3_budget as budget
        import h3_profile_check as profiles
    finally:
        for k in study:
            sys.modules.pop(k,None)
        sys.modules.update(previous)


class Calibration(unittest.TestCase):
    def test_check_aliases_cannot_leak_into_a_guide(self):
        order=['front','side','rear']
        checks=['unused']
        frames=[dict(job=j) for j in order+checks]
        inputs={j:str(i) for i,j in enumerate(order+checks)}
        cache={k:{'image.png':v} for k,v in inputs.items()}
        row=dict(frames=frames,inputs=inputs)
        budget.require_images(row,order,checks,cache)
        with self.assertRaises(ValueError):
            budget.require_images(row,order,['rear'],cache)
        with self.assertRaises(ValueError):
            budget.require_images(row,order[::-1],checks,cache)
        inputs['unused']=inputs['front']
        cache['unused']=cache['front']
        with self.assertRaises(ValueError):
            budget.require_images(row,order,checks,cache)

    def test_leg_only_photo_still_costs_a_full_image(self):
        for name in budget.ROUTES:
            row=budget.contract(name)
            extra=row['slots'][row['body']:]
            self.assertEqual(extra,[] if row['upper']==name else ['left135'])
            self.assertEqual(row['slots'][0],'front')
            self.assertEqual(len(row['slots']),len(set(row['slots'])))

    def test_exact_input_and_pose_prefix(self):
        order=['front','side','rear']
        series=dict(order=order,held=['separate'])
        frames=[dict(job=j,scale=10,used=False) for j in [*order,'separate']]
        inputs={f['job']:str(i) for i,f in enumerate(frames)}
        row=dict(frames=frames,inputs=inputs)
        guide=dict(closure=dict(index=3),frames=[dict(f,used=i<3) for i,f in enumerate(frames)],inputs=inputs)
        fit.same_guides(series,row,guide,3)
        for k,value in [('job','separate'),('scale',11),('used',False)]:
            other=list(guide['frames'])
            other[2]=dict(other[2],**{k:value})
            with self.assertRaises(ValueError):
                fit.same_guides(series,row,dict(guide,frames=other),3)
        with self.assertRaises(ValueError):
            fit.same_guides(dict(series,held=['rear']),row,guide,3)
        with self.assertRaises(ValueError):
            fit.same_guides(series,row,dict(guide,inputs=dict(inputs,front='changed')),3)
        with self.assertRaises(ValueError):
            fit.same_guides(series,row,guide,2)

    def test_local_fit_regions_do_not_receive_parallel_updates(self):
        hand=SimpleNamespace(weight=lambda v:np.array([.3,.2,1.]))
        xyz=np.array([[0,-.7,0],[0,-.5,0],[0,.1,0]])
        np.testing.assert_allclose(fit.Protected(hand,True).weight(xyz),[1.,.2,1.])
        np.testing.assert_allclose(fit.Protected(hand,False).weight(xyz),[.3,.2,1.])

    def test_moving_a_locked_vertex_fails_before_taper(self):
        v=np.zeros((4,3))
        m=SimpleNamespace(xyz=v)
        with self.assertRaisesRegex(ValueError,'committed'):
            fit.soften(m,SimpleNamespace(xyz=v+1),([0],1),[],.012)

    def test_locked_controls_give_distinct_photo_budgets(self):
        cfg={'order':['front','left45','rear','left','right45','right','high']}
        first=locks.contract(cfg,'three')
        self.assertEqual(first[1],['front','left45','rear'])
        self.assertEqual(first[2],[])
        self.assertEqual(locks.contract(cfg,'offset')[2],[1,3,4])
        with self.assertRaises(ValueError):
            locks.contract({'order':['front','left45']},'three')


class Contour(unittest.TestCase):
    def test_both_profile_directions_and_unreliable_axis(self):
        body=np.zeros((600,315),bool)
        body[50:550,115:200]=True
        body[170:190,104:125]=True
        joints=np.ones((17,3))
        joints[[5,6],1]=120
        joints[[11,12],1]=300
        for face,ref in [('Left',body),('Right',body[:,::-1])]:
            obj=SimpleNamespace(view=SimpleNamespace(name=face,foreground=ref),joints=joints)
            result=profiles.lean(obj)
            self.assertEqual(result['corrected'],.022)
            self.assertEqual(result['axisDegrees'],0.)
        joints[5,2]=.12
        with self.assertRaises(ValueError):
            profiles.lean(obj)

    def test_screened_offsets_follow_silhouette_translation(self):
        image=np.zeros((72,76),bool)
        image[9:63,12:62]=True
        goal=np.roll(image,2,axis=1)
        offsets=frontal.offsets(image,frontal.signed(goal),3.)
        self.assertGreater(offsets[36,12,0],.5)
        self.assertGreater(offsets[36,61,0],.5)
        self.assertAlmostEqual(offsets[36,12,1],0.,places=6)
        np.testing.assert_allclose(frontal.offsets(image,frontal.signed(image),3.),0.)
        with self.assertRaises(ValueError):
            frontal.signed(image&False)

    def test_same_height_reference_and_both_profile_bands(self):
        body=np.zeros((600,315),bool)
        body[50:550,115:200]=True
        body[170:190,104:125]=True
        self.assertEqual(shape.profile(body,body),dict(original=.022,extended=.022))
        self.assertEqual(shape.profile(np.roll(body,8,axis=1),body),shape.profile(body,body))
        body[174]=False
        self.assertIsNone(shape.profile(body,body))

    def test_width_ignores_two_disjoint_arms(self):
        body=np.zeros((600,315),bool)
        body[50:550,110:205]=True
        body[140:360,40:85]=True
        body[140:360,230:275]=True
        self.assertEqual(set(shape.torso(body,body).values()),{.19})

    def test_missing_surface_pixels_stay_in_the_counts(self):
        i=np.repeat(np.arange(6)[:,None],50,axis=1)
        j=np.broadcast_to(np.arange(50),(6,50))
        z=i*.002
        n=np.zeros((6,50,3))
        n[...,2]=1.
        valid=np.ones_like(z,dtype=bool)
        cut=valid.copy()
        cut[4,:6]=0
        out=shape.residuals(i,j,(z,n,valid),(z,n,cut))
        self.assertEqual((out['eligible'],out['measured']),(50,44))
        self.assertEqual(out['raw']['edgeMm'],2.)
        self.assertEqual(out['surface']['edgeDeg'],0.)
        out=shape.residuals(i,j,(z,n,valid),(z,n,~valid))
        self.assertEqual(out,dict(eligible=50,measured=0))

    def test_one_transverse_crease_is_counted_once(self):
        v=np.array([[-.2,.1,-.04],[-.2,.2,-.04],[-.23,.1,-.04],[-.2,.1,-.01]])
        mesh=SimpleNamespace(xyz=v,faces=np.array([[0,1,2],[1,0,3]]))
        self.assertEqual(len(legs.creases(mesh,lo=.01,hi=.32)),1)
        self.assertEqual(folds.report(mesh)['arms'],[100.,0.])
        self.assertEqual(folds.report(mesh)['shins'],[0.,0.])
