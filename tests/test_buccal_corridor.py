"""An open smile needs a moving cheek behind the lip, clear of the teeth."""
from pathlib import Path
import json
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
import buccal_corridor as wall
from corner_check import CORRIDOR,valid_corridor,corridor_matches,valid_sweep
from lining_clearance import channel_paths


class PosteriorWall(unittest.TestCase):
    def arch(self,side=1,shift=0.,scale=1.):
        # A constant width arch, a skin seam, a pinned fold, a high
        # cheek, a point beside a molar, and a point behind the last tooth.
        z=np.arange(0.,-37.,-1.)
        t=np.stack([np.full(len(z),side*20.),np.zeros(len(z)),z],1)
        p=np.array([[25.,0.,-9.],[25.,0.,-12.],[25.,20.,-13.],
                    [25.,0.,-14.],[25.,0.,-36.],[12.,0.,-10.],[26.,0.,-1.]])
        p[:,0]*=side
        origin=np.array([0.,-2.,shift])
        poses={k:(xyz*scale+origin,None) for k,xyz in (('Mouth',p),('Teeth',t),('Gingiva',t))}
        return poses,(side,np.array([0]),np.array([[1]]),None),origin,7.*scale

    def test_move_scales_and_reflects_with_the_arch_without_moving_lip_or_throat(self):
        for side in (-1,1):
            for shift,scale in ((-19.,.75),(0.,1.),(50.,1.4)):
                dx=wall.side_wall(*self.arch(side,shift,scale))
                np.testing.assert_allclose(dx,np.array([0.,0.,0.,4.5,0.,0.,0.])*scale)

    def test_leave_absent_or_unsupported_arch_unchanged(self):
        poses,rail,center,span=self.arch()
        self.assertFalse(wall.side_wall(poses,(-1,*rail[1:]),center,span).any())
        for s in (np.nan,-1.,0.,100.):
            self.assertFalse(wall.side_wall(poses,rail,center,s).any())
        for tag in ('Teeth','Gingiva'):poses[tag]=(np.zeros((0,3)),None)
        self.assertFalse(wall.side_wall(poses,rail,center,span).any())
        self.assertEqual(wall.fit(poses,[rail],None,span),{})

    def test_do_not_cover_teeth_or_move_an_already_backed_corner(self):
        arguments=self.arch()
        for before,measure in ((0.,lambda dx:(0.,0.)),(3.,lambda dx:(0.,1.)),
                               (3.,lambda dx:(3.,0.)),(.1,lambda dx:(0.,0.))):
            with patch.object(wall,'exposure',return_value=(before,measure)):
                self.assertIsNone(wall.propose(*arguments))
        with patch.object(wall,'exposure',return_value=(3.,lambda dx:(0.,0.))):
            dx,*_=wall.propose(*arguments)
            self.assertGreater(dx[3],0.)
            self.assertLess(dx[3],.3)  # equivalent support uses the smallest trial

    def test_a_newly_exposed_gap_counts_against_the_fit(self):
        before=np.array([[-22.,-18.,-10.,-9.]])
        hidden=np.full_like(before,-30.)
        aperture=np.ones_like(before,dtype=bool)
        new=np.array([[-13.,-18.,-22.,-9.]])
        project=lambda *_:new
        fields={'Mouth':before,'Face':hidden,'Teeth':hidden,'Gingiva':hidden}
        image=(project,None,before,fields,aperture)
        poses={'Mouth':(np.zeros((1,3)),None),'Teeth':(np.array([[0.,0.,-20.]]),None)}
        with patch('buccal.camera',return_value=image):
            deep,measure=wall.exposure(poses,np.zeros(3),1,7.,rate=1)
        self.assertEqual(deep,1.)
        self.assertEqual(measure(np.zeros(1)),(1.,0.))

    def test_active_segments_include_entry_and_exit_with_no_clip_bridge(self):
        a,b=CORRIDOR
        extra={'A':[{}, {}, {a:.8},{b:.35},{},{}],'B':[{a:.1},{}]}
        with patch('lining_clearance.paths',return_value={}):
            frames,links,names=channel_paths(CORRIDOR,4,extra)
        self.assertEqual(names,[('A',1),('A',2),('A',3),('B',0)])
        self.assertEqual(len(frames),6)
        np.testing.assert_array_equal(links,[[0,1],[1,2],[2,3],[4,5]])

    def test_closed_smile_without_an_open_corrective_sweeps_entry_hold_and_exit(self):
        clip=[{}, {}, {'__closedSmile':.9}, {'__closedSmile':1.}, {}, {}]
        with patch('lining_clearance.paths',return_value={}), \
                patch('motion.control_paths',return_value={}), \
                patch('motion.performances',return_value={'Soft':{'channels':clip}}):
            frames,links,names=wall.smile_paths(113)
        expected=[(f'Soft.{rate}.{version}',i) for version in (0,1)
                  for rate in (15,30) for i in (1,2,3)]
        self.assertEqual(names,expected)
        for (start,end),(_,i) in zip(links,names):
            self.assertEqual((frames[start],frames[end]),(clip[i],clip[i+1]))

    def example(self):
        t=np.arange(3)[None]
        panel=np.array([[-1.,0.,0.],[-1.,2.,0.],[-1.,0.,2.]])
        shift=np.broadcast_to([2.,0.,0.],panel.shape).copy()
        parts={'Mouth':(panel,t,{CORRIDOR[1]:shift})}
        for i,k in enumerate(('Teeth','Face','Tongue','Gingiva')):
            parts[k]=(panel+[1.+5.*i,.13,.22],t,{})
        return parts

    def test_collision_only_between_samples_is_flagged_on_export(self):
        data=self.example()
        active={CORRIDOR[1]:1.}
        # Neither endpoint touches the tooth. It crosses the lining at .5.
        paths=([{},active],np.array([[0,0],[1,1],[0,1]]),
               [('rest',0),('peak',1),('cross',2)])
        record={}
        with patch.object(wall,'smile_paths',return_value=paths):
            r=wall.audit(data,{},record,113)
        self.assertEqual(r['flagged'],1)
        self.assertEqual(record,{'buccal.cross.2':{'Mouth/corridor':{'count':1,'interval':2}}})

    def test_unknown_or_malformed_deltas_never_pass(self):
        data=self.example()
        d=data['Mouth'][2]
        original=d.pop(CORRIDOR[1])
        self.assertIsNone(wall.audit(data,{},{},113))
        for k,move in (('__buccal_corrupt',original),(CORRIDOR[0],np.zeros_like(original)),
                       (CORRIDOR[1],np.ones_like(original)),(CORRIDOR[1],np.full_like(original,np.nan))):
            d.clear()
            d[k]=move
            with self.assertRaises(ValueError):wall.audit(data,{},{},113)

    def test_review_binds_all_motion_tracks_to_exported_targets(self):
        from collections import Counter
        _,_,names=wall.smile_paths(113)
        report=dict(channels=list(CORRIDOR),samples=2,steps=113,flagged=0,vertices=5,
                    triangles=4,intervals=len(names),byPath=dict(Counter(k for k,_ in names)))
        self.assertTrue(valid_corridor(report,113))
        for key in ('full.jawRight','gentle.full','gentle.tongueOut','Smile.30.0','Soft.15.1','Reel.15.1'):
            paths=report['byPath'].copy()
            paths['other']=paths.pop(key)
            self.assertFalse(valid_corridor(dict(report,byPath=paths),113))
        for k,v in (('vertices',0),('steps',53),('flagged',1),('channels',[]),('intervals',113)):
            self.assertFalse(valid_corridor(dict(report,**{k:v}),113))
        sweep=dict(steps=113,controls={},mode='unchanged',flagged=0)
        self.assertTrue(valid_sweep(sweep))
        self.assertFalse(valid_sweep(dict(sweep,corridor={})))
        with tempfile.TemporaryDirectory() as dest:
            path=Path(dest)/'test.glb'
            def export(keys):
                doc={'meshes':[dict(name='Mouth',extras={'targetNames':keys},
                                    primitives=[dict(targets=[{}]*len(keys))])]}
                b=json.dumps(doc).encode()
                b+=b' '*(-len(b)%4)
                path.write_bytes(struct.pack('<4sIII4s',b'glTF',2,len(b)+20,len(b),b'JSON')+b)
            export(['jawOpen'])
            self.assertTrue(corridor_matches(path,sweep))
            self.assertFalse(corridor_matches(path,dict(sweep,corridor=report)))
            export(list(CORRIDOR))
            self.assertFalse(corridor_matches(path,sweep))
            self.assertTrue(corridor_matches(path,dict(sweep,corridor=report)))
            export(CORRIDOR[1:])
            self.assertFalse(corridor_matches(path,dict(sweep,corridor=report)))
