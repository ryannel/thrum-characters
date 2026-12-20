"""Motion plates keep control inputs, camera and the recorded viewer paired."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('scripts','pipeline')]
import compare_motion as film


class MotionComparison(unittest.TestCase):
    def setUp(self):
        self.home=tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.root=Path(self.home.name)
        self.name='one'
        self.controls=[dict(controls={'jawOpen':.2},motion={'pitch':.2})]
        self.base=dict(mode='mix',subject=self.name,frames=1,fps=24,partial=False,wind=.42,
                       inputs=film.schedule_id(self.controls),applied='public',mesh='hero',
                       screen=dict(width=544,height=500,lighting='Capture',yaw=0.),
                       camera=dict(subject=self.name,target=[1.,2.,3.],offset=[3.,5.,8.],
                                   field=12.,activeHair='hero'),publication=None)
        self.after=deepcopy(self.base)
        self.after.update(publication='checked',mesh='new')
        self.after['camera']['activeHair']='new'

    def test_strip_only_internal_values_keep_motion_and_public_directions(self):
        frame=deepcopy(self.controls)
        frame[0]['controls']['__jawArc']=.15
        with patch.object(film,'viewer_sequence',return_value=frame):
            self.assertEqual(film.schedule('mix',True),self.controls)
        self.assertIn('__jawArc',frame[0]['controls'])

    def test_speech_movie_uses_the_diagnostic_timeline_and_public_controls(self):
        from inspect_speech import speech
        hz=film.rate('speech')
        self.assertEqual(hz,30)
        study=speech(True,hz)
        track=film.schedule('speech',True)
        self.assertEqual(len(track),round(hz*study['seconds'])+1)
        for r,q in zip(track,study['sweep'],strict=True):
            pub={k:v for k,v in q.items() if not k.startswith('__')}
            self.assertEqual(set(r['controls']),set(pub))
            for k,v in pub.items():self.assertAlmostEqual(r['controls'][k],v,places=10)

    def test_reject_incomplete_camera_mismatch_and_changed_motion(self):
        cropped={**self.after,'screen':{**self.after['screen'],'targetMm':[0.,-50.,-120.]}}
        with self.assertRaisesRegex(ValueError,'screen'):
            film.comparable(self.base,cropped)
        film.comparable(self.base,self.after)
        for key,value in dict(frames=2,fps=30,subject='two',wind=.12,inputs='other',applied='other',
                              mode='smile',partial=True,publication=None,screen={}).items():
            with self.subTest(key=key),self.assertRaises(ValueError):
                film.comparable(self.base,{**self.after,key:value})
        for key in ('target','offset','field'):
            altered=deepcopy(self.after)
            altered['camera'][key]=np.asarray(altered['camera'][key])+.0002
            with self.subTest(key=key),self.assertRaises(ValueError):
                film.comparable(self.base,altered)
        with self.assertRaises(ValueError):
            film.comparable({**self.base,'partial':True},self.after)

    def test_publication_requires_this_mesh_and_groom(self):
        hair=self.root/'manifest.json'
        hair.write_text('{"heads":["hero"]}')
        args=self.root,self.name,'hero',hair
        self.assertIsNone(film.publication(*args))
        p=self.root/'exports'/self.name/'published.json'
        p.parent.mkdir(parents=True)
        proof=dict(subject=self.name,models={'lod0.glb':'hero'},hair=json.loads(hair.read_text()))
        p.write_text(json.dumps(proof))
        self.assertEqual(film.publication(*args),film.digest(p))
        with self.assertRaises(ValueError):film.publication(self.root,self.name,'other',hair)
        hair.write_text('{"heads":["other"]}')
        with self.assertRaises(ValueError):film.publication(*args)

    def test_native_playback_matches_clip_phase_and_preserves_different_public_weights(self):
        film.comparable({**self.base,'mode':'playback'},
                        {**self.after,'mode':'playback','applied':'different'})
        file=self.make_source('current',self.after)
        name=file.with_name('playback.mp4')
        file.rename(name)
        with patch.object(film,'viewer_sequence',return_value=[{}, {}, {}]):
            track=film.schedule('playback',True)
            self.assertEqual([x['at'] for x in track],[0.,.5,1.])
            self.assertTrue(all(x['action']=='Smile' and x['amount']==1. for x in track))
            inputs=name.with_name('playback-controls.json')
            inputs.write_text(json.dumps(track))
            resolved=name.with_name('playback-applied.json')
            applied=[{'mouthSmileLeft':f} for f in (0.,.71,0.)]
            resolved.write_text(json.dumps(applied))
            report={**self.after,'mode':'playback','video':film.digest(name),'frames':3,'fps':30,
                    'inputs':film.schedule_id(track),'applied':film.schedule_id(applied),
                    'camera':{**self.after['camera'],'expressive':True}}
            name.with_suffix('.json').write_text(json.dumps(report))
            args=(self.root/'current',self.name,'playback')
            self.assertEqual(film.source(*args)[0],name)
            resolved.write_text('[{}, {}, {}]')
            with self.assertRaises(ValueError):film.source(*args)
            resolved.write_text(json.dumps(applied))
            track[1]['at']=.6
            inputs.write_text(json.dumps(track))
            report['inputs']=film.schedule_id(track)
            name.with_suffix('.json').write_text(json.dumps(report))
            with self.assertRaises(ValueError):film.source(*args)

    def make_source(self,tag,report):
        folder=self.root/tag/self.name
        folder.mkdir(parents=True)
        file=folder/'mix.mp4'
        file.write_bytes(b'clip')
        (folder/'mix-controls.json').write_text(json.dumps(self.controls))
        file.with_suffix('.json').write_text(json.dumps({**report,'video':film.digest(file)}))
        return file

    def test_tampering_with_movie_or_schedule_fails_before_encoding(self):
        for tag in ('movie','controls','camera'):
            data=deepcopy(self.base)
            if tag=='camera':data['camera']['activeHair']='other'
            file=self.make_source(tag,data)
            if tag=='movie':file.write_bytes(b'another take')
            if tag=='controls':(file.parent/'mix-controls.json').write_text('[{}]')
            with self.subTest(tag=tag),self.assertRaises(ValueError):
                film.source(self.root/tag,self.name,'mix')

    def test_join_labels_the_unpublished_side_and_rejects_extra_frames(self):
        import io
        from contextlib import nullcontext
        self.make_source('before',self.base)
        self.make_source('after',self.after)
        out=self.root/'pair.mp4'
        o=SimpleNamespace(names=[self.name],mode='mix',before=self.root/'before',after=self.root/'after',out=out)
        frame=np.zeros((500,544,3),np.uint8)
        out.write_bytes(b'joined')
        for extra in (False,True):
            sink=io.BytesIO()
            def reader(path):
                it=iter([(True,frame),(extra,frame if extra else None)])
                return SimpleNamespace(read=lambda:next(it),release=lambda:None)
            with patch.object(film,'encode',return_value=nullcontext(sink)), \
                 patch.object(film.cv2,'VideoCapture',side_effect=reader), \
                 patch.object(film,'title',wraps=film.title) as title:
                if extra:
                    with self.assertRaisesRegex(ValueError,'Extra frames'):film.join(o)
                    continue
                film.join(o)
                title.assert_called_once_with(self.name,'mix',544,False)
            self.assertEqual(len(sink.getvalue()),2*544*564*3)
            row=json.loads(out.with_suffix('.json').read_text())
            self.assertEqual(row['frames'],1)
            self.assertEqual(row['timeline'][0]['after']['mesh'],'new')
