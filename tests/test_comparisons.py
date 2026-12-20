"""An older rig can lack derived inner-cheek controls, but no public input can change."""
import copy,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('scripts','pipeline')]
from compare_rebuild import paired_mouth,study_crop,transmission,smile_readout,motion_clips


class MotionComparison(unittest.TestCase):
    def setUp(self):
        js={'poses.js':'a','performance.js':'b'}
        self.film=dict(mode='playback',mesh='hero',frames=3,fps=2,scripts=js)
        sizes=dict(widthMm=45.,Teeth={'areaMm2':6.},Gingiva={'areaMm2':0.})
        self.row=dict(mesh='hero',level=0,hz=2,seconds=1.,samples=3,scripts=js,
                      sweep=[dict(phase=p,**sizes) for p in (0,.5,1)],
                      probes={'full':dict(source='prior',**sizes)})

    def test_exact_recording_keeps_estimates_distinct(self):
        data=smile_readout(self.row,self.film)
        self.assertEqual(data['frames'],[[45.,6.,0.]]*3)
        self.assertEqual(data['source'],'prior')
        self.assertEqual(motion_clips(None,None,None,None,None),[])

    def test_reject_other_build_rate_solver_and_partial_or_offset_animation(self):
        for kwargs in [dict(mesh='other'),dict(level=1),dict(hz=12),dict(seconds=4.),dict(samples=2),
                       dict(scripts={'poses.js':'new'}),dict(sweep=self.row['sweep'][:2])]:
            with self.assertRaises(ValueError):smile_readout({**self.row,**kwargs},self.film)
        for phase in (.4,float('nan')):
            self.row['sweep'][1]['phase']=phase
            with self.assertRaisesRegex(ValueError,'timeline'):smile_readout(self.row,self.film)

    def test_reject_non_measurement_or_unsupported_mode(self):
        self.row['sweep'][1]['widthMm']=float('nan')
        with self.assertRaisesRegex(ValueError,'projections'):smile_readout(self.row,self.film)
        with self.assertRaisesRegex(ValueError,'Unknown motion'):
            motion_clips(None,'one',[],[('wrong',None,None)],None)


class Comparison(unittest.TestCase):
    def setUp(self):
        ctrl={'jawOpen':1,'__jawArc':0}
        self.base=dict(subject='one',mode='Beauty',lighting='Capture',width=1000,height=620,
                       camera=dict(heightMm=67.58,pupilSpanMm=62.5),
                       poses={'opening':dict(controls=ctrl,source='transition',frames=[dict(yaw=90)])})
        self.recent=copy.deepcopy(self.base)
        self.controls=self.recent['poses']['opening']['controls']
        self.controls.update(__lining_hinge=1,__liningArc_hinge=0)

    def test_only_new_channel_pair_from_rig_is_allowed(self):
        paired_mouth((self.base,self.recent))
        self.assertEqual(len(self.base['poses']['opening']['controls']),2)
        for k,value in [('__jawArc',.1),('__liningArc_hinge',.1),('__surprise',.1),
                        ('jawOpen',.8),('jawForward',0),('__lining_hinge',.9)]:
            moved=copy.deepcopy(self.recent)
            moved['poses']['opening']['controls'][k]=value
            with self.subTest(key=k),self.assertRaises(ValueError):
                paired_mouth((self.base,moved))
        self.controls.pop('__lining_hinge')
        with self.assertRaises(ValueError):paired_mouth((self.base,self.recent))

    def test_camera_angle_and_evidence_match(self):
        for k,v in [('camera',{}),('lighting','Side'),('mode','Clay')]:
            with self.assertRaises(ValueError):paired_mouth((self.base,{**self.base,k:v}))
        for k,v in [('frames',[dict(yaw=-90)]),('source','capture')]:
            moved=copy.deepcopy(self.base)
            moved['poses']['opening'][k]=v
            with self.assertRaises(ValueError):paired_mouth((self.base,moved))
        self.base['poses']['opening']['frames'].append(dict(yaw=90))
        with self.assertRaises(ValueError):paired_mouth((self.base,self.base))

    def test_existing_lining_change_needs_two_exact_replays(self):
        before=self.base['poses']['opening']['controls']
        before.update(__lining_hinge=.75,__liningArc_hinge=.25)
        pair=(self.base,self.recent)
        with self.assertRaisesRegex(ValueError,'earlier-viewer'):paired_mouth(pair)
        with self.assertRaisesRegex(ValueError,'earlier derived'):paired_mouth(pair,ROOT)
        with tempfile.TemporaryDirectory() as folder:
            old=Path(folder)
            (old/'web').mkdir()
            (old/'package.json').write_text('{"type":"module"}')
            (old/'web/poses.js').write_text('export const weight=.75')
            (old/'web/performance.js').write_text("""
                import {weight} from './poses.js'
                export function resolveMouth(w){
                  return {...w,__jawArc:0,__lining_hinge:weight,__liningArc_hinge:1-weight}
                }
            """)
            trace=paired_mouth(pair,old)
            self.assertEqual(trace['retimed'],{'opening':['__liningArc_hinge','__lining_hinge']})
            self.assertNotEqual(*trace['solvers'])
            for side,key in ((0,'__lining_hinge'),(1,'__liningArc_hinge'),(1,'jawOpen'),
                             (0,'__jawArc'),(1,'__other'),(0,'__liningArc_unknown')):
                changed=copy.deepcopy(pair)
                changed[side]['poses']['opening']['controls'][key]=.001
                with self.subTest(side=side,key=key),self.assertRaises(ValueError):
                    paired_mouth(changed,old)
            del self.controls['__lining_hinge']
            with self.assertRaises(ValueError):paired_mouth(pair,old)

    def test_new_cheek_support_must_match_resolver_and_original_smile(self):
        from inspect_smile import controls
        for name in ('full','gentle','playback'):
            with self.subTest(pose=name):
                pose=controls(ROOT,True,0)['probes'][name]
                source={k:v for k,v in pose.items() if not k.startswith('__buccal_')}
                hidden=pose.keys()-source.keys()
                self.assertTrue(hidden)
                self.base['poses']['opening']['controls']=source
                self.recent['poses']['opening']['controls']=pose
                paired_mouth((self.base,self.recent))
                for key in ['mouthSmileLeft','__jawArc',*hidden]:
                    tampered=copy.deepcopy(self.recent)
                    tampered['poses']['opening']['controls'][key]+=.01
                    with self.assertRaises(ValueError):paired_mouth((self.base,tampered))

    def test_compare_sides_only_in_matched_portrait_samples(self):
        a={'transmission':.12412,'pixels':340}
        b={'transmission':.00281,'pixels':301}
        first=dict(portrait=a,left=a,right=b,interior=b)
        next_=dict(portrait=b,left=b,right=None,interior=a)
        self.assertEqual(transmission([first,next_]),dict(
            transmission=[12.412,.281],region='portrait',sides={'left':[12.412,.281]}))
        del next_['portrait']
        self.assertEqual(transmission([first,next_]),dict(
            transmission=[.281,12.412],region='interior',sides={}))
        with self.assertRaises(ValueError):
            transmission([first,dict(interior=dict(pixels=2,transmission=1.5))])

    def test_estimates_and_transitions_never_supply_a_crop(self):
        for source in ('prior','transition'):
            for yaw in (-90,0,47,90):
                self.base['poses']['opening']['source']=source
                self.assertIsNone(study_crop(None,'opening',yaw,self.base))
        self.base['poses']['opening']['source']='capture'
        for yaw in (-47,-90,75,-75):
            self.assertIsNone(study_crop(None,'opening',yaw,self.base))


if __name__=='__main__':unittest.main()
