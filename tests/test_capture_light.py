"""Camera-relative exposure tests and an offline rehearsal of paid-response handling."""
import io,json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'pipeline')]
import banana,capture_light as light


def sample(level=173,span=125):
    # Synthetic frontal layout. Match bilateral patches without using an
    # actual portrait, its demographic labels or its scale.
    y,x=np.mgrid[:3*span,:3*span]/span-1.5
    p=np.zeros((478,2))
    for ids,a,b in [((33,133,263,362),.5,0),((108,67,337,297),.38,-.6),
                    ((103,54,332,284),.76,-.48),((101,117,330,346),.57,.4)]:
        for i,k in enumerate(ids):p[k]=[a*(-1 if i<len(ids)/2 else 1),b]
    for j,(a,b,c) in enumerate(light.BRIDGE):
        p[[a,b,c]]=[[-.2,.1*j+.14],[.2,.1*j+.14],[0,.1*j+.14]]
    p[1]=[0,.62]
    p=(p+1.5)*span
    rgb=np.broadcast_to(np.array([1.,.79,.65])*level,(*x.shape,3)).copy()
    return rgb,p,x,y


def encode(rgb):
    stream=io.BytesIO()
    Image.fromarray(rgb.astype('uint8')).save(stream,format='PNG')
    return stream.getvalue(),dict(model='fixture',usage={'images':1})


class Exposure(unittest.TestCase):
    def test_lower_wing_is_separate_from_bridge_and_from_a_normal_aperture(self):
        rgb,p,x,y=sample(span=144)
        for j,(a,b) in enumerate(light.WINGS):
            p[a]=[1.23*144,(2.00+.06*j)*144]
            p[b]=[1.77*144,(2.00+.06*j)*144]
        # Two actual openings and a bilateral crease must stay acceptable.
        rgb[(abs(abs(x)-.13)<.08)&(abs(y-.63)<.04)]*=.14
        rgb[(abs(abs(x)-.27)<.048)&(abs(y-.59)<.15)]*=.83
        self.assertFalse(light.paired(rgb,p)['flags'])
        for direction in (-1,1):
            shaded=rgb.copy()
            shaded[(abs(x-.27*direction)<.048)&(abs(y-.59)<.15)]*=.55
            info=light.paired(shaded,p)
            self.assertEqual(info['flags'],['nasal wing shadow'])
            self.assertGreater(info['wingEV'][int(direction>0)],light.BRIDGE_EV)
        rgb[(abs(x-.27)<.045)&(abs(y-.56)<.024)]*=.16
        self.assertFalse(light.paired(rgb,p)['flags'])

    def test_matched_render_comparison_reuses_points_and_checks_inputs(self):
        from scripts import audit_capture_light as review
        rgb,points,_,_=sample()
        with tempfile.TemporaryDirectory() as tmp:
            dirs=[Path(tmp)/label for label in ('before','after')]
            for dest in dirs:
                root=dest/'sample'
                root.mkdir(parents=True)
                path=root/'face-Rest-Albedo.png'
                path.write_bytes(encode(rgb)[0])
                frame=dict(mode='Albedo',pose='Rest',source=None,frame=0,sha256=review.digest(path))
                meta=dict(name='sample',mesh='model',lod=0,wind=0,lens=40,size=len(rgb),
                          frames={path.name:frame})
                record=root/'layers.json'
                record.write_text(json.dumps(meta))
            with patch.object(review,'landmarks',return_value=points) as detect:
                result=review.renders('sample',*dirs)
                self.assertEqual(result['before'],result['after'])
                detect.assert_called_once()
                record.write_text(json.dumps(dict(meta,lens=42)))
                with self.assertRaisesRegex(ValueError,'framing'):
                    review.renders('sample',*dirs)
                record.write_text(json.dumps(meta))
                path.write_bytes(encode(rgb*.85)[0])
                with self.assertRaisesRegex(ValueError,'verified neutral'):
                    review.renders('sample',*dirs)

    def test_scale_and_skin_tone(self):
        for level in (54,124,224):
            for span in (62,153):
                rgb,p,x,y=sample(level,span)
                self.assertEqual(light.paired(rgb,p)['flags'],[])
                for side in (-1,1):
                    q=rgb.copy()
                    q[x*side>.05]*=.66
                    self.assertIn('uneven side lighting',light.paired(q,p)['flags'])

    def test_cast_beside_nose_despite_balanced_background(self):
        rgb,p,x,y=sample()
        for side in (-1,1):
            q=rgb.copy()
            q[(abs(x-side*.16)<.06)&(y>.08)&(y<.49)]*=.6
            self.assertEqual(light.paired(q,p)['flags'],['nasal side shadow'])
            # A bright strip alone cannot pass the cheek support check.
            q=rgb.copy()
            q[abs(x-side*.16)<.06]*=1.3
            self.assertFalse(light.paired(q,p)['flags'])

    def test_freckles_moles_pigment_and_beard_do_not_trigger(self):
        rgb,p,x,y=sample()
        rgb[(x-.15)**2+(y-.24)**2<.046**2]*=.22
        rgb[(y>.55)&(x>-.5)]*=.13
        rgb[(y<-.4)&(x<-.65)]*=.45
        rgb[(x>0)&(y>0),1:]*=.72
        rng=np.random.default_rng(413)
        rgb[rng.random(x.shape)<.099]*=.5
        self.assertFalse(light.paired(rgb,p)['flags'])

    def test_off_axis_does_not_require_frontal_landmarks(self):
        rgb,_,x,y=sample()
        rgb[(x/.9)**2+(y/1.35)**2>1]=255
        self.assertFalse(light.exposed_scalp(rgb.astype('uint8'))['flags'])
        rgb[(rgb[:,:,0]<250)&(x>0)]*=.51
        self.assertIn('uneven scalp lighting',light.exposed_scalp(rgb.astype('uint8'))['flags'])

    def test_three_panel_capture_fails_as_a_unit(self):
        rgb,p,x,y=sample()
        dark=rgb.copy()
        dark[y<-.32]*=.5
        im=Image.fromarray(np.hstack([rgb,dark,rgb]).astype('uint8'))
        rows=light.inspect(im,'speech',lambda _:p)
        self.assertEqual(rows['flags'],['uneven vertical lighting'])
        self.assertEqual([len(c['flags']) for c in rows['cells']],[0,1,0])
        self.assertTrue(light.inspect(im,'speech',lambda _:[])['flags'])

    def test_only_skin_colour_uses_this_check(self):
        for f in ('concept.png','mask.png','hair/views.png','scan/face-normal.png',
                  'performance/arches-mask.png','hairmask.png','scan/face-depth.png','normal.png'):
            self.assertIsNone(light.role(f))
        for f in ('front.png','views.png','scan/face.png','scan/west.png',
                  'performance/gentle.png','performance/speech1.png','performance/laugh-oblique.png'):
            self.assertTrue(light.checkable(light.role(f)))
        self.assertEqual(light.role('scan/ears.png'),'detail')
        self.assertIn('pigment',light.prompt_for('Ear registration.','detail'))
        self.assertEqual(light.prompt_for('depth',None),'depth')


class CaptureRetry(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.d=self.root/'sources'/'newsubject'
        self.d.mkdir(parents=True)
        rgb,p,x,y=sample()
        self.good=encode(rgb)
        rgb[x<0]*=.51
        self.bad=encode(rgb)
        self.ref=self.d/'concept.png'
        self.ref.write_bytes(self.good[0])
        self.dest=self.d/'front.png'
        # No real network endpoint or credentials are reachable in this test.
        for mock in (patch.object(banana,'ROOT',self.root),
                     patch.object(banana,'secret',return_value='local-fixture'),
                     patch.object(banana.requests,'post',side_effect=AssertionError('unexpected network')),
                     patch.object(light,'landmarks',return_value=p),
                     patch('landmarks.detector_model',return_value='mock'),
                     patch.dict(os.environ,THRUM_OFFLINE='0',THRUM_SHADOW_RETRIES='1')):
            mock.start()
            self.addCleanup(mock.stop)
        worker=patch.object(banana,'request_image')
        self.request=worker.start()
        self.addCleanup(worker.stop)

    def capture(self):
        return banana.generate(self.dest,'Match the skin.',[self.ref])

    def test_reroll_returns_only_the_good_image_and_resumes(self):
        self.request.side_effect=[self.bad,self.good]
        self.assertEqual(self.capture(),self.dest)
        receipt=json.loads(self.dest.with_suffix('.json').read_text())
        self.assertEqual(receipt['sha256'],banana.sha(self.ref))
        self.assertFalse(receipt['lighting']['result']['flags'])
        self.assertEqual(len(receipt['lighting']['rejected']),1)
        first,last=[c.args for c in self.request.call_args_list]
        self.assertIn('shadow',first[1])
        self.assertIn('uneven side lighting',last[1])
        self.assertEqual(first[2],last[2])
        self.capture()
        self.assertEqual(self.request.call_count,2)

    def test_failure_does_not_install_either_file(self):
        for retries in (0,1,2):
            self.request.reset_mock()
            self.request.return_value=self.bad
            with patch.dict(os.environ,THRUM_SHADOW_RETRIES=str(retries)):
                with self.assertRaises(banana.CaptureLightError):self.capture()
            self.assertEqual(self.request.call_count,1+retries)
            self.assertFalse(self.dest.exists())
            self.assertFalse(self.dest.with_suffix('.json').exists())

    def test_offline_mode_and_spending_limit_cannot_trigger_a_retry(self):
        with patch.dict(os.environ,THRUM_OFFLINE='1'):
            with self.assertRaisesRegex(RuntimeError,'offline'):self.capture()
        self.request.assert_not_called()
        self.request.side_effect=banana.SpendLimit('pause')
        with self.assertRaises(banana.SpendLimit):self.capture()
        self.assertEqual(self.request.call_count,1)
        self.assertFalse(self.dest.exists())
