"""Private, one-shot capture path. All transport tests use an in-memory provider."""
import argparse
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch,Mock

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from banana import sha
from turnaround import capture,admit,fields,workflow
from clay.observations import DENSE


def encoded(size=(100,50),fmt='PNG'):
    buf = io.BytesIO()
    Image.new('RGB',size,(120,32,14)).save(buf,format=fmt)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def response(image,*,sheet=False):
    if sheet:
        payload = dict(candidates=[dict(content=dict(parts=[dict(inlineData=dict(data=image))]))])
    else:
        payload = dict(steps=[dict(type='model_output',content=[dict(type='image',data=image)])])
    return Mock(status_code=200,json=Mock(return_value=payload))


class Capture(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.folder = self.root/'atlas'
        self.portrait = self.root/'unlisted-person.png'
        Image.new('RGB',(22,31),(0,128,64)).save(self.portrait)
        # A double guard. No real network and no real credential lookup.
        self.post = stack.enter_context(patch.object(capture.requests,'post',side_effect=AssertionError))
        self.credential = stack.enter_context(patch.object(capture,'secret',return_value='mock-secret'))
        stack.enter_context(patch.dict(os.environ,THRUM_OFFLINE='0'))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def fake_sheet(self,unlit=False):
        self.post.side_effect = None
        self.post.return_value = response(encoded(),sheet=True)
        return capture.submit('sheet',self.portrait,self.folder,paid=True,unlit=unlit)

    def fake_review(self):
        sheet = self.fake_sheet()
        path = self.folder/'review.json'
        record = dict(sha256=sha(sheet),portrait=sha(self.portrait),cells=[{} for _ in DENSE],
                      poseDiagnostics=dict(cells=[dict(name=k) for k in DENSE]),
                      blocked=[],landmarks=dict(sites=[1]))
        capture.save(path,record)
        return sheet,path,record

    def test_plan_is_free_and_not_limited_to_a_cast_or_a_recipe_name(self):
        parser = argparse.ArgumentParser()
        workflow.command(parser.add_subparsers(),str)
        with patch.object(workflow,'BASE',self.root/'nothing'):
            for options,unlit in (([],False),(['--unlit','--plan'],True),(['--expanded','--plan'],False)):
                args = parser.parse_args(['depth','someone',str(self.portrait)]+options)
                with contextlib.redirect_stdout(io.StringIO()) as log:
                    workflow.execute(args,{})
                plan = json.loads(log.getvalue())
                self.assertEqual(plan['portrait'],sha(self.portrait))
                self.assertEqual(plan['requests'][0]['prompt'],capture.prompt('sheet',unlit=unlit))
                self.assertEqual(plan['requests'][1]['prompt'],capture.prompt('depth',wide='--expanded' in options))
                self.assertEqual([x['role'] for x in plan['requests']],['sheet','depth','normal'])
                self.assertTrue(plan['approvedReviewRequired'])
                self.assertFalse(plan['paid'] or plan['publication'] or plan['studioJobs'])
                self.assertFalse(workflow.BASE.exists())
        self.credential.assert_not_called()
        self.post.assert_not_called()

    def test_expanded_display_changes_only_one_request_and_cannot_replace_it(self):
        sheet,path,_ = self.fake_review()
        self.post.return_value = response(encoded())
        kwargs = dict(review=sha(path),portrait=self.portrait,paid=True,expected=sha(sheet))
        with patch.object(admit,'approved',return_value=sheet):
            file = capture.submit('depth',sheet,self.folder,wide=True,**kwargs)
            item = capture.check(file,'depth',sheet)
            self.assertTrue(item['wide'])
            self.assertEqual(item['prompt'],capture.prompt('depth',wide=True))
            self.assertNotEqual(item['prompt'],capture.prompt('depth'))
            with self.assertRaises(ValueError):
                capture.submit('depth',sheet,self.folder,**kwargs)
            with self.assertRaises(ValueError):
                capture.submit('normal',sheet,self.folder,wide=True,**kwargs)
            self.assertEqual(self.post.call_count,2)

    def test_historical_normal_control_is_separate_from_default(self):
        sheet,path,_ = self.fake_review()
        self.post.return_value = response(encoded())
        kwargs = dict(review=sha(path),portrait=self.portrait,paid=True,expected=sha(sheet))
        with patch.object(admit,'approved',return_value=sheet):
            file = capture.submit('normal',sheet,self.folder,normal_control=True,**kwargs)
            item = capture.check(file,'normal',sheet,normal_control=True)
            self.assertTrue(item['normalControl'])
            self.assertNotEqual(item['prompt'],capture.prompt('normal'))
            with self.assertRaises(ValueError):
                capture.check(file,'normal',sheet)
            with self.assertRaises(ValueError):
                capture.submit('normal',sheet,self.folder,**kwargs)
            with self.assertRaises(ValueError):
                capture.submit('depth',sheet,self.folder,normal_control=True,**kwargs)
            self.assertEqual(self.post.call_count,2)

    def test_offline_never_attempts_transport(self):
        with patch.dict(os.environ,THRUM_OFFLINE='1'),self.assertRaises(RuntimeError):
            capture.submit('sheet',self.portrait,self.folder,paid=True)
        self.credential.assert_not_called()
        self.post.assert_not_called()
        self.assertFalse(self.folder.exists())

    def test_existing_meter_labels_stay_local_and_must_match_the_portrait(self):
        from turnaround import conditioning
        mask = self.root/'mask.png'
        Image.new('RGB',(22,31),(255,0,0)).save(mask)
        stamp = dict(sha256=sha(mask),inputs={self.portrait.name:sha(self.portrait)})
        capture.save(mask.with_suffix('.json'),stamp)
        rgb = np.array(Image.open(self.portrait))
        p = np.full((478,2),1.23456789)
        with patch.object(conditioning,'frontal',return_value=(rgb,p)), \
                patch.object(conditioning,'balance',return_value=(rgb,dict(applied=True,final={'flags':[]}))) as fn:
            copy = conditioning.conditioned(self.portrait,self.folder,create=True,meter_mask=mask)
            np.testing.assert_array_equal(fn.call_args.args[1],p.round(4))
            self.assertEqual(copy,conditioning.conditioned(self.portrait,self.folder,meter_mask=mask))
            self.assertEqual(capture.read(copy.with_suffix('.json'))['inputs']['mask.png'],sha(mask))
            with self.assertRaises(ValueError):
                conditioning.conditioned(self.portrait,self.folder)
            capture.save(mask.with_suffix('.json'),dict(stamp,inputs={'guide.png':sha(mask)}))
            with self.assertRaisesRegex(ValueError,'conditioning'):
                conditioning.conditioned(self.portrait,self.folder,meter_mask=mask)
        self.post.assert_not_called()
        self.credential.assert_not_called()

    def test_labelled_unlit_fallback_needs_a_prior_blocked_review(self):
        parser = argparse.ArgumentParser()
        workflow.command(parser.add_subparsers(),str)
        spec = ['depth','someone',str(self.portrait),'--meter-mask',str(self.portrait),'--unlit']
        with patch.object(workflow,'BASE',self.root/'database'):
            with self.assertRaisesRegex(ValueError,'one sheet'):
                workflow.execute(parser.parse_args(spec+['--sheet']),{})
            with self.assertRaisesRegex(ValueError,'offline'):
                workflow.execute(parser.parse_args(spec+['--maps','hash','--evidence']),{})
            with self.assertRaisesRegex(ValueError,'offline'):
                workflow.execute(parser.parse_args(spec+['--sheet','--balance']),{})
            with self.assertRaisesRegex(ValueError,'offline'):
                workflow.execute(parser.parse_args(spec+['--maps','hash','--visibility']),{})
            with self.assertRaisesRegex(ValueError,'offline'):
                workflow.execute(parser.parse_args(spec+['--sheet','--relief']),{})
        self.post.assert_not_called()

    def test_joint_is_a_private_offline_comparison(self):
        parser = argparse.ArgumentParser()
        workflow.command(parser.add_subparsers(),str)
        spec = ['depth','someone',str(self.portrait),'--joint']
        with patch.object(workflow,'BASE',self.root/'database'):
            for stage in (['--sheet'],['--maps','digest'],['--check-rays'],[]):
                with self.assertRaisesRegex(ValueError,'joint only with --offline'):
                    workflow.execute(parser.parse_args(spec+stage),{})
            self.assertFalse(workflow.BASE.exists())
            opts = parser.parse_args(spec+['--offline','--evidence','--balance'])
            self.assertTrue(opts.offline and opts.evidence and opts.joint and opts.balance)
        self.post.assert_not_called()
        self.credential.assert_not_called()

    def test_ray_check_is_exclusive_with_requests_and_does_not_fit(self):
        parser = argparse.ArgumentParser()
        workflow.command(parser.add_subparsers(),str)
        spec = ['depth','someone',str(self.portrait),'--check-rays']
        for stage in (['--sheet'],['--maps','digest'],['--offline']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                parser.parse_args(spec+stage)
        with patch.object(workflow,'BASE',self.root/'database'):
            with self.assertRaisesRegex(ValueError,'offline'):
                workflow.execute(parser.parse_args(spec+['--relief']),{})
            with self.assertRaises(FileNotFoundError):
                workflow.execute(parser.parse_args(spec),{})
            self.assertFalse(workflow.BASE.exists())
        self.post.assert_not_called()
        self.credential.assert_not_called()

    def test_one_input_only_cached_prompt_and_digest(self):
        sheet = self.fake_sheet(unlit=True)
        sent = self.post.call_args.kwargs
        parts = sent['json']['contents'][0]['parts']
        self.assertEqual(len(parts),2)
        self.assertEqual(base64.b64decode(parts[0]['inlineData']['data']),self.portrait.read_bytes())
        self.assertEqual(parts[1]['text'],(ROOT/'templates/head-unlit.txt').read_text().strip())
        self.assertFalse(sent['allow_redirects'])
        self.assertEqual(self.fake_sheet(unlit=True),sheet)
        with self.assertRaises(ValueError):
            self.fake_sheet()
        self.post.assert_called_once()
        file = sheet.with_suffix('.json')
        receipt = capture.read(file)
        receipt['inputs']['guide.png'] = 'extra'
        capture.save(file,receipt)
        with self.assertRaises(ValueError):
            capture.check(sheet,'sheet',self.portrait)
        with self.assertRaises(ValueError):
            capture.submit('sheet',self.portrait,self.folder,paid=True,expected='different')
        self.post.assert_called_once()

    def test_ambiguous_request_cannot_be_resent_and_diagnostics_do_not_leak_secrets(self):
        self.post.side_effect = TimeoutError('mock-secret')
        with self.assertRaisesRegex(RuntimeError,'TimeoutError') as failed:
            capture.submit('sheet',self.portrait,self.folder,paid=True)
        self.assertNotIn('mock-secret',str(failed.exception))
        self.assertEqual(capture.read(self.folder/'sheet-outcome.json')['status'],'failed')
        for file in self.folder.glob('*.json'):
            self.assertNotIn('mock-secret',file.read_text())
        with self.assertRaises(FileExistsError):
            capture.submit('sheet',self.portrait,self.folder,paid=True)
        self.post.assert_called_once()

    def test_maps_require_a_current_unblocked_review_and_repeat_meter(self):
        sheet,path,record = self.fake_review()
        with patch.object(admit,'audit_pixels',return_value={'flags':{}}) as meter:
            self.assertEqual(admit.approved(self.folder,self.portrait,sha(path)),sheet)
            meter.assert_called_once()
            for changes in (dict(blocked=['shadow']),dict(portrait='stale'),dict(cells=[{}]),
                            dict(poseDiagnostics={}),dict(landmarks={}),dict(sha256='other')):
                capture.save(path,{**record,**changes})
                with self.assertRaises(ValueError):
                    capture.submit('depth',sheet,self.folder,paid=True,expected=sha(sheet),
                                   review=sha(path),portrait=self.portrait)
            capture.save(path,record)
            with self.assertRaises(ValueError):
                admit.approved(self.folder,self.portrait,'older-digest')
            meter.return_value = dict(flags={1:['new lighting flag']})
            with self.assertRaises(ValueError):
                admit.approved(self.folder,self.portrait,sha(path))
            meter.return_value = dict(flags={})
            (self.folder/'geometry-only.json').write_text('{}')
            for legacy in (False,True):
                with self.assertRaises(ValueError):
                    admit.approved(self.folder,self.portrait,sha(path),legacy=legacy)
        self.post.assert_called_once()

    def test_map_receipts_dimensions_and_review(self):
        sheet,path,record = self.fake_review()
        with patch.object(admit,'audit_pixels',return_value={'flags':{}}):
            params = dict(paid=True,expected=sha(sheet),review=sha(path),portrait=self.portrait)
            self.post.return_value = response(encoded())
            result = capture.submit('depth',sheet,self.folder,**params)
            sent = self.post.call_args.kwargs['json']
            self.assertFalse(sent['store'])
            self.assertEqual([p['type'] for p in sent['input']],['image','text'])
            self.assertEqual(base64.b64decode(sent['input'][0]['data']),sheet.read_bytes())
            self.assertEqual(capture.check(result,'depth',sheet)['approvedReview'],sha(path))
            capture.save(path,dict(record,extra=True))
            params['review'] = sha(path)
            with self.assertRaises(ValueError):
                capture.submit('depth',sheet,self.folder,**params)
            self.post.return_value = response(encoded((99,50)))
            with self.assertRaises(RuntimeError):
                capture.submit('normal',sheet,self.folder,**params)
            self.assertFalse((self.folder/'normal.png').exists())
            self.assertEqual(capture.read(self.folder/'normal-outcome.json')['status'],'failed')
            self.assertEqual(self.post.call_count,3)


class Maps(unittest.TestCase):
    def test_numeric_evidence_preserves_the_original_support_and_sign(self):
        from depth.camera import Camera
        from depth.rays import View
        from depth.evaluate import evaluate
        from turnaround import diagnostic as d
        z = np.full((2,4), 20., dtype='f')
        domain = np.ones_like(z, bool)
        domain[0,0] = False
        valid = domain.copy()
        valid[0,1] = False
        view = View('front', Camera(np.eye(3), 2., np.array([4.,2.,0.])), z, valid)
        hits = np.zeros_like(z, 'i')
        hits[0,2] = -1
        rendered = z.copy()
        rendered[1] += [-3., 0., 3., 4.]
        result, values = evaluate(view, hits, rendered, 1., bands=[('local', .25, 1.), ('fine', .125, 1.)])
        self.assertEqual(result['depth']['missing'], 1)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'front.npz'
            entry = d.archive(path, view, domain, hits, rendered, values)
            self.assertEqual(entry['sha256'], sha(path))
            with np.load(path, allow_pickle=False) as rec:
                np.testing.assert_array_equal(np.isfinite(rec['sourceMm']), valid)
                np.testing.assert_array_equal(np.isfinite(rec['renderedMm']), hits>=0)
                np.testing.assert_array_equal(rec['signedMm'], rec['renderedMm']-rec['sourceMm'])
                np.testing.assert_array_equal(rec['domain'], domain)
                np.testing.assert_array_equal(rec['localMm'], values['local'])
                np.testing.assert_array_equal(rec['fineMm'], values['fine'])
                np.testing.assert_array_equal(rec['offset'], view.camera.offset)
            with self.assertRaises(ValueError):
                d.archive(path, view, ~domain, hits, rendered, values)
        colours = d.deviation(values['depth'],domain,valid,1.)
        np.testing.assert_array_equal(colours[0], [d.BG, d.UNAVAILABLE, d.HOLE, d.PAPER])
        np.testing.assert_array_equal(colours[1], [d.FAR, d.PAPER, d.NEAR, d.NEAR])

    def test_restricted_or_changed_colour_never_becomes_a_preview(self):
        from turnaround.diagnostic import Evidence
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            f = path/'sheet.png'
            Image.new('RGB',(32,32),(128,90,30)).save(f)
            rec = path/'review.json'
            capture.save(rec,dict(sha256=sha(f),cells=[
                dict(heads=1,crop=[0,0,10,10],light={'flags':[]}) for _ in DENSE]))
            reg = dict(review=sha(rec),inputs={'sheet':sha(f),'front':sha(f)},views={})
            evidence = Evidence(path/'out',path,f,reg)
            self.assertEqual(tuple(evidence.boxes),tuple(DENSE))
            with self.assertRaises(ValueError):
                Evidence(path/'out',path,f,dict(reg,outlineOnly=True))
            with self.assertRaises(ValueError):
                Evidence(path/'out',path,f,dict(reg,review='changed'))
            (path/'geometry-only.json').write_text('{}')
            with self.assertRaises(ValueError):
                Evidence(path/'out',path,f,reg)
            self.assertFalse((path/'out').exists())

    def test_close_measurement_needs_exact_identity_grid_and_receipts(self):
        from turnaround.inputs import close_up
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            front = path/'front.png'
            other = path/'other.png'
            Image.new('RGB',(84,80),(120,0,0)).save(front)
            Image.new('RGB',(84,80),(121,0,0)).save(other)
            for kind in ('normal','depth','mask'):
                file = path/(kind+'.png')
                Image.new('RGB',(84,80),(128,128,255)).save(file)
                capture.save(file.with_suffix('.json'),dict(sha256=sha(file),inputs={front.name:sha(front)}))
            capture.save(path/'front.points.json',dict(sha256=sha(front),points=[[42.,40.]]*478))
            fields,hashes = close_up(front,path)
            self.assertEqual(set(hashes),{'normal','depth','mask'})
            self.assertEqual(fields['front_depth'].shape,(20,21,3))
            with self.assertRaisesRegex(ValueError,'chosen portrait'):
                close_up(other,path)
            capture.save(path/'depth.json',dict(sha256=sha(path/'depth.png'),inputs={front.name:sha(other)}))
            with self.assertRaisesRegex(ValueError,'conditioning'):
                close_up(front,path)
            Image.new('RGB',(83,80)).save(path/'depth.png')
            with self.assertRaisesRegex(ValueError,'Unregistered'):
                close_up(front,path)

    def test_equal_rims_can_conceal_an_interior_translation(self):
        rng = np.random.default_rng(2023)
        mask = np.zeros((300,400),bool)
        mask[10:-10,10:-10] = True
        a = cv2.GaussianBlur(rng.uniform(0,255,mask.shape).astype('f'),(0,0),1.2)
        b = np.roll(a,(3,-4),axis=(0,1))
        self.assertEqual(fields.rim(mask,mask)['iou'],1.)
        offsets = fields.correspond(fields.contrast(a),fields.contrast(b),mask,150.)
        self.assertGreater(offsets['resolved']['n'],20)
        self.assertEqual(offsets['resolved']['median'],5.)
        self.assertTrue(all(r[2:4]==[-4,3] for r in offsets['tiles'] if r[-1]))
        flat = fields.correspond(a,b*0,mask,150.)
        self.assertGreater(flat['unresolved'],20)
        self.assertEqual(flat['resolved']['n'],0)
        self.assertIsNone(flat['resolved']['median'])

    def test_omissions_and_partial_blocks_do_not_gain_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root)/'test.npz'
            a = np.ones((8,11),bool)
            b = a.copy()
            a[1,2] = b[4,6] = False
            np.savez(file,valid=a,normalValid=b)
            report = dict(views={'test':dict(pack=sha(file))})
            np.testing.assert_array_equal(fields.packed_support(file.parent,'test',(2,3),report),
                                          [[False,True,False],[True,False,False]])
            with self.assertRaises(ValueError):
                fields.packed_support(file.parent,'test',(3,3),report)
            np.savez(file,valid=b,normalValid=b)
            with self.assertRaisesRegex(ValueError,'Different native support'):
                fields.packed_support(file.parent,'test',(2,3),report)


if __name__=='__main__':
    unittest.main()
