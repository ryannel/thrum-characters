"""Known rotations, missed headings and the separate two-plane camera diagram."""
from pathlib import Path
import base64
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from hashlib import sha256
from unittest.mock import patch,Mock
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from turnaround.rig import VIEWS,prompt,CARDINAL
from turnaround.check import angles,assess,circular_error,projective_pose,pose_sensitivity,angular_radius
from turnaround.verify import inspect_pixels,require_alignment
from turnaround.diagram import projected_head


class Rig(unittest.TestCase):
    def test_constant_radius_roll_and_vertical_offsets(self):
        for v in VIEWS:
            np.testing.assert_allclose(v.basis@v.basis.T,np.eye(3),atol=1.e-12)
            self.assertAlmostEqual(np.linalg.det(v.basis),1.)
            np.testing.assert_allclose(v.basis@v.direction,[0.,0.,1.],atol=1.e-12)
            a=angles(Rotation.from_matrix(v.basis))
            np.testing.assert_allclose(circular_error(a,[v.azimuth,v.elevation,0.]),0.,atol=1.e-9)
        self.assertAlmostEqual(VIEWS[8].direction[1],.5)
        self.assertAlmostEqual(VIEWS[9].direction[1],-.5)
        self.assertEqual([v.azimuth for v in CARDINAL],[0,90,180,270])

    def test_nose_left_with_camera_on_positive_x(self):
        forward=np.array([0.,0.,1.])
        self.assertAlmostEqual((VIEWS[2].basis@forward)[0],-1.)
        self.assertAlmostEqual((VIEWS[6].basis@forward)[0],1.)

    def test_unconstrained_pose_recovers_mixed_angles_without_a_target(self):
        rng=np.random.default_rng(42)
        points=rng.normal(size=(28,3))*[33,45,19]
        for az,el,roll in [(0,0,0),(45,0,0),(-29,4,0),(2,-30,-7),(0,30,0),(36,15,4)]:
            true=Rotation.from_euler('ZXY',[roll,el,-az],degrees=True)
            observed=true.apply(points)[:,:2]*[3.2,-3.2]+[300.,500.]
            fitted,error=projective_pose(points,observed)
            np.testing.assert_allclose(angles(fitted),[az,el,roll],atol=1.e-7)
            self.assertLess(error,1.e-6)

    def test_saved_guide_and_prompts_match_the_spec(self):
        folder=ROOT/'proof/71-cameras'
        data=json.loads((folder/'cameras.json').read_text())
        self.assertEqual(data['cameras'],[v.record() for v in VIEWS])
        self.assertEqual(data['guide'],sha256((folder/'guide.png').read_bytes()).hexdigest())
        self.assertEqual((folder/'prompt.txt').read_text(),prompt(guide=True))
        self.assertEqual((folder/'text-camera.txt').read_text(),prompt())
        for line in (v.instruction() for v in VIEWS):
            self.assertIn(line,prompt(guide=True))
        with self.assertRaises(ValueError):
            prompt(CARDINAL,guide=True)

    def test_map_pixels_and_click_targets_agree_in_both_planes(self):
        root=ROOT/'proof/71-cameras'
        plan=json.loads((root/'cameras.json').read_text())
        stats=require_alignment(inspect_pixels(root/'guide.png'))
        self.assertEqual(stats,json.loads((root/'diagram-audit.json').read_text())['measurements'])
        for plane,num_ticks in [('top',16),('side',6)]:
            self.assertEqual(len(stats[plane]['ticks']),num_ticks)
            for hit,mark in zip(plan['diagram'][plane],stats[plane]['cameras'],strict=True):
                self.assertEqual(hit['camera'],mark['camera'])
                np.testing.assert_allclose([hit['x']*stats['width'],hit['y']*stats['height']],mark['centre'])
        stats['side']['eyes'][0][1]+=12.
        with self.assertRaisesRegex(ValueError,'Eye references'):
            require_alignment(stats)

    def test_old_map_failed_scale_despite_correct_camera_angles(self):
        first=inspect_pixels(ROOT/'proof/71-cameras/first/guide.png')
        self.assertLess(first['maxAngularErrorDeg'],.1)
        with self.assertRaisesRegex(ValueError,'radii differ'):
            require_alignment(first)

    def test_projection_depth_and_pupil_height_agree(self):
        top,_,eyes=projected_head(False)
        side,_,profile=projected_head(True)
        # Compare the occiput and nose silhouette at the same raster scale.
        np.testing.assert_allclose(np.percentile(top[:,1],[0,100]),
                                   np.percentile(side[:,0],[0,100]),atol=.25)
        np.testing.assert_allclose(profile[:,0],eyes[:,1])
        np.testing.assert_allclose(profile[:,1],0.,atol=1.e-6)

    def test_sensitivity_reflects_residual_and_error_in_the_front_frame(self):
        rng=np.random.default_rng(16)
        p=rng.normal(size=(22,3))*[30.,47.,11.]
        R=Rotation.from_euler('y',-.7)
        xy=R.apply(p)[:,:2]*[2.,-2.]+[230,130]
        clean=pose_sensitivity(p,xy,R)
        np.testing.assert_allclose(angular_radius(R,clean),0.,atol=1.e-10)
        noise=rng.normal(size=xy.shape)
        residual=pose_sensitivity(p,xy+noise,R)
        radius=angular_radius(R,residual)
        self.assertTrue((radius>0).all())
        np.testing.assert_allclose(angular_radius(R,pose_sensitivity(p,3*(xy+noise)-100,R)),radius)
        self.assertTrue((angular_radius(R,residual,(R,residual))>radius).all())
        self.assertIsNone(pose_sensitivity(p*0.,xy,R))
        np.testing.assert_equal(angular_radius(R,None),[180.,180.,180.])

    def test_known_camera_references_are_not_falsely_blocked(self):
        for name in ('orla','arun'):
            path=ROOT/f'proof/71-cameras/{name}/reference.json'
            rows=json.loads(path.read_text())['estimates']
            for i in [1,7,8,9]:
                self.assertLess(np.max(abs(np.asarray(rows[i]['templateErrorDeg']))),7.5)


class CameraAssessment(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        self.crops=[]
        self.review={'cells':[]}
        for i,v in enumerate(VIEWS,1):
            target=[v.azimuth,v.elevation,0.]
            row=dict(name=v.name,targetDeg=target,sensitivityDeg=[0.,0.,0.])
            if i in (1,2,8,9,10):
                for key in ('detectorRelativeDeg','templateRelativeDeg','detectorAbsoluteDeg','templateAbsoluteDeg'):
                    row[key]=list(target)
            self.rows.append(row)
            field=np.full((100,100,3),255,np.uint8)
            field[10:-10,20:-20]=132
            self.crops.append(field)
            self.review['cells'].append(dict(index=i,heads=1,clipped=False,light=dict(flags=[])))

    def result(self):
        return assess(self.rows,self.crops,self.review)

    def test_profiles_are_not_claimed_measured(self):
        self.rows[7]['detectorRelativeDeg'][0]=-45.
        self.assertEqual(self.result()['blocked'],[])
        self.assertEqual(self.result()['inspect'],[3,4,5,6,7])
        self.assertEqual(self.result()['status'],'inspect')

    def test_shallow_pair_blocked_but_one_uncertain_detector_needs_review(self):
        self.rows[1]['detectorRelativeDeg'][0]=29.
        self.assertIn(2,self.result()['inspect'])
        self.assertFalse(self.result()['blocked'])
        self.rows[1]['templateRelativeDeg'][0]=34.
        self.rows[9]['detectorRelativeDeg'][1]=-17.
        self.rows[9]['templateRelativeDeg'][1]=-18.
        self.assertEqual(self.result()['blocked'],[2,10])

    def test_wrong_profile_and_light_failure(self):
        self.crops[2][48:53,75:95]=130
        self.review['cells'][4]['light']['flags']=['shadow']
        self.assertEqual(self.result()['blocked'],[3,5])

    def test_landmark_error_can_change_a_bidirectional_decision_to_inspection(self):
        self.rows[1].update(detectorRelativeDeg=[24.,0.,0.],templateRelativeDeg=[36.,0.,0.],
                            sensitivityDeg=[3.,0.,0.])
        self.rows[7].update(detectorRelativeDeg=[-45.,0.,0.],templateRelativeDeg=[-51.,0.,0.],
                            sensitivityDeg=[3.,0.,0.])
        del self.rows[8]['sensitivityDeg']
        self.rows[9]['sensitivityDeg']=[0.,-1.,0.]
        result=self.result()
        self.assertFalse(result['blocked'])
        self.assertEqual(result['inspect'],list(range(2,11)))

    def test_missing_and_reordered_cells(self):
        self.rows[8]={'name':'above','targetDeg':[0,30,0]}
        self.assertIn(9,self.result()['inspect'])
        with self.assertRaises(ValueError):
            assess(self.rows[::-1],self.crops,self.review)
        with self.assertRaises(ValueError):
            assess(self.rows,self.crops[1:],self.review)


class SphereGuide(unittest.TestCase):
    def test_markers_and_profile_directions(self):
        from turnaround.spheres import SIZE,check,render
        image=render()
        self.assertLess(max(check(image)),1)
        # A reversed profile still has its gold marker in exactly the right place.
        image.paste(image.crop((SIZE,SIZE,2*SIZE,2*SIZE)),(2*SIZE,0))
        with self.assertRaisesRegex(ValueError,'profile direction'):
            check(image)

    def test_control_only_changes_camera_paragraph(self):
        from turnaround.spheres import instruction,check
        folder=ROOT/'proof/71-cameras'
        original=(folder/'description-prompt.txt').read_text().strip()
        revised=instruction(original)
        self.assertEqual(revised,(folder/'sphere-prompt.txt').read_text().strip())
        self.assertEqual([i for i,(before,after) in enumerate(zip(
            original.split('\n\n'),revised.split('\n\n'),strict=True)) if before!=after],[2])
        with Image.open(folder/'spheres.png') as im:
            self.assertEqual(len(check(im)),10)


class GuidedTransport(unittest.TestCase):
    def test_portrait_transfer_needs_no_previous_subject_trials(self):
        study=ROOT/'proof/71-cameras'
        spec=importlib.util.spec_from_file_location('study71_trial',study/'trial.py')
        trial=importlib.util.module_from_spec(spec)
        with patch.object(sys,'path',list(sys.path)),patch.dict(sys.modules):
            spec.loader.exec_module(trial)
            with patch.object(trial,'request',return_value=None) as request:
                trial.trial('newsubject',portrait_swap=True)
                request.assert_called_once_with('newsubject',study/'portrait-swap/newsubject',
                    (study/'portrait-transfer-prompt.txt').read_text().strip(),False,
                    study/'generic/target.jpg',description_only=False)
            with tempfile.TemporaryDirectory() as work, patch.object(trial,'HERE',Path(work)):
                legacy=(study/'portrait-swap-prompt.txt').read_text()
                (trial.HERE/'portrait-swap-prompt.txt').write_text(legacy)
                trial.save(trial.HERE/'portrait-swap/first/sheet.json',{'prompt':legacy.strip()})
                self.assertEqual(trial.portrait_prompt('first'),legacy.strip())

    def test_trial_uses_sheet_reviewer_even_with_rig_review_imported(self):
        import inspect
        import review as rig_review
        spec=importlib.util.spec_from_file_location('study71_trial',ROOT/'proof/71-cameras/trial.py')
        trial=importlib.util.module_from_spec(spec)
        with patch.object(sys,'path',list(sys.path)), patch.dict(sys.modules,{'review':rig_review}):
            spec.loader.exec_module(trial)
            reviewer=trial.sheet_review()
            self.assertEqual(Path(inspect.getfile(reviewer)),ROOT/'proof/68-ten-view/review.py')
            inspect.signature(reviewer).bind('example',folder=Path('guided'),guide=Path('guide.png'))

    def test_plan_and_single_mocked_request_are_separate_from_historical_captures(self):
        source=ROOT/'proof/68-ten-view/capture.py'
        spec=importlib.util.spec_from_file_location('study68_capture',source)
        capture=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(capture)
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            d=root/'sources'/'example'
            d.mkdir(parents=True)
            front=d/'front.png'
            identity=d/'concept.png'
            guide=root/'guide.png'
            for f,color in [(identity,'white'),(front,'grey'),(guide,'navy')]:
                Image.new('RGB',(16,16),color).save(f)
            front.with_suffix('.json').write_text(json.dumps({
                'sha256':capture.sha(front),'inputs':{'concept.png':capture.sha(identity)}}))
            receipt={'inlineData':{'data':base64.b64encode(front.read_bytes()).decode()}}
            response=Mock(status_code=200)
            response.json.return_value={'candidates':[{'content':{'parts':[receipt]}}]}
            target=root/'guided'
            capture.ROOT=root
            with patch.object(capture.requests,'post',return_value=response) as post, \
                    patch.object(capture,'secret',return_value='local-test-only') as secret, \
                    patch.dict(os.environ,THRUM_OFFLINE='1'):
                plan=prompt(guide=True).strip()
                self.assertIsNone(capture.request('example',target,plan,False,guide))
                with self.assertRaisesRegex(RuntimeError,'Offline'):
                    capture.request('example',target,plan,True,guide)
                post.assert_not_called()
                secret.assert_not_called()
                with patch.dict(os.environ,THRUM_OFFLINE='0'):
                    artifact=capture.request('example',target,plan,True,guide)
                parts=post.call_args.kwargs['json']['contents'][0]['parts']
                self.assertEqual(len(parts),3)
                self.assertEqual([base64.b64decode(p['inlineData']['data']) for p in parts[:2]],
                                 [front.read_bytes(),guide.read_bytes()])
                self.assertEqual(parts[2],{'text':plan})
                record=json.loads(artifact.with_suffix('.json').read_text())
                self.assertEqual(record['inputs'],{'front.png':capture.sha(front),'guide.png':capture.sha(guide)})
                self.assertEqual(capture.request('example',target,plan,False,guide),artifact)
                guide.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'differs'):
                    capture.request('example',target,plan,True,guide)
                post.assert_called_once()
                clay=root/'target.jpg'
                Image.new('RGB',(100,40),'grey').save(clay)
                with patch.dict(os.environ,THRUM_OFFLINE='0'):
                    candidate=capture.request('example',root/'clay-camera','clay trial',True,clay)
                parts=post.call_args.kwargs['json']['contents'][0]['parts']
                self.assertEqual([p['inlineData']['mimeType'] for p in parts[:2]],['image/png','image/jpeg'])
                self.assertEqual(base64.b64decode(parts[1]['inlineData']['data']),clay.read_bytes())
                self.assertEqual(json.loads(candidate.with_suffix('.json').read_text())['inputs'],
                                 {'front.png':capture.sha(front),'target.jpg':capture.sha(clay)})
                self.assertEqual(post.call_count,2)
                written=root/'description'
                with patch.dict(os.environ,THRUM_OFFLINE='0'):
                    output=capture.request('example',written,'written identity',True,clay,description_only=True)
                    self.assertEqual(output,capture.request('example',written,'written identity',True,clay,description_only=True))
                parts=post.call_args.kwargs['json']['contents'][0]['parts']
                self.assertEqual(parts,[{'inlineData':{'mimeType':'image/jpeg',
                                 'data':base64.b64encode(clay.read_bytes()).decode()}},{'text':'written identity'}])
                self.assertEqual(json.loads(output.with_suffix('.json').read_text())['inputs'],
                                 {'target.jpg':capture.sha(clay)})
                with self.assertRaisesRegex(ValueError,'differs'):
                    capture.request('example',written,'written identity',True,clay)
                self.assertEqual(post.call_count,3)
