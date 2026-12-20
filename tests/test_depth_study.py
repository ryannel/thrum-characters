"""Compact evidence regressions. These never open private captures or rebuild a character."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/'proof/78-depth'
MAIN = ('front','left','rear','right')

sys.path.insert(0,str(ROOT/'pipeline'))
from depth.camera import Camera
from depth.rays import View


class RangeIntervals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('ray_bounds',STUDY/'ray_bounds.py')
        cls.rb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.rb)

    def view(self,key,z,*,R=None,scale=1.,valid=None):
        camera = Camera(np.eye(3) if R is None else R,scale,[12,12,0])
        values = np.broadcast_to(np.float32(z),(25,25))
        return View(key,camera,values,np.ones_like(values,bool) if valid is None else valid)

    def test_rays_allow_both_limits_and_behind_is_uninformative(self):
        source = self.view('a',4.)
        for value,gap in [(4, -2.),(7,-5.),(2,0.),(1,1.)]:
            target = self.view('b',value)
            result = self.rb.bound(source,target,1.,rows=7)
            self.assertEqual(result[12,12],gap)
            self.assertEqual(self.rb.witness(source,target,1.,12,12)['gapMm'],gap)
            self.assertFalse(np.isfinite(result[0,12]))
        with self.assertRaises(ValueError):
            self.rb.bound(source,target,0.)

    def test_rotated_interval_and_missing_neighbour(self):
        turn = np.array([[0,0,1.],[0,1,0],[-1.,0,0]])
        source = self.view('a',0.)
        z = np.zeros_like(source.z)
        blank = self.view('b',z.copy(),R=turn,scale=4.)
        self.assertEqual(self.rb.bound(source,blank,1.)[12,7],4.)
        # Source ray (7,12) has a Z interval [-1,1]. Its projection
        # runs from (8,12) to (16,12) at a constant 5 world units.
        z[12,16] = 4.
        target = self.view('b',z,R=turn,scale=4.)
        self.assertEqual(self.rb.bound(source,target,1.)[12,7],0.)
        card = self.rb.witness(source,target,1.,7,12)
        np.testing.assert_array_equal(card['endpoints'],[[8,12,5],[16,12,5]])
        self.assertEqual(card['peakPixel'],[16,12])
        valid = target.valid.copy()
        valid[12,16] = False
        cropped = self.view('b',z,R=turn,scale=4.,valid=valid)
        self.assertTrue(np.isnan(self.rb.bound(source,cropped,1.)[12,7]))
        self.assertTrue(np.isnan(self.rb.bound(source,self.view('c',1,R=turn,scale=40),1.)).all())

    def test_attribute_all_challenges_including_raster_exceptions(self):
        a = self.view('a',4)
        b = self.view('b',0)
        gap = self.rb.bound(a,b,1.)
        n = int((gap>0).sum())
        self.assertGreater(n,0)
        for k,(az,bz) in enumerate([(np.nan,0),(0,0),(4,np.nan),(4,4),(4,0)],1):
            codes = self.rb.allocate(a,b,1.,gap,np.full(a.z.shape,az),np.full(b.z.shape,bz))
            counts = self.rb.counts(codes)
            self.assertEqual(counts[self.rb.OUTCOMES[k-1]],n)
            self.assertEqual(sum(counts.values()),n)


def read(file):
    return json.loads((STUDY/file).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(source,stage):
    value, = [r for r in source['sections'][stage] if r['below']==19 and r['halfChord']==21]
    return value['width']


class DepthEvidence(unittest.TestCase):
    def test_strip_calibration_and_frame_dependence(self):
        scale = read('control/scale.json')
        self.assertEqual(scale['solver'],digest(ROOT/'pipeline/depth/epipolar.py'))
        self.assertEqual(set(scale['cases']),{'solid','head','body'})
        for case in scale['cases'].values():
            residual = {k:v['error']['median']*case['rate'] for k,v in case['results'].items()}
            for key in ('perpendicular','tilted'):
                self.assertLess(residual[key],1.)
                self.assertLess(residual[key],residual['mislabelled'])
                self.assertLess(residual[key],residual['wrong'])
        sample = read('arun/saved-outline-test.json')
        self.assertEqual(sample['calculator'],digest(ROOT/'pipeline/depth/visual_hull.py'))
        def failures(bottom):
            reports = [r['groups'][bottom]['all']['levels'][1] for r in sample['views'].values()]
            self.assertTrue(all(g['margin']==sample['tolerance'] for g in reports))
            return sum(g['failed'] for g in reports)
        self.assertEqual(failures('frame'),1719136)
        self.assertEqual(failures('open'),0)

    def test_thin_triangle_coverage_matches_independent_detector_squares(self):
        # Load the scientific helper without putting the study on the import path.
        from unittest.mock import patch
        from types import SimpleNamespace
        spec = importlib.util.spec_from_file_location('study_cell_edges',STUDY/'subpixel.py')
        helper = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{'common':SimpleNamespace(np=np)}):
            spec.loader.exec_module(helper)
        y,x = np.mgrid[:14,:16]
        points = np.stack((x,y),axis=-1)
        triangles = [[[1.25,2.1],[12.25,8.05],[12.24,8.1]],
                     [[1.5,2.5],[1.5,9.5],[12.5,9.5]],
                     [[4.25,4.2],[4.3,4.22],[4.27,4.23]],
                     [[10.5,1.5],[5.5,6.5],[11.5,10.5]]]
        for raw in triangles:
            p = np.array(raw)
            e = p-np.roll(p,1,axis=0)
            axes = np.vstack((np.eye(2),np.column_stack((-e[:,1],e[:,0]))))
            # The support radius of the square is half the axis 1-norm.
            def overlap(radius):
                projected = points@axes.T
                distance = radius*np.abs(axes).sum(1)
                return (((p@axes.T).min(0)<=projected+distance)&
                        ((p@axes.T).max(0)>=projected-distance)).all(axis=-1)
            result = helper.coverage(p,np.array([[0,1,2]]),overlap(0.))
            np.testing.assert_array_equal(result,overlap(.5))
            self.assertGreater(result.sum(),overlap(0.).sum())

    def test_all_known_cells_have_a_measured_position_after_edge_crossings(self):
        current = read('control/cells.json')
        self.assertEqual(current['centreOnly'],digest(STUDY/'control/cells-centres.json'))
        self.assertEqual(current['projection'],digest(STUDY/'subpixel.py'))
        earlier = read('control/cells-centres.json')
        valid = recovered = 0
        for key,case in current['cases'].items():
            self.assertEqual(case['goal'],earlier['cases'][key]['goal'])
            for view,record in case['cameras'].items():
                for mode in ('main','ring','all'):
                    for search in ('sampling','free','bounded'):
                        probe = record[search+'-'+mode]
                        self.assertEqual(probe['hit'],record['sampling-all']['hit'])
                        self.assertEqual(probe['impossible']+probe['unresolved']+probe['omitted'],0)
                valid += record['bounded-all']['hit']
                recovered += earlier['cases'][key]['cameras'][view]['bounded-all']['validRejected']
        self.assertEqual(valid,2794772)
        self.assertEqual(recovered,len(read('control/subpixel.json')['samples']))
        self.assertEqual(recovered,2)

    def test_silhouette_witnesses_and_range_trial_keep_original_denominators(self):
        total = np.zeros(5,dtype=np.int64)
        for person in ('orla','arun'):
            for kind in ('saved','direct'):
                prefix = f'{person}/{kind}'
                cells = read(prefix+'-cells.json')
                self.assertEqual(cells['program'],digest(STUDY/'cells.py'))
                for file,expected in cells['code'].items():
                    self.assertEqual(digest(ROOT/'pipeline/depth'/file),expected)
                model = 'ten-checked' if kind=='saved' else 'direct-checked'
                baseline = read(f'{person}/scores/{kind}/{model}.json')
                test = read(f'{person}/conflicts/{kind}-scores.json')
                self.assertEqual(test['program'],digest(STUDY/'confidence_eval.py'))
                self.assertEqual(test['baseline'],baseline['glb'])
                self.assertFalse(test['published'] or test['acceptance']['complete'])
                fit = read(f'{person}/conflicts/{kind}.json')
                self.assertEqual(fit['code'],digest(STUDY/'confidence_fit.py'))
                self.assertEqual(fit['sweep']['glb'],test['glb'])
                self.assertTrue(fit['sweep']['passed'])
                for k,ray in cells['views'].items():
                    key = ray['key']
                    a,b = baseline['views'][key],test['views'][key]
                    counts = ray['groups']['all']
                    self.assertEqual(counts['boundedUnknown']+counts['uncertainFree'],0)
                    self.assertEqual(counts['silhouetteAlone']+counts['rangeOnly']+
                                     counts['boundedWitness'],ray['valid'])
                    self.assertEqual(counts['rangeOnly'],fit['changes'][key]['dropped'])
                    self.assertEqual(ray['valid']+a['sourceMissing'],ray['interior'])
                    for field in ('depth','local','fine'):
                        self.assertEqual(a[field]['valid'],ray['valid'])
                        self.assertEqual(b[field]['valid'],ray['valid'])
                        self.assertEqual(a[field]['tolerance'],b[field]['tolerance'])
                    c = test['joint'][k]['groups']
                    self.assertEqual(c['outlineConflict']['joint']+c['measuredConflict']['joint'],0)
                    delta = test['changes'][key]
                    self.assertEqual(delta['lost']-delta['gained'],b['depth']['missing']-a['depth']['missing'])
                    total += [ray['valid'],counts['rangeOnly'],counts['silhouetteAlone'],delta['lost'],delta['gained']]
                if kind=='saved':
                    tips = [cells['views'][v]['regions']['tip'] for v in ('left','right')]
                    self.assertTrue(all(x['all']['silhouetteAlone']==0 for x in tips))
                    main,ring,all_views = [sum(x[g]['rangeOnly'] for x in tips) for g in ('main','ring','all')]
                    self.assertLess(main,ring)
                    self.assertEqual(ring,all_views)
                    self.assertEqual(all_views,{'orla':25781,'arun':13945}[person])
        self.assertEqual(total.tolist(),[120716733,15233304,4407623,48647,22760])

    def test_interval_conflicts_on_real_rays_have_no_joint_fit(self):
        calibrated = read('frozen.json')['design']['sources']
        for person in ('orla','arun'):
            for kind in ('saved','direct'):
                data = read(f'{person}/{kind}-bounds.json')
                self.assertEqual(data['calibration'],calibrated[person][kind]['calibration'])
                self.assertEqual(data['evidence'],calibrated[person][kind]['native'])
                limit = data['toleranceMm']
                for source,pairs in data['pairs'].items():
                    for peer,trial in pairs.items():
                        counts = trial['all']
                        self.assertEqual(counts['tested']+counts['unknown'],counts['valid'])
                        for summary in counts['models'].values():
                            self.assertEqual(sum(summary.values()),counts['challenged'])
                            self.assertEqual(summary['bothFit'],0)
                        a = Camera(**data['cameras'][source])
                        b = Camera(**data['cameras'][peer])
                        for f,p in trial['witness'].items():
                            x,y = p['pixel']
                            ends = np.array([[x,y,p['z']+k*limit] for k in (-1,1)])
                            pair = b.project(a.unproject(ends))
                            np.testing.assert_allclose(pair,p['endpoints'],rtol=0.,atol=1.e-9)
                            rect = np.array(p['peerRectInclusive']).reshape(2,2)
                            self.assertTrue((np.floor(pair[:,:2])>=rect[0]).all())
                            self.assertTrue((np.ceil(pair[:,:2])<=rect[1]).all())
                            gap = pair[:,2].min()-p['peakZ']-limit
                            self.assertGreater(gap,0.)
                            self.assertAlmostEqual(gap,trial['regions'][f]['minMm'])
                if kind=='saved':
                    for side in ('left','right'):
                        for front in ('atlasFront','front'):
                            tip = data['pairs'][side][front]['regions']['tip']
                            self.assertEqual(tip['challenged'],tip['valid'])

    def test_order_certificate_uses_no_profile_scale_or_offset(self):
        for person in ('orla','arun'):
            for kind in ('saved','direct'):
                card = read(f'{person}/{kind}-order.json')
                for tests in card['profiles'].values():
                    self.assertEqual(tests['main']['regions']['tip']['conflicts'],0)
                    for name,run in tests.items():
                        if name=='ring':
                            self.assertGreater(run['regions']['tip']['conflicts'],0)
                        T = card['toleranceMm']
                        M = np.array(run['transform'])
                        for sample in [run['all'],*run['regions'].values()]:
                            if not sample['conflicts']:
                                continue
                            w = sample['witness']
                            self.assertLessEqual(w['maximumCode'],w['profileCode'])
                            lower = w['inProfile'][2]-T*abs(M[2,2])-T
                            upper = w['profileCeilingMm']+T
                            self.assertGreater(lower,upper)
                            self.assertAlmostEqual(lower-upper,w['marginMm'])
                            self.assertIn(w['limitingPeer'],run['peers'])
        control = read('control/order.json')
        for k,r in control.items():
            self.assertGreater(r['all']['tested'],0)
            self.assertEqual(r['all']['conflicts']>0,k.endswith('reversed'))

    def test_original_failure_and_response_survive_export(self):
        old = read('orla/legacy-trace.json')
        self.assertEqual(old['spanMm'],62.5)
        self.assertEqual(old['originalGlb'],old['sha256'])
        stages = ['portrait native','turnaround native','landmarks','margin cage','GLB']
        for key,width in zip(stages,[19.4,18.2,23.2,23.,23.2],strict=True):
            self.assertAlmostEqual(measure(old,key),width)
        self.assertAlmostEqual(measure(read('orla/disabled-trace.json'),'margin cage'),22.4)
        updated = read('orla/fits/ten.json')
        self.assertLess(measure(updated,'landmark ranges'),measure(updated,'camera scaffold'))
        self.assertLess(measure(updated,'GLB'),measure(old,'GLB'))
        self.assertEqual(measure(updated,'GLB'),measure(updated,'export input'))
        self.assertEqual(measure(updated,'GLB'),measure(read('orla/fits/ten-checked.json'),'GLB'))

    def test_same_recipe_and_locked_scores_for_both_people(self):
        calibration = json.loads((ROOT/'templates/depth-precision.json').read_text())
        self.assertEqual(digest(STUDY/'tolerances.json'),calibration['sha256'])
        design = read('frozen.json')['design']
        self.assertEqual(design['tolerances'],calibration['sha256'])
        for name in ('orla','arun'):
            for method in ('four','ten','direct','directFour'):
                fit = read(f'{name}/fits/{method}.json')
                self.assertEqual(fit['design'],digest(STUDY/'frozen.json'))
                self.assertEqual(fit['fit']['recipe'],design['recipe'])
            for kind,method in [('saved','ten'),('direct','direct')]:
                reference = design['sources'][name][kind]
                card = read(f'{name}/scores/{kind}/{method}-checked.json')
                self.assertEqual(card['limits'],calibration['limits'])
                self.assertEqual(card['calibration'],reference['calibration'])
                self.assertEqual(card['evidence'],reference['native'])
                self.assertFalse(card['acceptance']['complete'])
                self.assertFalse(card['published'])
                self.assertEqual(len(card['acceptance']['required']),4)
                for key in card['acceptance']['required']:
                    d = card['views'][key]['depth']
                    self.assertEqual(d['within'],d['agreeing']/d['valid'])
                    self.assertEqual(d['covered']+d['missing'],d['valid'])

    def test_signed_changes_need_depth(self):
        for name in ('orla','arun'):
            data = {k:read(f'{name}/intervention/{k}.json')
                    for k in ('legacy','disabled','off','four','ten')}
            for key in ('disabled','off'):
                self.assertEqual(data[key]['base'],data[key]['edited'])
            for key in ('four','ten'):
                self.assertNotEqual(data[key]['base'],data[key]['edited'])
                for view in ('front','atlasFront'):
                    for patch in ('raised','recessed'):
                        a = data[key][view][patch]
                        self.assertGreater(a['sourceCoreMm']*a['outputCoreMm'],0)
                        self.assertGreater(a['coefficient'],data['legacy'][view][patch]['coefficient'])

    def test_depth_edits_reach_each_variant_and_remain_separate_from_inputs(self):
        frozen = read('frozen.json')['design']['sources']
        validated = set(read('checks/validated-exports.json').values())
        for person in ('orla','arun'):
            folder = STUDY/person/'intervention'
            trials = sorted(folder.glob('*-variants.json'))
            expected = {p.stem for p in (STUDY/person/'fits').glob('*-checked.json')}
            self.assertEqual({p.name.removesuffix('-variants.json')+'-checked' for p in trials},expected)
            for path in trials:
                data = json.loads(path.read_text())
                original = frozen[person][data['source']]
                self.assertEqual(data['native'],original['native'])
                self.assertEqual(data['calibration'],original['calibration'])
                for stage in ('raw','checked'):
                    entry = data[stage]
                    self.assertIn(entry['base'],validated)
                    self.assertIn(entry['edited'],validated)
                    off = data['method'] in ('off','directOff')
                    self.assertEqual(entry['base']==entry['edited'],off)
                    for k in ('raised','recessed'):
                        obs = entry['front'][k]
                        self.assertEqual(obs['coefficient']==0,off)
                        if not off:
                            self.assertGreater(obs['sourceCoreMm']*obs['outputCoreMm'],0)
            for kind in ('saved','direct'):
                data = read(f'{person}/intervention/{kind}-extra.json')
                self.assertEqual(data['native'],frozen[person][kind]['native'])
                case = data['versions']
                def gain(method):
                    return case[method]['front']['recessed']['coefficient']
                self.assertGreater(gain('visibility'),gain('checked'))
                self.assertLess(gain('chords'),gain('checked'))

    def test_narrower_section_can_project_too_far_in_both_profiles(self):
        study = read('orla/saved-outlines.json')
        side = study['methods']
        self.assertEqual(study['calibration'],read('frozen.json')['design']['sources']['orla']['saved']['calibration'])
        for key in ('left','right'):
            def excess(method):
                view = side[method]['views'][key]
                p = view['profile']
                site = p['line19']
                self.assertEqual(site['deltaPixels'],p['deltaPixels'][site['row']-p['originRow']])
                self.assertEqual(p['pixelsPerMm'],study['cameras'][key]['scale'])
                self.assertAlmostEqual(site['deltaPixels']/p['pixelsPerMm'],site['forwardMm'])
                self.assertEqual(view['source'],side['legacy']['views'][key]['source'])
                return site['forwardMm']
            self.assertGreater(excess('ten-checked'),excess('legacy'))
            self.assertGreater(excess('legacy'),excess('off-checked'))

    def test_aggregate_can_accept_worse_depth_and_face_normals(self):
        step = read('orla/legacy-trace.json')['stages']['profileSearch']
        old, = [r for r in step['trials'] if r['gain']==0]
        selected, = [r for r in step['trials'] if r['gain']==step['selected']]
        self.assertLess(selected['score'],old['score'])
        for key in ('relativeDepthMm','faceDeg'):
            self.assertGreater(selected['loss'][key],old['loss'][key])
        self.assertLess(selected['loss']['profileMm'],old['loss']['profileMm'])

    def test_rejected_plates_never_condition_new_maps(self):
        cases = read('attempts.json')['attempts']['78-depth']
        covered = {v['result']['source'] for v in cases if v['role']!='sheet'}
        locked = read('arun/packed.json')
        self.assertTrue(locked['outlineOnly'])
        self.assertNotIn(locked['inputs']['sheet'],covered)
        for label in ('orbit','metered','flat'):
            status = read(f'arun/{label}-colour.json')
            self.assertTrue(status['blocked'])
            self.assertNotIn(status['sha256'],covered)
        self.assertTrue(all(len(item['submission']['inputs'])==1 for item in cases))

    def test_clean_export_and_failure_with_an_invisible_tail(self):
        for tag in ('head','hm-head','bounded','transfer/head'):
            s = read('control/'+tag+'.json')
            self.assertEqual(s.get('unchanged',s.get('correctInputMaxMotion')),0)
            for view in (*MAIN,'held'):
                depth = s['exported'][view]['depth']
                self.assertEqual(depth['valid'],depth['agreeing'])
                self.assertLessEqual(depth['worstObserved'],depth['tolerance'])
        self.assertTrue(read('control/bias.json')['stages']['continued']['allRays'])
        bad = read('control/head.json')['singleBadView']['conflict']['depth']
        self.assertFalse(bad['passed'])
        self.assertEqual(bad['p95'],0.)
        self.assertEqual(bad['far']['largest'],99)

    def test_fixed_photo_prior_can_block_a_representable_clean_solution(self):
        fixed = read('control/reserve-fixed.json')
        for label in ('fixed','moving','coverage'):
            r = read(f'control/reserve-{label}.json')
            self.assertEqual(r['precision'],digest(STUDY/'control/free-precision.json'))
            self.assertEqual(r['policy'],digest(STUDY/'reserve-design.json'))
            self.assertEqual(r['start'],fixed['start'])
            self.assertEqual(r['normals'],fixed['normals'])
            self.assertEqual(r['unchanged'],0.)
            self.assertFalse(any(r['coverage'][-1]['lost'].values()))
            for key in (*MAIN,'held'):
                start = r['start'][key]['depth']
                after = r['exported'][key]['depth']
                self.assertEqual(after['valid'],start['valid'])
                self.assertEqual(after['tolerance'],start['tolerance'])
                self.assertLess(start['agreeing'],start['valid'])
                self.assertEqual(after['agreeing']==after['valid'],label!='fixed')

    def test_coverage_correction_does_not_change_the_source_or_erase_failed_views(self):
        provenance = read('frozen.json')['design']['sources']
        for person in ('orla','arun'):
            for kind in ('saved','direct'):
                f = read(f'{person}/reserve/{kind}.json')
                values = read(f'{person}/reserve/{kind}-scores.json')
                self.assertEqual(values['glb'],f['glb'])
                self.assertEqual(values['calibration'],provenance[person][kind]['calibration'])
                self.assertEqual(values['evidence'],provenance[person][kind]['native'])
                self.assertFalse(values['acceptance']['depthAndRelief'])
                self.assertFalse(f['published'])
                self.assertTrue(f['sweep']['passed'])
                self.assertTrue(f['checked']['after']['clear'])
                self.assertEqual(set(f['coverage']),set(values['views']))
                self.assertFalse(any(row['lost'] for row in f['coverage'].values()))
                history = f['checked']['trials'][-1]['coverage']
                self.assertGreater(history[0]['additionalLocks'],0)
                self.assertFalse(any(history[-1]['lost'].values()))
                edit = read(f'{person}/intervention/{kind}-reserve.json')
                old = read(f'{person}/intervention/{kind}-extra.json')
                self.assertEqual(edit['source'],digest(STUDY/person/'intervention'/(kind+'-extra.json')))
                self.assertEqual(edit['edit'],old['perturbations'])
                self.assertEqual(edit['measurement']['base'],f['glb'])
                for patch in ('raised','recessed'):
                    change = edit['measurement']['front'][patch]
                    self.assertGreater(change['sourceCoreMm']*change['outputCoreMm'],0)

    def test_two_silhouettes_handle_a_false_mask_and_do_not_move_the_correct_shape(self):
        test = read('control/hull.json')
        self.assertEqual(test['maskTest'],'one false silhouette, zero rows')
        self.assertEqual(test['precision'],digest(STUDY/'control/hull-precision.json'))
        self.assertEqual(test['policy'],digest(STUDY/'hull-design.json'))
        self.assertEqual(test['correctFirstMotion'],0.)
        self.assertEqual(test['unchanged'],0.)
        self.assertTrue(all(test['first'][k]['active']>0 for k in MAIN))
        for key in (*MAIN,'held'):
            a,b = (test[stage][key]['depth'] for stage in ('start','exported'))
            for name in ('tolerance','valid'):
                self.assertEqual(a[name],b[name])
            self.assertLess(a['agreeing'],a['valid'])
            self.assertEqual(b['agreeing'],b['valid'])
            self.assertLessEqual(b['worstObserved'],b['tolerance'])

    def test_opposing_outlines_preserve_all_hits_but_can_fail_local_depth(self):
        validated = set(read('checks/validated-exports.json').values())
        for person in ('orla','arun'):
            for kind in ('saved','direct'):
                prev = read(f'{person}/reserve/{kind}.json')
                obj = read(f'{person}/hull/{kind}.json')
                self.assertEqual(obj['parent'],prev['parent'])
                self.assertEqual(obj['intermediate'],prev['glb'])
                self.assertEqual(obj['design'],read('hull-design.json')['design'])
                self.assertFalse(obj['published'])
                self.assertTrue(obj['sweep']['passed'] and obj['checked']['after']['clear'])
                scores = read(f'{person}/hull/{kind}-scores.json')
                prior = read(f'{person}/reserve/{kind}-scores.json')
                self.assertEqual(scores['glb'],obj['glb'])
                self.assertFalse(scores['acceptance']['depthAndRelief'])
                for k in ('calibration','evidence','limits'):
                    self.assertEqual(scores[k],prior[k])
                for k in scores['views']:
                    for ledger in ('coverage','additional'):
                        self.assertEqual(obj[ledger][k]['lost'],0)
                    self.assertEqual(obj['coverage'][k]['gained'],
                                     prev['coverage'][k]['gained']+obj['additional'][k]['gained'])
                path = f'{person}/intervention/{kind}'
                ed = read(path+'-hull.json')
                self.assertEqual(ed['source'],digest(STUDY/(path+'-reserve.json')))
                self.assertEqual(ed['edit'],read(path+'-reserve.json')['edit'])
                self.assertEqual(ed['measurement']['base'],obj['glb'])
                self.assertIn(obj['glb'],validated)
                self.assertIn(ed['measurement']['edited'],validated)
                for patch in ('raised','recessed'):
                    change = ed['measurement']['front'][patch]
                    self.assertGreater(change['sourceCoreMm']*change['outputCoreMm'],0)
        edge = read('orla/hull/saved-outlines.json')['methods']['hull']['views']
        before = read('orla/saved-outlines.json')['methods']['ten-checked']['views']
        for key in ('left','right'):
            def offset(rows):
                return rows[key]['profile']['line19']['forwardMm']
            self.assertGreater(offset(edge),0)
            self.assertLess(offset(edge),offset(before))
        for row in read('orla/changes.json')['examples']:
            cases = row['methods']
            all_rays = row['all']
            self.assertLess(cases['hull']['within'],cases['reserve']['within'])
            self.assertEqual(cases['reserve']['agreeing']-cases['hull']['agreeing'],
                             all_rays['lost']['pixels']-all_rays['gained']['pixels'])
            self.assertGreater(all_rays['far']['largest'],0)
            self.assertGreater(row['supported']['lost']['pixels'],0)
            w = all_rays['witness']
            self.assertLessEqual(abs(w['source']-w['reserve']),row['tolerance'])
            self.assertGreater(abs(w['source']-w['hull']),row['tolerance'])

    def test_change_ledgers_keep_denominators_and_both_change_directions(self):
        for person in ('orla','arun'):
            for kind in ('saved','direct'):
                meta = read(f'{person}/{kind}-transitions.json')
                path = STUDY/person/(kind+'-transitions.csv')
                self.assertEqual(meta['program'],digest(STUDY/'transitions.py'))
                self.assertEqual(meta['groups'],digest(STUDY/person/(kind+'-peers.json')))
                self.assertEqual(meta['table'],digest(path))
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows),meta['rows'])
                cameras = read(f'{person}/{kind}-peers.json')['views']
                camera_tests = set()
                for r in rows:
                    a,b = r['from'],r['to']
                    self.assertTrue(a in meta['assets'] and b in meta['assets'])
                    self.assertEqual(int(r['valid']),sum(int(r[k]) for k in
                        ('newlyGood','newlyBad','unchangedGood','unchangedBad')))
                    self.assertEqual(int(r['newlyBad']),sum(int(r[k]) for k in ('near','far','missing')))
                    if not (r['region']=='whole' and r['population']=='all'):
                        continue
                    if a=='reserve':
                        self.assertEqual(int(r['missing']),0)
                    camera_tests.add((a,b,r['camera'],r['band']))
                stages = [('four','ring'),('four','poles'),('four','ten'),('legacy','ten'),
                          ('disabled','legacy'),('off','ten')] if kind=='saved' else [
                          ('directOff','direct'),('directFour','direct'),('solo','direct')]
                for a,b in [*stages,('reserve','hull')]:
                    for cam in cameras:
                        for band in ('depth','local','fine'):
                            self.assertIn((a,b,cam,band),camera_tests)

    def test_pigment_reprojection_only_uses_approved_sheets_and_has_a_self_check(self):
        for person in ('orla','arun'):
            report = read(f'{person}/detail.json')
            self.assertEqual(report['coverage'],digest(STUDY/person/'coverage.json'))
            self.assertEqual(report['sourceCode'],digest(STUDY/'detail.py'))
            review = read(f'{person}/coverage.json')['attempts']
            for key,trial in report['attempts'].items():
                if review[key].get('colourBlocked',True) or person=='arun' and key=='early':
                    self.assertEqual(trial,{'excluded':'colour review'})
                    continue
                self.assertEqual(trial['source'],review[key]['sha256'])
                for row in trial['pairs']:
                    self.assertLessEqual(row['area'],row['facing']+1.e-6)
                    self.assertLessEqual(row['facing'],row['mutual']+1.e-6)
                    for band in row['channels'].values():
                        if band['paired'] is not None:
                            self.assertAlmostEqual(band['same'],1.,places=8)

    def test_first_update_ablation_uses_the_same_support_and_cannot_shift_xy(self):
        source = read('frozen.json')['design']['sources']
        for person in ('orla','arun'):
            def identity(m):
                return read(f'{person}/fits/{m}.json')['sections']
            tests = {}
            for m in ('early','normals','ranges','bypass'):
                data = read(f'{person}/stage/saved-{m}.json')
                self.assertEqual(data['baseline'],digest(STUDY/'frozen.json'))
                self.assertEqual(data['program'],digest(STUDY/'stage.py'))
                self.assertEqual(data['initial']['maxXYMm'],0)
                self.assertFalse(data['acceptance']['depthAndRelief'])
                self.assertFalse(data['published'])
                self.assertEqual(data['native'],source[person]['saved']['native'])
                self.assertEqual(data['calibration'],source[person]['saved']['calibration'])
                self.assertEqual(len(data['views']),11)
                self.assertEqual(len(data['rig']['poses']),11)
                self.assertTrue(all(not v['intersections'] for v in data['rig']['poses'].values()))
                tests[m] = data['sections']
            off,ten = identity('off'),identity('ten')
            self.assertEqual(tests['early']['landmark ranges'],ten['landmark ranges'])
            self.assertEqual(tests['normals']['landmark ranges'],off['landmark ranges'])
            self.assertEqual(tests['bypass']['landmark ranges'],ten['camera scaffold'])
            self.assertLess(ten['landmark ranges'][2]['width'],off['landmark ranges'][2]['width'])
            self.assertGreater(ten['GLB'][2]['height'],off['GLB'][2]['height'])

    def test_section_response_uses_the_documented_pulse_and_reload(self):
        limits = read('tolerances.json')['limits']
        amp = limits['depth']['toleranceMm']
        sigma2 = 62.5**2*limits['local']['sigmaSpan']*limits['fine']['sigmaSpan']
        for person in ('orla','arun'):
            root = f'{person}/section-response/'
            inputs = read(root+'inputs.json')
            self.assertEqual(inputs['protocol'],digest(STUDY/'stage-protocol.md'))
            self.assertEqual(inputs['program'],digest(STUDY/'strip_response.py'))
            self.assertEqual(inputs['baseline'],digest(STUDY/'frozen.json'))
            self.assertEqual(set(inputs['inputs']),{'front','atlasFront'})
            x,y = np.meshgrid(np.array(inputs['x']),np.array(inputs['y']))
            self.assertEqual(x.shape,(10,209))
            desired = np.zeros_like(x)
            for flank in (-10.5,10.5):
                distance = ((x-flank)**2+(y-19)**2)/sigma2
                desired += amp*np.where(distance<16.,np.exp(-.5*distance),0.)
            wanted = desired.mean(axis=0)
            np.testing.assert_allclose(inputs['intendedMm'],wanted,rtol=0.,atol=1.e-12)
            gains = {}
            for label in ('legacy','disabled','off','four','ten'):
                item = read(root+label+'.json')
                self.assertEqual(item['inputs'],digest(STUDY/(root+'inputs.json')))
                self.assertFalse(item['published'])
                self.assertEqual(item['base'],read(f'{person}/scores/saved/{label}.json')['glb'])
                a,b = [np.asarray(item[k]['trace']['GLB']['depth']) for k in ('minus','plus')]
                gain = .5*(b-a)@wanted/(wanted@wanted)
                self.assertAlmostEqual(item['effect']['gain'],gain,places=6)
                gains[label] = gain
                if label in ('disabled','off'):
                    self.assertEqual(gain,0.)
                    self.assertEqual(item['minus']['sha256'],item['base'])
                    self.assertEqual(item['plus']['sha256'],item['base'])
                elif label in ('four','ten'):
                    checked = read(root+label+'-checked.json')
                    self.assertEqual(checked['inputs'],digest(STUDY/(root+label+'.json')))
                    for sign in ('minus','plus'):
                        change = checked[sign]
                        self.assertEqual(change['fit']['parent'],item[sign]['sha256'])
                        self.assertEqual(change['fit']['sha256'],change['sweep']['glb'])
                        self.assertTrue(change['fit']['after']['clear'] and change['sweep']['passed'])
                        self.assertEqual(change['stripChangeMm'],0.)
                    self.assertEqual(checked['effect']['gain'],item['effect']['gain'])
            self.assertGreater(min(gains['ten'],gains['four']),max(0.,gains['legacy']))

    def test_isolated_frontal_updates_replay_the_original_section(self):
        for person in ('orla','arun'):
            root = f'{person}/section-response/'
            doc = read(root+'sensitivity.json')
            self.assertEqual(doc['program'],digest(STUDY/'sensitivity.py'))
            for key,source in [('reference','inputs.json'),('baseline','ten.json')]:
                self.assertEqual(doc[key],digest(STUDY/(root+source)))
            self.assertEqual(doc['unperturbedMaxDifferenceMm'],0.)
            wanted = np.array(read(root+'inputs.json')['intendedMm'])
            x = np.array(doc['x'])
            stage = read(root+'ten.json')
            a,b = [np.asarray(stage[sign]['trace']['landmark ranges']['depth'])
                   for sign in ('minus','plus')]
            final = doc['cases']['ordinary']['third']
            np.testing.assert_allclose(final['columnMm'],.5*(b-a),rtol=0.,atol=1.e-6)
            for key,columns in [('negativeX',x<0),('positiveX',x>0),('all',slice(None))]:
                w = wanted[columns]
                self.assertAlmostEqual(final[key],.5*(b-a)[columns]@w/(w@w),places=6)
            self.assertGreater(doc['cases']['basis']['proposal']['all'],final['all'])
            self.assertGreater(doc['cases']['fixed']['third']['all'],final['all'])
            for side in doc['patch'].values():
                for field in side.values():
                    self.assertGreater(field['deltaMm'],0.)
                    self.assertLessEqual(field['nonpositive'],field['pixels'])

    def test_native_strip_selection_is_identical_in_each_model(self):
        counts=[]
        for person in ('orla','arun'):
            for kind in ('saved','direct'):
                data=read(f'{person}/membrane/{kind}-lines.json')
                self.assertEqual(data['score'],digest(STUDY/person/'membrane'/(kind+'-scores.json')))
                self.assertEqual(data['program'],digest(STUDY/'flat_lines.py'))
                self.assertEqual(data['protocol'],digest(STUDY/'rim-protocol.md'))
                for axes in data['views'].values():
                    self.assertEqual(set(axes),{'horizontal','vertical'})
                    for line in axes.values():
                        fixed=[line[k] for k in ('sourceValid','depthLine','incidenceLine','flatDepth','flatBoth')]
                        self.assertEqual(sorted(fixed,reverse=True),fixed)
                        scores=line['byModel']
                        counts.append(fixed[-1])
                        for item in scores.values():
                            self.assertEqual(item['valid'],fixed[-1])
                            self.assertEqual(item['covered']+item['missing'],item['valid'])
                            self.assertEqual(item['agreeing']-scores[data['parent']]['agreeing'],
                                             item['gained']-item['lost'])
                            x=item['worst']['five']
                            self.assertAlmostEqual(item['worst']['signed'],x[2]-.5*(x[0]+x[4]))
        self.assertEqual((len(counts),sum(counts)),(84,83746354))

    def test_restoring_coverage_cannot_waive_the_absolute_depth_gate(self):
        data=read('orla/membrane/restore.json')
        self.assertEqual(data['support'],digest(STUDY/'rim_obstacle.py'))
        self.assertEqual(data['band'],digest(STUDY/'rim_scale.py'))
        for label,trial in data['trials'].items():
            self.assertTrue(trial['safety']['ok'])
            self.assertFalse(any(trial['loss'][-1]['lost'].values()))
        case=data['trials']['full-normal']
        tolerance=read('tolerances.json')['limits']['local']['toleranceMm']
        self.assertLess(abs(case['final']['height']),tolerance)
        self.assertTrue(all(x['depth']<0 for x in case['changes'].values()))

    def test_body_has_two_independent_visibility_requirements(self):
        sample = read('control/body-measured.json')
        self.assertGreater(sample['armOverTorso'],0)
        self.assertTrue(all(sample['hitsAtObliqueAndClose'][k]==[0,0] for k in MAIN))
        for mode,seen in [('four',set()),('five',{'extra'}),('mixed',{'extra','close'})]:
            fit = sample['fits'][mode]
            self.assertEqual(fit['unchanged'],0.)
            for key,r in fit['rays'].items():
                self.assertEqual(r['passed'],key in MAIN or key in seen)


if __name__=='__main__':
    unittest.main()
