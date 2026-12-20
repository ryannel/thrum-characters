"""Small regressions independent of private portraits and paid services."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from depth.camera import Camera, affine, register
from depth.rays import View, interior, coverage
from depth.evaluate import evaluate, summarize, all_pass
from depth.consistency import compare, conflicts
from depth.fusion import solve, basis, Settings, increment
from depth import optimize
from depth.occlusion import transitions
from raster import raster
from depth.frontier import extend
from depth import bands


def flat_camera(scale=1):
    return Camera(np.eye(3),scale,np.array([6.,5.,0.]))


def response(v,t,cam=None,shape=(12,13)):
    cam = cam or flat_camera()
    h,_,z = raster(cam.project(v),t,*shape[::-1])
    return View('primary',cam,z,interior(h>=0))


class ReliefOperator(unittest.TestCase):
    def test_masked_adjoint_and_quadratic_majorizer(self):
        rng = np.random.default_rng(77)
        mask = rng.random((7,11))>.3
        n = int(mask.sum())
        error = rng.normal(size=n)
        w = rng.uniform(.25,1.5,size=n)
        tolerance = 1.4
        sigma,limit = 2.3,.52
        gradient,diagonal = bands.linearize(error,mask,w,tolerance,[(sigma,limit)])
        # Independent dense kernel, including irregular interior holes.
        xy = np.argwhere(mask)
        dist = ((xy[:,None]-xy[None,:])**2).sum(2)
        gauss = np.exp(-dist/(2*sigma**2))
        radius = (int(round(8*sigma+1))|1)//2
        gauss[(abs(xy[:,None]-xy[None,:])>radius).any(2)] = 0.
        high = np.eye(n)-gauss/gauss.sum(1,keepdims=True)
        self.assertGreater(abs(high-high.T).max(),.01)
        normal = np.diag(w/(1+(error/tolerance)**2))
        wl = (tolerance/limit)**2*w/(1+(high@error/limit)**2)
        normal += high.T@np.diag(wl)@high
        np.testing.assert_allclose(gradient,normal@error,atol=1.e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(np.diag(diagonal)-normal).min(),0.)
        with self.assertRaises(ValueError):
            bands.linearize(error,mask,w,0.,[(sigma,limit)])

    def test_constant_offset_has_no_high_frequency_force_and_correct_input_is_stationary(self):
        mask = np.ones((13,17),bool)
        mask[3:7,6:9] = False
        error = np.full(mask.sum(),2.)
        w = np.linspace(.1,1.,mask.sum())
        gradient,_ = bands.linearize(error,mask,w,2.,[(1.5,.4)])
        np.testing.assert_allclose(gradient,w,atol=1.e-12)
        v = np.array([[-5,-4,1],[5,-4,1],[5,4,1],[-5,4,1]],float)
        t = np.array([[0,1,2],[0,2,3]])
        source = response(v,t)
        view, = bands.equations(v,t,[source],.3,[(1.,.1)])
        np.testing.assert_array_equal(view.z[view.valid],source.z[view.valid])

    def test_a_lost_boundary_never_improves_the_report_by_deleting_support(self):
        v = np.array([[-5,-4,1],[5,-4,1],[5,4,1],[-5,4,1]],float)
        t = np.array([[0,1,2],[0,2,3]])
        source = response(v,t)
        proposed = v.copy()
        proposed[1:3,0] -= 3.
        result,steps = bands.keep_hits(v,proposed,t,lambda:[source])
        self.assertGreater(steps[0]['lost']['primary'],0)
        self.assertEqual(steps[-1]['lost']['primary'],0)
        self.assertTrue(np.all(source.render(result,t)[0][source.valid]>=0))
        step,steps = bands.keep_hits(v,proposed,t,lambda:[source],passes=1)
        np.testing.assert_array_equal(step,v)
        self.assertTrue(steps[-1]['rejected'])


class ChangingVisibility(unittest.TestCase):
    def test_new_coverage_receives_evidence_without_moving_any_observation(self):
        # A silhouette expands over a second surface patch. Only the newly
        # covered patch has nonzero range residuals on the second step.
        xy = np.array([[-5,-4],[0,-4],[0,4],[-5,4],[5,-4],[5,4]],float)
        v = np.column_stack((xy,np.zeros(6)))
        t = np.array([[0,1,2],[0,2,3],[1,4,5],[1,5,2]])
        a = response(v,t)
        before = a.render(v,t[:2])[0]
        after = a.render(v,t)[0]
        prior = (before>=0).astype(float)
        new = a.valid&(before<0)&(after>=0)
        z = a.z.copy()
        z[new] += .75
        fixed = replace(a,z=z,confidence=prior)
        live = extend(fixed,before)
        self.assertGreater(new.sum(),0)
        self.assertIs(live.z,fixed.z)
        self.assertIs(live.valid,fixed.valid)
        self.assertIs(live.camera,fixed.camera)
        np.testing.assert_array_equal(live.confidence[new],1.)
        motion = basis(np.tile([0.,0.,1.],(len(v),1)))
        self.assertEqual(increment(v,t,[fixed],motion)[1]['primary']['nonzero'],int((a.valid&~new).sum()))
        result,stats = increment(v,t,[live],motion)
        self.assertEqual(stats['primary']['nonzero'],int(a.valid.sum()))
        self.assertGreater(result[4],0.)
        # An absent patch gains no equations yet.
        self.assertEqual(increment(v,t[:2],[live],motion)[1]['primary']['nonzero'],int((a.valid&~new).sum()))

    def test_model_exclusion_is_not_a_lost_ray(self):
        hit = np.array([[-1,-1,0,0],[-1,-1,1,1]])
        weights = np.array([[0.,0.,0.,1.],[0.,0.,.4,1.]])
        a = View('occlusion',flat_camera(),np.ones((2,4)),np.ones((2,4),bool),confidence=weights)
        b = extend(a,hit)
        np.testing.assert_array_equal(b.confidence,[[0.,0.,0.,1.],[.4,.4,.4,1.]])
        self.assertIs(extend(a,np.zeros_like(hit)),a)
        with self.assertRaises(ValueError):
            extend(a,np.full_like(hit,-1))


class Cameras(unittest.TestCase):
    def test_inverse_pixel_centres_and_adjusted_crop(self):
        points = np.arange(60).reshape(-1,3)*.07
        cam = Camera(Rotation.from_euler('XY',[41.,-127.],degrees=True).as_matrix(),3.,[52.,13.,-11.])
        xy = cam.project(points)
        np.testing.assert_allclose(cam.unproject(xy),points,atol=1.e-12)
        coarse = cam.resample(.25,(7,8)).project(points)
        np.testing.assert_allclose(coarse[:,:2],(xy[:,:2]+.5)/4-.5-[7,8])
        np.testing.assert_allclose(coarse[:,2],xy[:,2])

    def test_wrong_labels_recover_without_using_the_pose_prior(self):
        rng = np.random.default_rng(42)
        points = rng.standard_normal((44,3))
        truth = Camera(Rotation.from_euler('ZYX',[8,118,-39],degrees=True).as_matrix(),23.,[66.,115.,0.])
        pixels = truth.project(points)[:,:2]
        fitted = register(points[:21],pixels[:21])
        np.testing.assert_allclose(fitted.project(points[21:])[:,:2],pixels[21:],atol=1.e-6)
        with self.assertRaises(ValueError):
            register(points*[1,1,0],pixels)
        for rot in (np.diag([-1,1,1]),np.diag([1,1,2])):
            with self.assertRaises(ValueError):
                Camera(rot,1,[0,0,0])

    def test_per_view_depth_affine_is_positive_global_and_robust(self):
        a = np.linspace(-52,64,1001)
        b = a*1.6-9.2
        b[4:40] += 45.
        r = affine(a,b)
        self.assertAlmostEqual(r['scale'],1.6,places=6)
        self.assertAlmostEqual(r['bias'],-9.2,places=6)
        self.assertEqual(r['fitted']['count']+r['held']['count'],len(a))
        for x,y in ((a,-a),(np.ones_like(a),b),(a,np.zeros_like(b)),(a[:6],b[:6])):
            with self.assertRaises(ValueError):
                affine(x,y)


class Surface(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[-5.,-4,2],[5,-4,4],[5,4,5],[-5,4,3]])
        self.t = np.array([[0,1,2],[2,3,0]])
        self.zmap = basis(np.tile([0.,0.,1.],(4,1)))
        self.view = response(self.v,self.t)

    def test_correct_surface_is_a_fixed_point(self):
        result,steps = solve(self.v,self.t,[self.view],self.zmap,
                           settings=Settings(width=1.,detail=2.,emphasis=.25))
        self.assertEqual(steps[0]['maxStep'],0.)
        np.testing.assert_array_equal(result,self.v)

    def test_bounded_step_is_fixed_on_a_perfect_control(self):
        solved,log = optimize.solve(self.v,self.t,[self.view],self.zmap)
        np.testing.assert_array_equal(solved,self.v)
        self.assertEqual(log[0]['before'],0.)
        self.assertEqual(log[0]['maxStep'],0.)
        with self.assertRaises(ValueError):
            optimize.solve(self.v,self.t,[self.view,self.view],self.zmap)
        with self.assertRaises(ValueError):
            optimize.solve(self.v,self.t,[self.view],self.zmap,width=np.nan)

    def test_free_mesh_bounds_transient_first_hit_errors(self):
        # A first hit 1000 model units away cannot pull the whole patch.
        bad = self.view.z.copy()
        bad[6,6] += 1000
        outlier = replace(self.view,z=bad)
        raw,_ = solve(self.v,self.t,[outlier],self.zmap,iterations=1)
        self.assertGreater(abs(raw-self.v).max(),1.)
        safe,log = optimize.solve(self.v,self.t,[outlier],self.zmap)
        self.assertLess(abs(safe-self.v).max(),.001)
        self.assertTrue(all(r.get('after',r['before'])<=r['before'] for r in log))
        self.assertGreater(log[-1]['before'],0.)

    def test_bounded_controller_counts_misses_and_obeys_rig_guard(self):
        target = self.v+[0,0,.4]
        obs = response(target,self.t)
        cost,views = optimize.loss(self.v+[30,0,0],self.t,[obs],2.)
        self.assertEqual(cost,1.)
        self.assertEqual(views['primary']['missing'],obs.valid.sum())
        safe,log = optimize.solve(self.v,self.t,[obs],self.zmap,check=lambda a,b:False)
        np.testing.assert_array_equal(safe,self.v)
        self.assertTrue(all(q['rejected'] for r in log for q in r['trials']))

    def test_bounded_controller_scales_with_the_camera(self):
        for factor in (.001,1.,1000.):
            target = self.v.copy()
            target[:,2] += [.6,-.3,-.3,.6]
            view = response(target*factor,self.t,flat_camera(1/factor))
            p,log = optimize.solve(self.v*factor,self.t,[view],self.zmap)
            self.assertAlmostEqual(log[0]['width']/factor,2.)
            np.testing.assert_allclose(p/factor,target,atol=1.e-6)

    def test_affine_depth_and_subdivision_stencil_do_not_depend_on_units(self):
        for factor in (.001,1.,1000.):
            start = self.v*factor
            stencil = sparse.csr_matrix([[1.,0.],[0.,1.],[0.,1.],[1.,0.]])
            target = start.copy()
            target[:,2] += stencil@np.array([.6,-.3])*factor
            maps = basis(np.tile([0.,0.,1.],(2,1)),stencil)
            view = response(target,self.t,flat_camera(1/factor))
            p,_ = solve(start,self.t,[view],maps,iterations=4)
            np.testing.assert_allclose(p/factor,target/factor,atol=1.e-6)

    def test_fixed_ray_derivative_includes_tangential_motion(self):
        # Translating a sloping plane to the right decreases its range at
        # each fixed intersection. Comparing moving vertices misses this.
        target = self.v+[.25,0.,0.]
        obs = response(target,self.t)
        maps = basis(np.asarray([[1.,0.,0.]]),sparse.csr_matrix(np.ones((4,1))))
        delta,_ = increment(self.v,self.t,[obs],maps)
        self.assertAlmostEqual(delta[0],.25,places=5)

    def test_a_hidden_surface_has_no_votes(self):
        v = np.vstack([self.v,self.v-[0,0,8]])
        t = np.vstack([self.t,self.t+4])
        area,support = coverage(v,t,[self.view])
        self.assertTrue((area>0).all())
        self.assertTrue((support['primary'][:2]>0).all())
        self.assertTrue((support['primary'][2:]==0).all())
        farther = replace(self.view,name='farther',z=self.view.z-7.)
        violation,over,_ = compare(farther,self.view)
        self.assertTrue(np.all(violation[over]==0))
        _,stats = conflicts(self.view,[farther],2.)
        self.assertEqual(stats['farther']['inFront'],stats['farther']['common'])

    def test_insert_stops_depth_pulling_on_an_occluded_socket(self):
        insert = self.v.copy()
        insert[:,0] -= 5
        insert[:,2] += 10
        modified = self.view.z.copy()
        h,_,_ = self.view.render(insert,self.t)
        hidden = self.view.valid&(h>=0)
        modified[hidden] += 9.
        view = replace(self.view,z=modified)
        step,stats = increment(self.v,self.t,[view],self.zmap,occluder=(insert,self.t))
        np.testing.assert_array_equal(step,0.)
        self.assertEqual(stats['primary']['occluded'],hidden.sum())
        self.assertGreater(hidden.sum(),0)
        self.assertGreater(np.linalg.norm(increment(self.v,self.t,[view],self.zmap)[0]),0.)

    def test_missing_field_does_not_contradict_an_interior_ray(self):
        mask = self.view.valid.copy()
        mask[4:7,5:8] = False
        peer = replace(self.view,name='peer',valid=mask,foreground=self.view.valid)
        violation,covered,_ = compare(self.view,peer)
        self.assertLess(covered.sum(),self.view.valid.sum())
        np.testing.assert_array_equal(violation,0.)
        with self.assertRaises(ValueError):
            replace(self.view,foreground=mask)

    def test_occluding_contour_must_have_a_supported_step_in_the_source(self):
        d = np.zeros((15,18),'f')
        d[:,:8] = 15.
        h = np.zeros_like(d,dtype=int)
        view = View('depth',flat_camera(),d.copy(),np.ones_like(d,dtype=bool))
        self.assertEqual(list(transitions(view,h,d,4.)),[])
        for move in (-3,2):
            z = d.copy()
            z[:,:8+move] = 15.
            z[:,8+move:] = 0.
            changed = replace(view,z=z)
            match, = transitions(changed,h,d,4.)
            self.assertEqual(len(match[0]),len(z))
            np.testing.assert_array_equal(match[4],move)
            mask = view.valid.copy()
            mask[:,8] = False
            self.assertEqual(list(transitions(replace(changed,valid=mask),h,d,4.)),[])
        self.assertEqual(list(transitions(replace(view,z=-view.z),h,d,4.)),[])

    def test_changed_depth_only_cannot_move_a_disabled_fit(self):
        normal = np.broadcast_to(np.array([-.2,-.125,1.]),(*self.view.z.shape,3))
        view = replace(self.view,normal=normal)
        cfg = Settings(use_depth=False,slopes=2.)
        a,_ = solve(self.v,self.t,[view],self.zmap,iterations=2,settings=cfg)
        b,_ = solve(self.v,self.t,[replace(view,z=view.z*8+9)],self.zmap,iterations=2,settings=cfg)
        np.testing.assert_array_equal(a,b)

    def test_conflicting_maps_cannot_both_pass(self):
        other = replace(self.view,name='other',z=self.view.z+4.)
        both = [self.view,other]
        p,_ = solve(self.v,self.t,both,self.zmap,iterations=6,settings=Settings(width=1.))
        h,_,d = self.view.render(p,self.t)
        results = {o.name:evaluate(o,h,d,.5)[0] for o in both}
        self.assertFalse(all_pass(results,['primary','other']))
        self.assertLessEqual(sum(r['depth']['agreeing'] for r in results.values()),int(self.view.valid.sum()))
        with self.assertRaises(ValueError):
            solve(self.v,self.t,[self.view,self.view],self.zmap)

    def test_mask_and_observations_cannot_be_edited_in_place(self):
        with self.assertRaises(ValueError):
            self.view.z[:] = 0.
        with self.assertRaises(ValueError):
            self.view.valid[:] = False
        with self.assertRaises(ValueError):
            replace(self.view,confidence=np.full_like(self.view.z,2.))


class Scores(unittest.TestCase):
    def test_supplementary_evidence_cannot_cover_a_failed_camera(self):
        from clay.score import certify
        good = dict(passed=True,accepted=True)
        report = {k:good for k in ('front','atlasFront','left','right','rear','above')}
        self.assertTrue(certify(report)['complete'])
        for key in ('front','atlasFront','left','right','rear'):
            r = certify({**report,key:dict(passed=False,accepted=False)})
            self.assertEqual(r['failed'],[key])
            self.assertFalse(r['depthAndRelief'])
            self.assertFalse(r['complete'])

    def test_lost_rays_fail_even_when_all_survivors_are_perfect(self):
        val = np.ones((100,100),bool)
        error = np.zeros(val.shape)
        error[:6] = np.nan
        r = summarize(error,val,.1)
        self.assertIsNone(r['p95'])
        self.assertEqual((r['coveredP95'],r['within'],r['holes']['largest']),(0.,.94,600))
        self.assertFalse(r['passed'])

    def test_local_flattening_cannot_be_averaged_away(self):
        valid = np.ones((100,100),bool)
        z = np.zeros(valid.shape,dtype='f')
        z[39:48,60:71] = .8
        o = View('f',flat_camera(),z,valid)
        result,_ = evaluate(o,np.zeros(z.shape,int),np.zeros_like(z),1.,
                            bands=[('relief',3.,.1)],regions=dict(feature=z>0))
        self.assertTrue(result['depth']['passed'])
        # Gaussian support extends beyond the feature, but even its
        # global 95th percentile is well inside the local tolerance.
        self.assertLess(result['relief']['p95'],.1)
        self.assertFalse(result['regions']['feature']['relief']['passed'])
        self.assertFalse(all_pass({'f':result},['f']))
        self.assertFalse(all_pass({'f':dict(passed=True)},['f','b']))

    def test_opposite_signs_and_missing_pixels_stay_separate(self):
        valid = np.ones((10,20),bool)
        z = np.zeros(valid.shape)
        z[3:7,5:9] = 2.
        z[3:7,9:13] = -3.
        z[4,6] = np.nan
        result = summarize(z,valid,1.,origin=(10,20))
        self.assertEqual(result['near']['largest'],15)
        self.assertEqual(result['far']['largest'],16)
        self.assertEqual(result['holes']['box'],[16,24,1,1])


class Section(unittest.TestCase):
    def test_observed_transverse_strip_can_be_recovered_from_the_widened_start(self):
        # Use the measured 19 mm section from the historical failure. This
        # is deliberately an unconstrained representability check. The real
        # head and all conflicting views are scored in the independent study.
        section = json.loads((ROOT/'proof/78-depth/orla/section.json').read_text())
        x = np.asarray(section['xMm'])
        n = len(x)
        def line(k):
            return np.array(section['stages'][k]['rawMm'])
        def width(row):
            a = gaussian_filter1d(row,3.)
            a -= np.linspace(a[0],a[-1],len(x))
            return np.ptp(x[a>a.max()*.5])
        self.assertAlmostEqual(width(line('landmarks')),23.2)
        self.assertAlmostEqual(width(line('legacy')),23.2)
        self.assertAlmostEqual(width(line('front')),19.4)
        self.assertAlmostEqual(width(line('atlasFront')),18.2)
        def strip(z):
            return np.c_[np.tile(x,2),np.repeat([-1.,1.],n),np.tile(z,2)]
        i = np.arange(n-1)
        t = np.vstack([np.c_[i,i+1,i+n+1],np.c_[i+n+1,i+n,i]])
        I = sparse.eye(n,format='csr')
        maps = basis(np.tile([0.,0.,1.],(n,1)),sparse.vstack([I,I],format='csr'))
        cam = Camera(np.eye(3),5.,[104.,5.,0.])
        start = strip(line('landmarks'))
        for source in ('front','atlasFront'):
            goal = strip(line(source))
            h,_,depth = raster(cam.project(goal),t,n,11)
            view = View(source,cam,depth,h>=0)
            fit,_ = solve(start,t,[view],maps,iterations=6,settings=Settings(width=2.9))
            self.assertAlmostEqual(width(fit[:n,2]),width(line(source)))
            np.testing.assert_allclose(fit[:,2],goal[:,2],atol=2.e-5)


if __name__=='__main__':
    unittest.main()
