"""Calibrated multiscale depth and silhouette constraints, no study inputs."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from depth import envelope, fusion, relative, retention
from depth.camera import Camera
from depth.rays import View, interior
from raster import raster


def rectangle():
    v = np.array([[-6.,-5.,0.],[6.,-5.,0.],[6.,5.,0.],[-6.,5.,0.]])
    return v,np.array([[0,1,2],[0,2,3]])


def capture(v,t,*,scale=1.,yaw=0.,name='test'):
    rot = Rotation.from_euler('y',yaw,degrees=True).as_matrix()
    camera = Camera(rot,scale,np.array([15.,13.,2./scale]))
    hit,_,z = raster(camera.project(v),t,31,27)
    return View(name,camera,z,interior(hit>=0),foreground=hit>=0)


class WeightedBandTest(unittest.TestCase):
    def test_mask_and_unequal_sample_masses_in_adjoint(self):
        rng = np.random.default_rng(614)
        mass = rng.integers(0,7,(5,8)).astype(float)
        mass[:,4] = 0.
        band = relative.Filter(mass,1.3)
        x,y = rng.normal(size=(2,*mass.shape))
        self.assertAlmostEqual(np.sum(band.apply(x)*y),np.sum(x*band.adjoint(y)),places=12)
        constant = np.ones_like(x)
        np.testing.assert_allclose(band.apply(constant)[mass>0],0.,atol=2.e-15)
        self.assertGreater(abs((band.adjoint(x)-band.apply(x))).max(),.01)

    def test_gradient_and_gauss_newton_action_with_holes(self):
        rng = np.random.default_rng(241)
        mass = rng.integers(0,5,(6,7)).astype(float)
        J = rng.normal(size=(mass.size,4))
        err = rng.normal(size=mass.shape)
        spec = relative.Precision(2.1,((1.5,.4),(3.8,1.)))
        term = relative.Relief(sparse.csr_matrix(J),err,mass,.25,1.2,spec)
        def cost(x):
            z = err-(J@x).reshape(err.shape)
            value = 0.
            for (r,limit),(op,w) in zip(spec.bands,term.terms,strict=True):
                value += .5*.25*spec.absolute**2*np.sum(mass*np.log1p((op.apply(z)/limit)**2))
            return value
        eps = 1.e-6
        numeric = np.array([(cost(q*eps)-cost(-q*eps))/(2*eps) for q in np.eye(4)])
        np.testing.assert_allclose(-term.rhs,numeric,rtol=1.e-7,atol=1.e-7)
        H = np.array([term.multiply(q) for q in np.eye(4)])
        np.testing.assert_allclose(H,H.T,atol=2.e-12)
        self.assertGreater(np.linalg.eigvalsh(H).min(),0.)

    def test_noop_recovery_and_scale_transfer(self):
        v,t = rectangle()
        goal = v.copy()
        goal[:,2] = [-.52,.68,.37,-.21]
        for unit in (1.,.001):
            observed = capture(goal*unit,t,scale=1./unit)
            maps = fusion.basis(np.tile([0.,0.,1.],(len(v),1)))
            spec = relative.Precision(2.*unit,((2.*unit,.42*unit),(1.2*unit,.33*unit)))
            step,_ = relative.increment(goal*unit,t,[observed],maps,spec)
            np.testing.assert_array_equal(step,0.)
            p = v*unit
            for _ in range(5):
                step,report = relative.increment(p,t,[observed],maps,spec,rtol=1.e-10)
                p = p+fusion.apply(maps,step)
                self.assertLess(report['relativeResidual'],2.e-9)
            np.testing.assert_allclose(p/unit,goal,atol=4.e-5)

    def test_unequal_silhouette_and_occlusion(self):
        v,t = rectangle()
        view = capture(v,t,yaw=14.)
        hidden = v.copy()
        hidden[:,0] -= 6.
        hidden[:,2] += 1.
        maps = fusion.basis(np.tile([0.,0.,1.],(len(v),1)))
        spec = relative.Precision(1.,((1.,.5),))
        step,report = relative.increment(v,t,[view],maps,spec,occluder=(hidden,t))
        np.testing.assert_array_equal(step,0.)
        stats = report['views']['test']
        self.assertGreater(stats['occluded'],0)
        self.assertGreater(stats['pixels'],0)
        with self.assertRaises(ValueError):
            relative.increment(v,t,[view,view],maps,spec)
        with self.assertRaises(ValueError):
            relative.increment(v,t,[],maps,spec)

    def test_conflict_cannot_silence_a_visible_region(self):
        v,t = rectangle()
        first = capture(v,t)
        z = first.z.copy()
        z[first.valid] += .8
        other = replace(first,z=z,name='other')
        maps = fusion.basis(np.tile([0.,0.,1.],(len(v),1)))
        spec = relative.Precision(1.,((2.,.5),))
        step,_ = relative.increment(v,t,[first,other],maps,spec)
        self.assertTrue(np.all((step>0.) & (step<.8)))
        muted = replace(other,range_confidence=np.zeros_like(z))
        step,_ = relative.increment(v,t,[first,muted],maps,spec)
        np.testing.assert_array_equal(step,0.)

    def test_isolated_first_hit_jump_is_bounded_before_averaging(self):
        v,t = rectangle()
        clean = capture(v,t)
        z = clean.z.copy()
        z[13,15] += 12.
        bad = replace(clean,z=z)
        spec = relative.Precision(1.,((3.,.5),))
        normal,_ = relative.face_geometry(v,t)
        maps = fusion.basis(np.tile([0.,0.,1.],(len(v),1)))
        planes = fusion.plane_rows(maps,t,normal)
        def build(spec):
            return relative.observation(v,t,normal,planes,bad,spec)
        H,b,filtered,stats = build(spec)
        P,d,unfiltered,old = build(replace(spec,robust_cells=False))
        # Absolute rows, aperture and image samples must be unchanged.
        np.testing.assert_array_equal(H,P)
        np.testing.assert_array_equal(b,d)
        self.assertEqual(stats['pixels'],int(clean.valid.sum()))
        self.assertEqual(stats['pixels'],old['pixels'])
        self.assertGreater(np.linalg.norm(d),0.)
        self.assertLess(np.linalg.norm(filtered.rhs),.1*np.linalg.norm(unfiltered.rhs))

    def test_bounded_coupled_solve_preserves_a_correct_surface(self):
        v,t = rectangle()
        goal = v.copy()
        goal[:,2] = [.4,-.23,-.21,.39]
        views = [capture(goal,t,yaw=a,name=str(a)) for a in (-13.,0.,21.)]
        maps = fusion.basis(np.tile([0.,0.,1.],(len(v),1)))
        spec = relative.Precision(.5,((2.,.25),(1.,.12)))
        for start in [goal,v]:
            out,steps = relative.solve(start,t,views,maps,spec,iterations=12)
            for step in steps:
                if 'after' in step:
                    self.assertLess(step['after'],step['before'])
            if start is goal:
                np.testing.assert_array_equal(out,goal)
            else:
                np.testing.assert_allclose(out,goal,atol=5.e-6)

    def test_invalid_precision(self):
        for args in [(0.,((1.,1.),)),(1.,()),(1.,((0.,1.),)),(1.,((.3,np.inf),))]:
            with self.assertRaises(ValueError):
                relative.Precision(*args)


class CoverageCorrectionTest(unittest.TestCase):
    def test_inlier_margin_is_signed_bounded_and_leaves_outliers_alone(self):
        x = np.array([-4.,-3.,-2.9,-2.5,-1.,0.,1.,2.5,2.9,3.,4.])
        target = retention.interior_target(x,3.,.5)
        expected = np.array([0.,.5,.4,0.,0.,0.,0.,0.,-.4,-.5,0.])
        np.testing.assert_allclose(target,expected)
        np.testing.assert_allclose(retention.interior_target(.001*x,.003,.0005),.001*expected)
        for limit,fine in ((0.,1.),(1.,0.),(1.,1.),(1.,np.inf)):
            with self.assertRaises(ValueError):
                retention.interior_target(x,limit,fine)

    def test_reserve_applies_only_to_visible_hits_and_does_not_change_source(self):
        v,t = rectangle()
        obs = capture(v,t)
        ref = obs.z.copy()
        basis = fusion.basis(np.tile([0.,0.,1.],(len(v),1)))
        precision = relative.Precision(3.,((2.,.5),))
        def correction(shift,other=None):
            trial = v+[0.,0.,shift]
            return list(retention.constraints(trial,t,[obs],basis,precision,
                            original=trial,occluder=other))
        for error,goal in ((0.,0.),(2.75,-.25),(-2.75,.25)):
            (J,d,w), = correction(error)
            self.assertTrue((w>0).all())
            np.testing.assert_allclose(J@np.full(len(v),goal),d,atol=1.e-7)
        self.assertEqual(correction(3.1),[])
        self.assertEqual(correction(2.8,(v+[0.,0.,4.],t)),[])
        np.testing.assert_array_equal(obs.z,ref)

    def test_correct_or_already_covering_surface_has_no_correction(self):
        v,t = rectangle()
        view = capture(v,t)
        for q in (v,v+[0.,0.,1.25],1.2*v):
            output,history = retention.retain(v,q,t,lambda:[view],3.)
            np.testing.assert_array_equal(q,output)
            self.assertEqual(history,[dict(lost={'test':0},additionalLocks=0)])
        for fn in (lambda:[],lambda:[view,view]):
            with self.assertRaises(ValueError):
                retention.retain(v,v,t,fn,3.)

    def test_unrelated_patch_and_one_unreferenced_vertex_are_unchanged(self):
        v,t = rectangle()
        v[:,0] *= .45
        store = lambda p:p.astype('f').astype(float)
        v = store(np.vstack([v+[-6.,0.,0.],v+[6.,0.,0.],[[42,0,9]]]))
        t = np.vstack([t,t+4])
        target = v.copy()
        target[:4,0] += 4.
        target[4:,2] += 1.65
        views = [capture(v,t),capture(v,t,yaw=13.,name='oblique')]
        result,records = retention.retain(v,target,t,lambda:views,4.,store=store)
        self.assertGreater(records[0]['lost']['test'],0)
        np.testing.assert_array_equal(result[4:],store(target)[4:])
        for view in views:
            self.assertFalse((view.valid&(view.render(result,t)[0]<0)).any())

    def test_screened_energy_and_unit_independence_on_a_fold(self):
        from clay.strain import operator
        from depth.rays import face_geometry
        v,t = rectangle()
        v = np.vstack([v,[[2.,2.,3.],[4.,5.,4.]]])
        t = np.vstack([t,[[0,1,4],[1,4,5]]])
        G,mass = operator(v,t)
        L = G.T@sparse.diags(face_geometry(v,t)[1].repeat(2))@G
        B = sparse.diags(mass)+3.**2*L
        expected = B.T@sparse.diags(1./mass)@B
        proposal = v+np.random.default_rng(108).uniform(-1.,1.,size=v.shape)
        live = np.array([True,False,True,True,False,True])
        answers = []
        for m in (1.,.001,100.):
            A,active = retention.operator(v*m,t,3.*m)
            self.assertTrue(active.all())
            np.testing.assert_allclose(A.toarray()/m**2,expected.toarray(),atol=1.e-10)
            actual = retention.extend(v*m,proposal*m,A,live)/m
            np.testing.assert_allclose(actual[~live],v[~live])
            np.testing.assert_allclose((expected@(actual-proposal))[live],0,atol=1.e-10)
            answers.append(actual)
        np.testing.assert_allclose(answers,[answers[0]]*3,atol=1.e-12)
        with self.assertRaises(ValueError):
            retention.operator(v,[[0,1,1]],1.)

    def test_occluded_lower_surface_is_not_a_coverage_constraint(self):
        v,t = rectangle()
        stacked = np.vstack([v,v+[0.,0.,5.]])
        face = np.vstack([t,t+4])
        view = capture(stacked,face)
        shift = stacked.copy()
        shift[:4,0] += 12.
        actual,h = retention.retain(stacked,shift,face,lambda:[view],2.)
        np.testing.assert_array_equal(actual,shift)
        self.assertEqual(len(h),1)


class EnvelopeTest(unittest.TestCase):
    def test_correct_outline_never_moves_and_excess_pushes_inward(self):
        v,t = rectangle()
        view = capture(v,t)
        maps = fusion.basis(np.tile([1.,0.,0.],(len(v),1)))
        area = np.ones(len(v))
        def constraints(q):
            return list(envelope.rows(view,q,t,maps,area,area,reach=10.,width=2.))
        self.assertEqual(constraints(v),[])
        outside = v+[4.,0.,0.]
        rows = constraints(outside)
        self.assertGreaterEqual(len(rows),2)
        for B,d,w in rows:
            self.assertLess(np.sum(B.T@(w*d)),0.)
        with self.assertRaises(ValueError):
            list(envelope.rows(view,v,t,maps,area,area*2,reach=2.,width=1.))

    def test_lost_rays_restore_their_own_patch_after_storage(self):
        v,t = rectangle()
        v[:,0] *= .45
        def store(p):
            return p.astype('f').astype(float)
        vertices = store(np.vstack([v+[-6.,0.,0.],v+[6.,0.,0.]]))
        faces = np.vstack([t,t+4])
        view = capture(vertices,faces)
        trial = vertices.copy()
        trial[:4,0] += 4.
        trial[4:,2] += 2.
        result,steps = envelope.retain(vertices,trial,faces,lambda:[view],4.,store=store)
        self.assertGreater(steps[0]['lost']['test'],0)
        self.assertEqual(steps[-1]['lost']['test'],0)
        np.testing.assert_array_equal(result[4:],store(trial)[4:])
        self.assertFalse(np.any(view.valid & (view.render(result,faces)[0]<0)))
        back,log = envelope.retain(vertices,trial,faces,lambda:[view],4.,passes=1)
        self.assertTrue(log[-1]['rejected'])
        np.testing.assert_array_equal(back,vertices)

    def test_diagonal_distance_does_not_jump_across_an_occluder(self):
        v,t = rectangle()
        graph = envelope.edge_graph(v,t)
        s = sparse.csgraph.dijkstra(graph,directed=False,indices=[0],min_only=True)
        self.assertAlmostEqual(s[2],np.linalg.norm(v[0]-v[2]))


if __name__=='__main__':
    unittest.main()
