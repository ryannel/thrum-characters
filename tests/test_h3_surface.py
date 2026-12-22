"""Synthetic, fully offline controls for the photographic surface adapters."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np


FOLDER=Path(__file__).resolve().parents[1]/'proof'/'83-body'
with patch.object(sys,'path',[str(FOLDER),str(FOLDER.parents[1]/'pipeline'),*sys.path]):
    import h3_distal as distal
    import h3_regions as regions
    import h3_verify as audit
    import h3_optics as optics
    import h3_refine as refine
    import h3_wrist as wrist
    import h3_motion as motion
    import h3_palm as palm
    import h3_check_regions as local_scores
    import h3_clearance as clearance
    import h3_ground as ground
    import h3_occluded as hidden
    import h3_sole as sole
    import h3_forefoot as toes
    from h3_cameras import Camera, orbit
    from depth.shell import surface
    # The replay imports Phase 2's private study modules. In particular,
    # its likeness.py must never shadow scripts/likeness.py in other tests.
    study = {p.stem for p in (FOLDER.parent/'82-references').glob('*.py')}
    previous = {k: sys.modules.pop(k) for k in study if k in sys.modules}
    try:
        import h3_shortlist as shortlist
    finally:
        for k in study:
            sys.modules.pop(k, None)
        sys.modules.update(previous)


class Clearance(unittest.TestCase):
    def test_cutting_one_surface_with_another_retreats_on_both(self):
        v=np.array([[0,0,0],[.1,0,0],[0,.1,0],[.02,.02,.02],[.02,.02,.04],[.06,.02,.04]],'f')
        f=np.array([[0,1,2],[3,4,5]],'i')
        moved=v.copy()
        moved[3,2]=-.02
        n,mask=clearance.detect(moved,f)
        self.assertEqual(n,1)
        np.testing.assert_array_equal(mask,[True,True])
        out=clearance.clear(v,f,moved)
        self.assertEqual(clearance.detect(out,f)[0],0)
        self.assertGreater(out[3,2],0.)
        np.testing.assert_array_equal(v[:3],out[:3])

    def test_do_not_flag_a_shared_edge_or_a_near_miss(self):
        v=np.array([[0,0,0],[.1,0,0],[0,.1,0],[.1,.1,0],[0,0,.001],[0,.1,.001],[.1,0,.001]],'f')
        t=np.array([[0,1,2],[2,1,3],[4,5,6]],'i')
        self.assertEqual(clearance.detect(v,t)[0],0)
        with self.assertRaises(ValueError):
            clearance.detect(v,t+1)

    def test_a_common_corner_does_not_excuse_crossing_the_opposite_edge(self):
        v=np.array([[0,0,0],[.1,0,0],[0,.1,0],[.02,.02,-.02],[.02,.02,.02]],'f')
        f=np.array([[0,1,2],[0,3,4]],'i')
        self.assertEqual(clearance.detect(v,f)[0],1)
        v[3,0]=-.09
        self.assertEqual(clearance.detect(v,f)[0],0)


class LocalFit(unittest.TestCase):
    def test_reflection_and_leave_one_out_mapping(self):
        x,y=np.mgrid[-4:5,-3:4]
        p=np.column_stack([x.ravel(),y.ravel()])*5.
        q=p*[-1.,1.]+[310.,24.]
        fn,r,errors=palm.pairs(p,q)
        np.testing.assert_allclose(fn(p),q,atol=1.e-6)
        np.testing.assert_allclose(r,np.diag([-1.,1.]),atol=1.e-6)
        self.assertLess(errors['worstMm'],1.e-5)
        with self.assertRaises(ValueError):
            palm.pairs(p,p)
        with self.assertRaises(ValueError):
            palm.pairs(p[:3],q[:3])
        q[3]+=55
        with self.assertRaises(ValueError):
            palm.pairs(p,q)

    def test_surface_lock_changes_only_the_hidden_side(self):
        grid=np.mgrid[-13:14,-13:14,-13:14].astype('f')*.002
        s=(grid**2).sum(0)-.022**2
        v,t=surface.exterior(s,np.array([-.026,-.026,-.026]),.002,blur=0.)
        v=v.astype('f').astype(float)
        normals=surface.normals(v,t)
        n=normals.copy()
        n[:,0]+=.16
        weight=np.ones(len(n))
        after,report=palm.solve(v,t,weight,(normals,weight),(n,weight),protect='surface')
        a,b,c=v[t.T]
        fixed=t[np.cross(b-a,c-a)[:,2]>=0].ravel()
        np.testing.assert_array_equal(after[fixed],v[fixed])
        np.testing.assert_array_equal(after[:,:2],v[:,:2])
        self.assertTrue(np.any(after[:,2]!=v[:,2]))
        self.assertGreater(report['movementMm'][-1],0.)
        self.assertTrue(surface.topology(after,t)['closed'])

    def test_patch_ring_contains_all_triangles_incident_on_changed_point(self):
        t=np.array([[0,1,2],[1,3,2],[1,4,3],[3,4,5]])
        ids,sub=palm.patch(t,np.array([0.,1.,0.,0.,0.,0.]))
        np.testing.assert_array_equal(ids[sub],t[:3])
        with self.assertRaises(ValueError):
            palm.patch(t,np.zeros(6))

    def test_missing_region_is_not_a_perfect_score(self):
        p=SimpleNamespace(view=SimpleNamespace(z=np.zeros((100,90)),camera=SimpleNamespace(scale=60.)),
                          joints=np.zeros((63,3)))
        p.joints[1:3]=[[35.,10.,1.],[42.,10.,1.]]
        windows=local_scores.windows(p)
        self.assertTrue(windows['face'][10,38])
        self.assertFalse(windows['hands'].any() or windows['feet'].any())
        with self.assertRaises(ValueError):
            palm.Sensor(dict(used=False))


class Forearms(unittest.TestCase):
    def setUp(self):
        size=(128,100)
        self.view=SimpleNamespace(z=np.full(size,.04),valid=np.ones(size,bool),
                                  camera=Camera(np.eye(3),200.,[50.,50.,0.]))
        self.p=np.tile([0.,0.,0.],(12,1))
        self.p[[0,2,10]]=[[30.,10.,0.],[30.,60.,0.],[30.,112.,0.]]
        self.radius=np.full(len(self.p),.04)

    def test_far_and_missing_joints_cannot_supply_a_depth_change(self):
        w=np.zeros((12,3))
        w[1,2]=.1
        w[2,0]=.12
        xy=self.view.camera.project(w)[:,:2]
        confidence=np.ones(12)
        confidence[4]=.2
        xy[3,0]+=20.
        _,error,ok=motion.measurements(self.view,w,self.radius,(xy,confidence))
        self.assertEqual(list(ok[:5]),[False,True,True,False,False])
        self.assertAlmostEqual(error[1,2],-.1)
        self.assertAlmostEqual(error[3,0],.1)

    def test_forearm_tapers_and_preserves_original_shoulder(self):
        valid=np.zeros(12,bool)
        valid[[0,2,10]]=1
        error=np.tile([0.,0.,.03],(12,1))
        d=motion.displacement(self.view,self.p,self.radius,error,valid,['forearms'])
        self.assertEqual(d[30,30,2],0.)
        self.assertLess(d[45,30,2],d[60,30,2])
        self.assertAlmostEqual(d[60,30,2],.03)
        self.assertAlmostEqual(d[81,30,2],.03)
        self.assertEqual(d[81,90,2],0.)
        with self.assertRaises(ValueError):
            motion.align(self.view,self.p,self.radius,error,valid,depth=1.1)


class Hands(unittest.TestCase):
    def test_partial_splits_retain_winding_and_shared_edges(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],'f')
        f=np.array([[0,2,1],[0,1,3],[1,2,3],[0,3,2]],'i')
        for code in range(1,16):
            mask=(np.arange(4).astype('i')[:,None]==np.flatnonzero([code>>k&1 for k in range(4)])).any(axis=1)
            p,t=refine.split(v,f,mask)
            check=surface.topology(p,t)
            self.assertTrue(check['closed'])
            self.assertEqual(check['euler'],2)
            self.assertAlmostEqual(check['volume'],1/6)
            np.testing.assert_array_equal(p[:len(v)],v)

    def test_wrist_transition_uses_oriented_shared_loops(self):
        grid=np.mgrid[-16:17,-12:13,-12:13].astype('f')*.004
        x,y,z=grid
        s=x*x*.3+y*y+z*z-.028**2
        v,t=surface.exterior(s,np.array([-.064,-.048,-.048]),.004,blur=0.)
        core=wrist.trim(v.astype(float),t,-.021,body=True,reach=.08)
        a,b=surface.subdivide(v,t)
        hand=wrist.trim(a.astype(float),b,.019)
        p,f=wrist.connect(core,hand)
        self.assertTrue(surface.topology(p,f)['closed'])
        self.assertEqual(surface.topology(p,f)['euler'],2)
        np.testing.assert_array_equal(p[:len(core[0])][core[0][:,0]<-.035],
                                      core[0][core[0][:,0]<-.035])

    def test_partial_grid_preserves_physical_coordinates(self):
        y,x = np.mgrid[:8,:12]
        values = np.float32(x+3*y)
        u = distal.axis_samples(12,[(3.2,6.1)],4)
        self.assertTrue(np.all(np.diff(u)>0))
        self.assertTrue(np.isin(np.arange(12),u).all())
        self.assertEqual(len(u),12+4*3)
        new = distal.interpolate(values,1,u)
        np.testing.assert_allclose(new,u[None,:]+3*np.arange(8)[:,None])
        v = distal.axis_samples(8,[(2,3),(3.1,4.1)],2)
        np.testing.assert_allclose(distal.interpolate(new,0,v),u[None,:]+3*v[:,None])

    def test_gaps_must_reach_exterior_and_have_both_fingers(self):
        m=np.zeros((80,80),bool)
        m[45:56,7:63]=True
        p=np.zeros((21,2))
        for i in range(5):
            x=10+i*12
            m[18:46,x-3:x+4]=True
            p[4*i:4*i+4]=[[x,k] for k in (22,30,38,46)]
        self.assertEqual(regions.gaps(m,p)['gaps'],[True]*4)
        m[18:21,10:22]=True
        m[17:40,55:62]=False
        self.assertEqual(regions.gaps(m,p)['gaps'],[False,True,True,False])
        with self.assertRaises(ValueError):
            regions.gaps(m,p[:19])

    def test_reject_foreshortened_front(self):
        f=SimpleNamespace(camera=Camera(np.eye(3),50.,[22,20,0]),z=np.ones((41,45)))
        with self.assertRaisesRegex(ValueError,"forearm"):
            distal.Hands(f,np.ones((63,3)))
        with self.assertRaisesRegex(ValueError,"detections"):
            distal.Hands(f,np.ones((64,3)))


class Lens(unittest.TestCase):
    def test_pinhole_vs_orthographic_on_independent_blocks(self):
        y,x = np.mgrid[:113,:121]
        z = 2.+.003*x+.1*np.sin(y/7.)
        cloud = np.stack(((x-56.2)*z/290.,(y-54.9)*z/290.,z),axis=2)
        check=optics.fit(cloud,z>0.)
        self.assertAlmostEqual(check["perspective"]["f"],290.)
        self.assertLess(check["perspective"]["p90"],1.e-7)
        self.assertGreater(check["parallel"]["median"],1.)
        with self.assertRaises(ValueError):
            optics.fit(cloud,z<0.)

    def test_epipolar_error_keeps_depth_inside_possible_subject(self):
        front=optics.Portrait(np.eye(3),85,[85,85,0],[84.5,84.5],.4)
        other=optics.Portrait(orbit(65,0),91,[89,86,-.2],[84.5,84.5],.32)
        world=np.array([[.03,.22,.11],[.03,.22,.7]])
        a,b=[k.project(world)[:,:2] for k in (front,other)]
        d=optics.epipolar(front,other,a,b)
        self.assertLess(d[0],1.e-12)
        self.assertGreater(d[1],.2)


class LowerLegs(unittest.TestCase):
    def test_change_hidden_sheet_with_an_immutable_first_hit(self):
        from sculpt.surface import Surface
        v=np.array([[-.1,-.1,.01],[.1,-.1,.01],[0,.1,.01],
                    [-.04,-.05,-.02],[.04,-.05,-.02],[0,.06,-.02]],'f').astype(float)
        t=np.array([[0,1,2],[3,4,5]],'i')
        m=Surface(v,t,np.zeros(6))
        views=[('first',Camera(np.eye(3),400,[55,55,0]),(111,111))]
        expected,seen=hidden.witness(m,views)
        self.assertEqual(list(seen),[True]*3+[False]*3)
        after=v.copy()
        after[3:,2]+=.01
        candidate,log=hidden.coasts(m,after,views,seen)
        self.assertEqual(hidden.witness(candidate,views)[0],expected)
        self.assertEqual(log,[{}])
        self.assertFalse(np.array_equal(v,candidate.xyz))
        after[3:,0]+=.09
        candidate,log=hidden.coasts(m,after,views,seen)
        self.assertTrue(log[0])
        self.assertEqual(hidden.witness(candidate,views)[0],expected)
        after[0,1]+=.003
        with self.assertRaises(ValueError):
            hidden.coasts(m,after,views,seen)

    def test_local_pose_keeps_pivot_and_excludes_check_or_repeated_photo(self):
        lens=optics.Portrait(np.eye(3),420,[300,400,.03],[299.5,399.5],.26)
        pivot=np.array([.1,-.76,-.12])
        posed=sole.ankle_pose(lens,pivot,np.array([.12,-.19,.2,.08,4.,5.]))
        np.testing.assert_allclose((posed.project(pivot)-lens.project(pivot))[:2],[4.,5.])
        source=dict(frames=[dict(name='Low',job='trial',used=False)])
        row=dict(closure=dict(control=['Check']),frames=[dict(name='Check',job='test',used=False)])
        self.assertTrue(sole.added(row,source)['used'])
        self.assertFalse(source['frames'][0]['used'])
        row['frames'][0]['job']='trial'
        with self.assertRaises(ValueError):
            sole.added(row,source)
        row['frames'][0].update(name='Before',used=True)
        with self.assertRaises(ValueError):
            sole.added(row,source)

    def test_check_landmarks_cannot_shift_triangulation(self):
        cams=[optics.Portrait(orbit(y,0),620,[304,500,.03],[300,512],.32)
              for y in (0,-45,180,90)]
        xyz=np.array([[i*x,y,z] for i in (-1,1) for x,y,z in
                      ((.07,-.71,-.1),(.08,-.82,.12),(.12,-.81,.08),(.07,-.82,-.12))])
        points=[]
        for cam in cams:
            joints=np.zeros((63,2))
            joints[ground.FEET]=cam.project(xyz)[:,:2]
            points.append(dict(joints=joints))
        points[3]['joints']+=np.array([60.,20.])
        actual,d=ground.solve(points,cams,3)
        np.testing.assert_allclose(actual,xyz,atol=1.e-6)
        self.assertGreater(np.linalg.norm(d[-1],axis=1).min(),.1)
        with self.assertRaises(ValueError):
            ground.solve(points,cams,2)

    def test_depth_datum_excludes_the_toe_windows(self):
        from sculpt.surface import Surface
        cam=Camera(np.eye(3),400,[70,-180,0])
        v=np.array([[-.1,-.54,0],[.1,-.54,0],[-.1,-.67,0],[.1,-.67,0]])
        mesh=Surface(v,np.array([[0,2,1],[2,3,1]]),np.zeros(4))
        z=np.full((120,140),-.022)
        z[60:]=.18
        view=SimpleNamespace(z=z,camera=cam,valid=z<1,normal=np.ones((*z.shape,3)))
        with patch.object(local_scores,'windows',return_value={'feet':z>0}):
            observed=ground.gauge(SimpleNamespace(view=view),mesh)
        self.assertAlmostEqual(observed['offset'],.022)
        self.assertEqual(observed['mad'],0.)
        with patch.object(local_scores,'windows',return_value={'feet':z<1}),self.assertRaises(ValueError):
            ground.gauge(SimpleNamespace(view=view),mesh)

    def test_visible_toe_band_recovers_shift_and_rejects_large_motion(self):
        cam=Camera(np.eye(3),500,[135,100,0])
        s=SimpleNamespace(camera=cam,confidence=np.ones(63),xy=np.zeros((63,2)),
                          mask=np.zeros((160,270),bool))
        s.xy[[15,16,18,19]]=[[180,131],[220,130],[90,131],[50,130]]
        s.mask[118:148,170:232]=True
        np.testing.assert_allclose(toes.placement(s,cam,0,np.roll(s.mask,(0,4),(0,1))),[-4.,0.])
        with self.assertRaises(ValueError):
            toes.placement(s,cam,0,np.roll(s.mask,10,axis=1))
        s.confidence[16]=0
        with self.assertRaises(ValueError):
            toes.zone(s,0)


class IndependentAudit(unittest.TestCase):
    def test_select_nested_winners_and_reject_a_different_family(self):
        order=shortlist.read(shortlist.CONTRACT)['order']
        rank={str(i):dict(outline=[k]) for i,k in enumerate([37,45,61,317,319],3)}
        self.assertEqual(shortlist.shorter(order,rank),
                         ['front','left45','rear','left','right45','high','right'])
        rank['5']['outline']=[55]
        with self.assertRaises(ValueError):
            shortlist.shorter(order,rank)

    def test_shortlist_pin_resolves_the_same_parent_as_the_full_sequence(self):
        study=shortlist.read(shortlist.RESULT)
        self.assertEqual(study['parent'],shortlist.read(shortlist.PIN)['report'])
        self.assertRegex(study['report'],'^[a-f0-9]{64}$')
        self.assertNotEqual(study['report'],study['parent'])

    def test_first_triangle_depth_and_empty_counts_are_separate(self):
        k="a@2"
        frame=dict(count=1,empty=4,first="id",depth="z")
        previous={}
        row=dict(diagnostic=dict(pixels={k:"id"},stage=dict(verified={k:dict(changed=0,filled=0)})))
        audit.preserve(previous,k,frame,row)
        audit.preserve(previous,k,dict(frame),row)
        for change in (dict(first='different'),dict(depth='another'),dict(empty=3)):
            with self.assertRaises(ValueError):
                audit.preserve(previous,k,dict(frame,**change),row)

    def test_audit_rejects_late_views_and_reparenting(self):
        row=dict(sequence=dict(index=1,total=2,control=[]),parent=None,
                 frames=[dict(name='a',used=True),dict(name='b',used=False)],
                 diagnostic=dict(stage=dict(view='a')),inputs=dict(a='x',b='y'))
        audit.verify_prefix(row,1,2,None)
        for row2 in (dict(row,parent='z'),dict(row,inputs=dict(a='x',b='x'))):
            with self.assertRaises(ValueError):
                audit.verify_prefix(row2,1,2,None)
        row['frames'][1]['used']=True
        with self.assertRaises(ValueError):
            audit.verify_prefix(row,1,2,None)
