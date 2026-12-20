"""A profile opening behind a tooth must not generate a protrusion in front."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from lining_section import coverage,bowed_edge,opposite
from lining_visibility import fit as open_fit,preserves,profile_ok,variants,score,opposite_loss
from spread_contact import CHANNELS,contacts_on_blade,freedom,moving
from spread_vowel import acceptable,candidate_score,coordinate
sys.path.insert(0,str(ROOT/'scripts'))
from inspect_speech import occluders


class SpreadSupport(unittest.TestCase):
    def test_linear_spread_retries_accepted_sweeps_without_a_straight_option(self):
        from lining_exchange import coordinate as exchange
        from lining_clearance import channels
        key,arc=channels('E')
        v=np.zeros((4,3))
        p=np.zeros_like(v)
        p[:2,1]=1.
        b=p*[0.,.04,0.]
        source={'Mouth':(v,None,{})}
        def candidate(mesh,rails,pivots,steps,*,require_arc=False):
            return {key:p,arc:b} if require_arc else {key:p}
        with patch('vowel_e.fit',side_effect=candidate) as solve:
            result=exchange(source,[],None)
            self.assertEqual(solve.call_count,2)
            self.assertIs(result[key],p)
            self.assertIs(result[arc],b)
        # A bend on one side suffices. Do not disturb the original pair.
        for baseline in ({},{key:p,arc:b}):
            with patch('vowel_e.fit',return_value=baseline) as solve:
                self.assertIs(exchange(source,[],None),baseline)
                self.assertEqual(solve.call_count,1)
        for rejected in ({},{key:p}):
            with patch('vowel_e.fit',side_effect=[{key:p},rejected]):
                with self.assertRaisesRegex(ValueError,'swing'):
                    exchange(source,[],None)

    def test_separation_axes_cover_parallel_and_coplanar_triangles(self):
        from lining_span import separation
        a=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
        for offset,expected in [([0.,0.,2.],2.),([-3.,0.,0.],2.),([0.,0.,0.],0.)]:
            b=a+offset
            gap,d=separation(a,b)
            self.assertAlmostEqual(float(gap[0]),expected)
            self.assertAlmostEqual(float((b@d[0]).min()-(a@d[0]).max()),expected)

    def test_failure_plane_recovers_room_at_a_swept_cusp(self):
        from types import SimpleNamespace
        from lining_span import planes
        # A strip on the left moves towards a rigid tooth. The proposed
        # unit step intersects it halfway along the motion, although both
        # endpoint triangles are clear. A shorter step must be allowed.
        a=np.array([[0.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        p=np.vstack([a,a+[.5,0.,0.]])
        q=p.copy()
        q[:3,0]+=1.
        field=(q-p)[:,0]
        t=np.arange(6).reshape(2,3)
        guard=SimpleNamespace(points=np.stack([p,q]),faces=t[:1],tri=t,margin=.02,
                              links=np.array([[0,1]]))
        A,b=planes(guard,np.array([[0.],[1.]]),np.ones((1,1),bool),field,field[:,None])
        self.assertTrue((A@np.array([.3])<=b).all())
        self.assertTrue((A@np.array([1.])>b).any())

    def test_lateral_release_never_adds_support_outside_the_moving_strip(self):
        from lining_span import release
        nodes=np.arange(24).reshape(8,3)
        u=np.tile(np.arange(8.)[:,None],(1,3))
        active=np.zeros_like(u)
        active[2:-2]=1.
        motion=np.zeros((*u.shape,3))
        motion[:,:,0]=-active
        zero=np.zeros_like(motion)
        for side in (-1,1):
            rail=(side,None,nodes,u)
            self.assertIsNone(release(rail,zero,active,zero,[]))
            move=release(rail,side*motion,active,zero,[])
            self.assertTrue((side*move[3:5,1,0]>0.).all())
            self.assertFalse(move[active==0.].any())
            self.assertFalse(move[:,:,1:].any())
            np.testing.assert_array_equal(move,release(rail,side*motion,active,zero,[]))

    def test_projected_corner_identifies_which_surface_covers_a_tooth(self):
        # First pixel has a fold in front of enamel. Second has a
        # tongue in front. Lips and gingiva occlude the next two.
        row=lambda *d:np.array([d],float)
        fields={'Teeth': row(1,1,1,1,1), 'Mouth': row(2,2,2,2,3),
                'Face': row(0,0,3,0,0), 'Tongue': row(0,3,0,0,2),
                'Gingiva': row(0,0,0,3,0)}
        result=occluders(fields,2)
        self.assertEqual(result['visibleTongueMm2'],.25)
        self.assertEqual(result['wallOverTeethMm2'],.25)
        self.assertEqual(result['wallOverTongueMm2'],.25)
        self.assertEqual(result['maxWidthMm'],1.)
        self.assertEqual(result['visibleEnamelMm2'],0.)

    def test_tongue_requires_a_longer_sweep_than_the_inner_cheek(self):
        from lining_clearance import channel_paths,channels
        cheek=channels('E')
        def intervals(keys):
            return set(channel_paths(keys,41)[2])
        a,b=intervals(cheek),intervals(CHANNELS)
        self.assertTrue(b-a)
        self.assertEqual(intervals((*cheek,*CHANNELS)),a|b)
        self.assertTrue(any(name=='Speech.30' for name,_ in b-a))

    def test_far_cheek_distinguishes_the_outer_edge_from_a_closed_hole(self):
        blank=np.full((7,11),-10000.)
        lip=blank.copy()
        lip[1:6,1:8]=2.
        lip[2:4,3:5]=-10000.
        lining=blank.copy()
        lining[2,3:10]=3.
        lining[3,1:8]=1.
        fields=dict(Mouth=lining,Face=lip,Teeth=blank,Tongue=blank,Gingiva=blank)
        turn=occluders(fields,2)
        self.assertEqual(turn['wallOverSkinMm2'],.75)
        self.assertEqual(turn['wallPastContourMm2'],.5)
        self.assertEqual(turn['wallAcrossRimMm'],2.5)
        self.assertEqual(turn['wallOverTongueMm2'],0.)
        self.assertEqual(occluders({**fields,'Mouth':blank},2)['wallPastContourMm2'],0.)

    def test_wide_vowel_keeps_unaffected_faces_and_motion(self):
        body=(np.zeros((4,3)),np.zeros((2,3),'i'),{})
        self.assertEqual(open_fit({'Mouth':body},None,None),{})
        self.assertEqual(body[2],{})
        u=np.linspace(20.,32.,24).reshape(-1,3)
        limit=np.ones_like(u)
        limit[2:4]=0.
        motion=np.ones((*u.shape,3))
        motion[6:]=0.
        rail=(-1,None,None,u)
        def replay():return np.stack(list(variants(rail,motion,limit,0)))
        first=replay()
        np.testing.assert_array_equal(first,replay())
        self.assertTrue(first.any())
        self.assertFalse(first[:,2:4].any())
        self.assertFalse(first[:,6:].any())

    def test_reverse_view_separates_skin_blank_and_supported_lining(self):
        # A patch spans half a lip and protrudes on the other half. The
        # fixed wall behind the lower row provides support on that row.
        # Keep projected boundaries between the raster sample points.
        xy=np.array([[-2.,-2.,0.],[2.,-2.,0.],[2.,2.,0.],[-2.,2.,0.]])+[.03,.04,0.]
        quad=np.array([[0,1,2],[0,2,3]])
        for side in (-1,1):
            c,s=np.cos(np.pi/3),np.sin(np.pi/3)
            frame=np.array([[side*c,0.,-side*s],[0.,-1.,0.],[s,0.,c]])
            as_mesh=lambda x:x@frame.T
            lip=as_mesh(xy+[-2.,0.,0.])
            mouth=as_mesh(np.vstack((xy+[0.,0.,2.],xy+[0.,2.,-1.])))
            poses={'Face':(lip,quad),'Mouth':(mouth,np.vstack((quad,quad+4)))}
            rail=(side,None,np.arange(4).reshape(2,2),None)
            read=opposite(poses,rail,np.zeros(3),8,yaw=60.)
            np.testing.assert_array_equal(read(0.),[8.,4.,4.])
            # Behind both surfaces, only the part on blank rays remains.
            np.testing.assert_array_equal(read(as_mesh([0.,0.,-4.])),[0.,4.,2.])
            np.testing.assert_array_equal(read(0.),[8.,4.,4.])
            np.testing.assert_array_equal(poses['Mouth'][0],mouth)

    def test_better_front_cannot_pay_for_a_new_silhouette_wedge(self):
        initial=np.array([[24.,0.,3.],[31.,1.,4.],[21.,9.,5.]])
        clean=initial*.5
        self.assertLess(opposite_loss(initial,clean),opposite_loss(initial,initial))
        for index in (0,1):
            over=clean.copy()
            over[index,1]=initial[index,1]+1./64
            self.assertTrue(np.isinf(opposite_loss(initial,over)))
        # A near-profile opening can legitimately need backing.
        profile=clean.copy()
        profile[2,1]=initial[2,1]+1.
        self.assertTrue(np.isfinite(opposite_loss(initial,profile)))
        self.assertGreater(opposite_loss(initial,profile),opposite_loss(initial,clean))

    def test_lower_area_can_still_hide_a_more_pointed_edge(self):
        example=np.arange(48)[None,:]>=np.array([22,21,20,19,18])[:,None]
        self.assertEqual(bowed_edge(example,8),0.)
        example[2,4:]=True
        self.assertEqual(bowed_edge(example,8),2.)
        self.assertEqual(bowed_edge(~np.ones_like(example),8),0.)
        before=np.array([[4.,34.,6.,0.,0.],[2.,39.,7.,35.,2.]])
        better=before*.75
        self.assertTrue(preserves(before,better))
        for component in (0,2,3,4):
            worse=better.copy()
            worse[1,component]=before[1,component]+.26
            self.assertLess(score(worse),score(before))
            self.assertFalse(preserves(before,worse))

    def test_profile_guard_preserves_a_narrow_start_and_a_closed_corner(self):
        self.assertFalse(profile_ok((0.,4.,0.),(.08,4.,0.)))
        self.assertFalse(profile_ok((0.,4.,0.),(0.,2.,0.)))
        self.assertFalse(profile_ok((0.,2.,0.),(0.,1.95,0.)))
        self.assertFalse(profile_ok((0.,2.,3.),(0.,2.,3.5)))
        self.assertTrue(profile_ok((0.,4.,0.),(0.,3.5,.5)))

    def test_raise_without_changing_a_measured_contour_or_a_missing_fold(self):
        # The tongue can be photographed even if there is no oral rig yet.
        known={'mouth':{'regions':{'tongue':[[x,1.,2.] for x in range(8)]}}}
        self.assertIsNone(coordinate({},None,None,known))
        meshes={k:(np.zeros((4,3)),np.zeros((2,3),int),{}) for k in ('Mouth','Tongue')}
        self.assertIsNone(coordinate(meshes,None,None))
        self.assertFalse(any(m[2] for m in meshes.values()))

    def test_root_attachment_distance_is_along_the_surface(self):
        # A separate sheet lies microns above the fixed root.
        v=np.array([[0,0,0],[1,1,0],[0,2,0],[4,2,0],[15,2,0],
                    [0,0,.001],[1,1,.001],[0,2,.001]],float)
        t=np.array([[0,1,2],[1,2,3],[2,3,4],[5,6,7]])
        weight=freedom(v,t,np.array([True,False,False,False]))
        np.testing.assert_array_equal(weight[:3],0.)
        self.assertGreater(weight[3],0.)
        self.assertLess(weight[3],1.)
        np.testing.assert_array_equal(weight[4:],1.)
        np.testing.assert_array_equal(freedom(v,t,np.zeros(4,bool)),1.)

    def test_safe_endpoints_can_cross_the_gum_between_frames(self):
        t=np.array([[0,1,2]])
        v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        gum=v+[.1,.1,1.]
        rig={k:(v+20,t,{}) for k in ('Teeth','Mouth','Face')}
        rig['Gingiva']=(gum,t,{})
        key,arc=CHANNELS
        q=np.broadcast_to([0.,0.,2.],v.shape)
        rig['Tongue']=(v,t,{key:q})
        for control in (key,arc):
            self.assertTrue(moving(t,{control:q}).all())
        self.assertFalse(moving(t,{'unrelated':q}).any())
        links=np.array([[0,0],[0,1],[1,1]])
        flags=contacts_on_blade(rig,[{},{key:1.}],links,moving(t,rig['Tongue'][2]))
        np.testing.assert_array_equal(flags['Gingiva'][:,0],[False,True,False])
        self.assertFalse(flags['self'].any())
        self.assertFalse(contacts_on_blade(rig,[{}],np.array([[0,0]]),np.zeros(1,bool)))

    def test_mid_sweep_folding_against_a_stationary_section(self):
        p=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        t=np.array([[0,1,2],[3,4,5]])
        v=np.vstack((p,p+[.2,.2,1.]))
        delta=np.zeros_like(v)
        delta[:3,2]=2.
        key=CHANNELS[0]
        rig={k:(v+20,t,{}) for k in ('Teeth','Mouth','Face','Gingiva')}
        rig['Tongue']=(v,t,{key:delta})
        mask=moving(t,{key:delta})
        np.testing.assert_array_equal(mask,[True,False])
        paths=np.array([[0,0],[0,1],[1,1]])
        hits=contacts_on_blade(rig,[{}, {key:1.}],paths,mask)
        np.testing.assert_array_equal(hits['self'][:,0],[False,True,False])

    def test_a_hidden_fold_can_cross_enamel_at_an_angle(self):
        # At zero yaw the narrow visible crest is to the right of
        # the tooth. Turning the camera brings it over the enamel.
        tooth=np.array([[-2.,-3.,0.],[2.,-3.,0.],[0.,3.,0.]])
        tri=np.array([[0,1,2]])
        curtain=tooth*[.35,1.,1.]+[3.,0.,6.]
        base=tooth+[0.,0.,-15.]
        poses={'Teeth':(tooth,tri),'Face':(base,tri),
               'Mouth':(np.vstack((curtain,base-1)),np.vstack((tri,tri+3)))}
        rail=1,None,np.array([[0,1,2]]),None
        rest=np.zeros((1,3,3))
        self.assertEqual(coverage(poses,rail,np.zeros(3))(rest)[0],0.)
        self.assertGreater(coverage(poses,rail,np.zeros(3),yaw=25.)(rest)[0],1.)
        self.assertEqual(coverage(poses,rail,np.zeros(3),yaw=25.)(rest-[0.,0.,8.])[0],0.)
        # A translation along this ray keeps both triangles coincident
        # in the oblique image, despite their separation in depth.
        poses['Tongue']=(tooth+[np.tan(np.radians(25.)),0.,1.],tri)
        blade=coverage(poses,rail,np.zeros(3),yaw=25.,blade=True)(rest)
        self.assertGreater(blade[3],0.)
        self.assertEqual(blade[0],0.)

    def test_preserve_support_and_reject_strain_and_tooth_intrusion(self):
        self.assertFalse(acceptable([(0.,4.),(.07,3.)]))
        self.assertFalse(acceptable([(0.,1.),(0.,3.)]))
        self.assertTrue(acceptable([(0.,4.),(0.,3.)]))
        v=np.array([[0.,0.,0.],[1.,0.,0.]])
        e=np.array([[0,1]])
        n=np.ones(1)
        self.assertIsNone(candidate_score(v,e,n,v*0,lambda q:(0.,.04)))
        self.assertIsNone(candidate_score(v,e,n,-v,lambda q:(0.,0.)))
        self.assertGreater(candidate_score(v,e,n,v,lambda q:(0.,0.))[0],
                           candidate_score(v,e,n,v*0,lambda q:(0.,0.))[0])
