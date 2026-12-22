"""Provider-free capture planning, source binding and isolation."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parents[1]/"proof/83-body"
with patch.object(sys,"path",[str(HERE),*sys.path]):
    import h3_orbit as orbit
    import h3_session
    import h3_turn
    from h3_brief import Appearance, brief
    from h3_angles import bilateral, assess, range_axes, rotation_check
    from h3_block import axes


class Cameras(unittest.TestCase):
    def setUp(self):
        self.cast=json.loads((HERE/"orla-orbit.json").read_bytes())

    def test_landmark_origin_survives_json_scale_conversion(self):
        from dataclasses import replace
        with patch.object(sys,"path",[str(HERE),*sys.path]):
            from h3_cameras import Camera, Reading, View, centres
        y,x = np.mgrid[-18:19,-18:19]
        mask = x*x+y*y<225
        z = np.where(mask,.12,0.).astype('f')
        normal = np.zeros((*mask.shape,3),'f')
        normal[mask,2] = 1.
        original = Camera(np.eye(3),np.float64(473.217),[18,18,0])
        view = View('Front',original,z,mask,normal,foreground=mask)
        joints = np.tile([21.25,17.1,1.],(70,1))
        photo = Reading(view,None,joints,dict(span=1.71))
        restored = Camera(**json.loads(json.dumps(original.record())))
        self.assertIs(type(restored.scale),float)
        np.testing.assert_array_equal(centres(photo),centres(
            replace(photo,view=replace(view,camera=restored))))

    def test_check_cameras_exclude_aliases_of_fitted_photographs(self):
        with patch.object(sys,"path",[str(HERE),*sys.path]):
            from h3_hold import common
        rec = dict(sequence=dict(control=["Check"]),subject="example",span=1.,units="m",
                   inputs=dict(front="a",side="b"),
                   frames=[dict(name="Front",job="front",used=True),
                           dict(name="Check",job="side",used=False)])
        self.assertEqual(common(rec)["inputs"],dict(side="b"))
        with self.assertRaises(ValueError):
            common(dict(rec,inputs=dict(front="b",side="b")))
        rec["frames"][-1]["used"]=True
        with self.assertRaises(ValueError):
            common(rec)

    def test_map_return_is_complete_before_publication_and_never_replaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            incoming=dest/"download"
            incoming.mkdir()
            (dest/"image.png").write_bytes(b"photo")
            maps=incoming/"fields.npz"
            maps.write_bytes(b"complete")
            record=incoming/"fields.json"
            def receive():
                h3_session.install_return(dest, ["fields.json","fields.npz"], "maps", "view", incoming)
            def sign():
                record.write_text(json.dumps({"sha256":h3_session.digest(maps),
                                              "image":h3_session.digest(dest/"image.png")}))
            sign()
            maps.write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError,"mismatch"):
                receive()
            self.assertFalse((dest/"fields.npz").exists())
            self.assertFalse((dest/"fields.json").exists())
            maps.write_bytes(b"complete")
            receive()
            receive()
            self.assertEqual((dest/"fields.json").read_bytes(),record.read_bytes())
            maps.unlink()
            record.unlink()
            maps.write_bytes(b"replacement")
            sign()
            with self.assertRaisesRegex(ValueError,"refusing to replace"):
                receive()
            self.assertEqual((dest/"fields.npz").read_bytes(),b"complete")

    def test_selected_originals_and_worker_match_the_planning_view(self):
        with patch.object(sys,"path",[str(HERE),*sys.path]):
            for name in orbit.ORDER:
                if name in ("front","rear"):
                    continue
                job="capture48_clean_"+name
                row=orbit.plan(dict(self.cast,selection={name:job}))[orbit.ORDER.index(name)]
                self.assertEqual(row["spec"],json.loads(json.dumps(h3_turn.prescribed(job))))
        with self.assertRaises(ValueError):
            orbit.plan(self.cast,{})
        with self.assertRaises(ValueError):
            orbit.plan(dict(self.cast,order=['front']*10))
        with self.assertRaises(ValueError):
            brief("unknown")

    def test_fresh_subject_is_independent_of_orla(self):
        new=dict(id="example",heightMetres=1.86,front=dict(job="examplefront",sha256="b"*64),
                 appearance=dict(pronoun="his",subject="person",markings="complexion",coverage="lower"))
        photos=orbit.plan(new)
        self.assertEqual(sum(r["reuse"] for r in photos),1)
        for r in photos[1:]:
            self.assertEqual(r["inputs"],{"examplefront.png":"b"*64})
            text=r["spec"]["prompt"]
            self.assertNotRegex(text,r"\bher\b|areola|nipple|Orla|freckles")
            self.assertEqual(text.count("cobalt"),1)
        with self.assertRaises(ValueError):
            Appearance(pronoun="invalid")

    def test_guide_is_bound_to_view_and_graph(self):
        key="shot_orla_high_guide"
        row=orbit.attempt(self.cast,key)
        self.assertEqual(row["view"],"high")
        self.assertEqual(row["spec"]["guides"],["blend48.png",key+"_rays.png"])
        receipt=dict(variant=key,study=row["spec"],inputs=row["inputs"],size=list(orbit.SIZE),seed=orbit.EDIT_SEED)
        orbit.check_receipt(row,receipt)
        for wrong in (dict(inputs={}),dict(seed=42),dict(variant="shot_other_high_guide"),
                      dict(study=dict(row["spec"],guides=list(reversed(row["spec"]["guides"]))))):
            with self.assertRaises(ValueError):
                orbit.check_receipt(row,dict(receipt,**wrong))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in row["inputs"]:
                (root/name).write_bytes(name.encode())
            with self.assertRaises(ValueError):
                orbit.worker(row,root)
            files={name:orbit.digest(root/name) for name in row["inputs"]}
            self.assertEqual(orbit.worker(dict(row,inputs=files),root),row["spec"])

    def test_intermediate_camera_binds_each_neighbour_in_order(self):
        key="shot_orla_right135_between"
        cast=dict(self.cast,attempts={key:"right135"},between=[key])
        row=orbit.attempt(cast,key)
        self.assertEqual(row["spec"]["guides"],["capture48_right.png","capture48_rear4.png"])
        self.assertEqual(row["spec"]["anchors"],[cast["profile"]["sha256"],cast["rear"]["sha256"]])
        self.assertNotIn("anchor",row["spec"])
        self.assertEqual(row["spec"]["prompt"].count("cobalt"),1)
        with self.assertRaises(ValueError):
            orbit.attempt(dict(cast,rigid=[key]),key)
        with self.assertRaises(ValueError):
            orbit.attempt(dict(cast,profile=cast["rear"]),key)

    def test_ineligible_transfers_are_blocked_before_connecting(self):
        with patch.object(h3_session,"ROOT",h3_session.ORBIT),patch.object(h3_session,"verify") as verify:
            for action,items in (("upload",[]),("form",[]),("submit",["shot_someone_left"]),
                                 ("geometry",["portrait48"]),("collect",["../file"]),
                                 ("tiles",["portrait48"]),("regions",["blend48","blend48"])):
                with self.assertRaises(ValueError):
                    h3_session.connect(action,items)
            verify.assert_not_called()
            start=datetime.now(timezone.utc)
            limit=h3_session.remaining_deadline(start,.59)
            self.assertLessEqual(limit-start,timedelta(hours=7/.615))
            self.assertEqual(h3_session.lease(start,start),start+timedelta(hours=2))

    def test_supplementary_boxes_use_the_original_image_bounds(self):
        with patch.object(sys,"path",[str(HERE),*sys.path]):
            from h3_sensors import boxes
        pose=np.zeros((63,3))
        pose[42:63,:2]=[.99,.65]
        pose[13:21,:2]=[.49,.97]
        got=boxes((5632,8448),pose)
        self.assertEqual(set(got),{"_head","_hand","_other","_footA","_footB"})
        self.assertEqual(got["_other"][2],5632)
        self.assertEqual(got["_footA"][3],8448)
        for x,y,r,b in got.values():
            self.assertTrue(0<=x<r<=5632 and 0<=y<b<=8448)
            self.assertEqual(4*(r-x),3*(b-y))

    def test_native_sampling_uses_pixel_centres_and_only_compatible_normals(self):
        with patch.object(sys,"path",[str(HERE),str(HERE.parents[1]/"pipeline"),*sys.path]):
            from h3_local_relief import coordinates,improve
        tile,u,v=coordinates([8,6,24,30],(24,16),(40,32),(32,40))
        y,x=np.indices((40,32))
        np.testing.assert_array_equal(x[tile]-8,u)
        np.testing.assert_array_equal(y[tile]-6,v)
        normal=np.zeros((80,80,3),'f')
        normal[:,:,2]=1.
        original=normal.copy()
        local=normal[:60,:60].copy()
        local[28:31,26:33,0]=.4
        valid=np.ones((80,80),bool)
        valid[:40]=False
        depth=np.ones((60,60),'f')
        def transfer():
            return improve(normal,valid,local,depth,[10,10,70,70],(80,80))
        self.assertGreater(transfer()['samples'],0)
        self.assertGreater(normal[40,39,0],.1)
        np.testing.assert_array_equal(normal[:40],original[:40])
        np.testing.assert_array_equal(normal[70:],original[70:])
        local[:,:,2]=-1.
        self.assertEqual(transfer()['samples'],0)

    def test_iris_recovery_does_not_close_bright_or_unsupported_openings(self):
        with patch.object(sys,"path",[str(HERE),str(HERE.parents[1]/"pipeline"),*sys.path]):
            from h3_local_relief import enclosed
        m=np.ones((64,64),bool)
        rgb=np.full((64,64,3),79,'uint8')
        mass=np.ones_like(m,dtype='f')
        for x in (0,10,20,30):
            m[20:26,x:x+6]=False
        rgb[20:26,20:26]=243
        mass[20:26,30:36]=.3
        fixed=enclosed(m,mass,rgb,2)
        self.assertEqual([bool(fixed[22,k]) for k in (3,13,23,33)],[False,True,False,False])

    def test_subset_histograms_match_explicit_area_with_global_veto(self):
        with patch.object(sys,"path",[str(HERE),str(HERE.parents[1]/"pipeline"),*sys.path]):
            from h3_choice import pack,enumerate_sets,frontier
        area=np.array([.1,.2,.3,.4])
        only=np.array([[True,False,True,False],[False,True,True,False],[True,True,False,True]])
        veto=np.array([True,False,False,False])
        code=pack(only)
        score=enumerate_sets(dict(all=area>0),area,code,veto,code,code,3)["all"]
        for mask in range(8):
            use=only[(mask&np.array([1,2,4]))>0].sum(axis=0)
            self.assertAlmostEqual(score[mask,2],area[(use>0)&~veto].sum())
            self.assertAlmostEqual(score[mask,3],area[(use>1)&~veto].sum())
        best=frontier(["Front","Rear","Side"],score)
        self.assertEqual(best["2"]["colour"]["views"],["Front","Side"])

    def test_standard_guide_is_grey_and_unmodified(self):
        with patch.object(sys,"path",[str(HERE),str(HERE.parents[1]/"pipeline"),*sys.path]):
            from h3_projection import standard_body, guide
            import base
            body = standard_body()
            points,_,q,_,groups = base.obj(base.T/'base.obj')
            ids = np.unique(q[groups['body']])
            np.testing.assert_array_equal(body.xyz,points[ids])
            sample = np.asarray(guide(body,[], 'high',width=192,grey=True))
            self.assertEqual(np.ptp(sample,axis=2).max(),0)
            self.assertGreater(np.ptp(sample),50)
        planned = orbit.attempt(self.cast,'shot_orla_high_standard')
        control = orbit.attempt(self.cast,'shot_orla_high_camera')
        self.assertEqual(planned['spec']['prompt'],control['spec']['prompt'])
        self.assertEqual(planned['spec']['guides'][1],control['spec']['guides'][1])
        self.assertNotEqual(planned['spec']['guides'][0],control['spec']['guides'][0])

    def test_stock_camera_does_not_transfer_joint_positions(self):
        test = orbit.attempt(self.cast,'shot_orla_right135_frame')
        control = orbit.attempt(self.cast,'shot_orla_right135_standard')
        self.assertEqual(list(test['inputs'].values()),list(control['inputs'].values()))
        self.assertEqual(test['spec']['seed'],control['spec']['seed'])
        prompt = test['spec']['prompt']
        self.assertEqual(prompt.count("cobalt"),1)
        self.assertNotIn("Subject 2",prompt)
        self.assertIn("camera angle in <Picture 1>",prompt)
        self.assertIn("person in <Picture 2>",prompt)
        with self.assertRaises(ValueError):
            brief("right135",frame=True)

    def test_short_turn_uses_only_the_pinned_rear(self):
        for side in ('left','right'):
            name='shot_orla_'+side+'135_back'
            row=orbit.attempt(self.cast,name)
            self.assertEqual(row["inputs"],{"capture48_rear4.png":self.cast['rear']['sha256']})
            self.assertEqual(row['spec']['anchor'],self.cast['rear']['sha256'])
            self.assertEqual(row['spec']['prompt'].count('cobalt'),1)
            self.assertIn('45 degrees towards image '+side,row['spec']['prompt'])
            self.assertEqual(abs(row['spec']['angle'][0]),135)
            self.assertNotEqual(row["spec"]["seed"],orbit.EDIT_SEED)
        with self.assertRaises(ValueError):
            orbit.attempt(dict(self.cast,fromRear=['shot_orla_left_pivot']),'shot_orla_left_pivot')

    def test_bilateral_sign_and_elevation_without_requested_pose(self):
        body=np.zeros((63,3))
        for i,j,span,y in [(5,6,.22,.2),(7,8,.31,.4),(62,41,.45,.5),(13,14,.1,.95)]:
            body[[i,j]]=[[span/2,y,0],[-span/2,y,0]]
        body[[0,15,18],2]=.12
        def capture(yaw,tilt,zoom=300):
            return (body@axes(yaw,tilt).T)*zoom+[320,40,0]
        front=capture(0,0)
        for yaw,tilt in [(45,35),(-135,-35),(-90,0),(90,0),(135,5),(-40,10)]:
            result=bilateral(front,capture(yaw,tilt,501))
            self.assertEqual([result["yaw"],result["pitch"]],[yaw,tilt])
        self.assertIsNone(bilateral(front,capture(180,0))["pitch"])
        wrong=assess(dict(camera=dict(target=[90,0]),joints=capture(-90,0)),dict(joints=front))
        self.assertEqual(wrong["status"],"Wrong direction")
        mixed=capture(-90,0)
        mixed[0]=capture(90,0)[0]
        self.assertEqual(bilateral(front,mixed)["status"],"Head and feet differ")

    def test_turning_only_the_head_is_not_a_profile(self):
        front = np.zeros((63,3))
        front[[1,3,5,7,62],0] = [.04,.08,.23,.33,.41]
        head = front.copy()
        head[:5,0] *= .04
        self.assertEqual(rotation_check(front,head)['status'],'Head only')
        self.assertEqual(rotation_check(front,front-head)['status'],'Body only')
        for angle in [0,45,90,135,180]:
            obs = front*np.cos(np.deg2rad(angle))
            self.assertEqual(rotation_check(front,obs)['status'],'Consistent spans')

    def test_soft_pigment_cannot_cut_a_hole_or_close_an_arm_gap(self):
        with patch.object(sys,"path",[str(HERE),*sys.path]):
            from h3_outline import silhouette
        rgb = np.full((300,200,3),235,np.uint8)
        rgb[20:280,40:160] = (231,176,145)
        rgb[50:104,73:127] = (159,154,158)
        rgb[50:53,73:127] = (205,189,204)
        rgb[54:100,77:123] = (47,71,190)
        rgb[90:150,132:147] = 235
        self.assertFalse(silhouette(rgb,legacy=True)[65,81])
        result = silhouette(rgb)
        self.assertTrue(result[50:104,73:127].all())
        self.assertFalse(result[90:150,132:147].any())

    def test_registered_mask_error_counts_both_directions(self):
        with patch.object(sys,"path",[str(HERE),*sys.path]):
            from h3_outline import outline_error
        a = np.zeros((120,100),bool)
        a[25:100,18:64] = True
        b = np.roll(a,5,axis=1)
        self.assertEqual(outline_error(a,a)['p90Px'],0)
        self.assertEqual(outline_error(a,b),outline_error(b,a))
        self.assertEqual(outline_error(a,b)['p90Px'],5)
        with self.assertRaises(ValueError):
            outline_error(a, a&False)

    def test_top_sample_is_independent_of_the_leg_fold(self):
        with patch.object(sys,"path",[str(HERE),*sys.path]):
            from h3_profile import top_boundary
        opaque=np.zeros((250,200),bool)
        self.assertFalse(top_boundary(opaque).any())
        opaque[30:100,12:188]=True
        opaque[160:223,40:160]=True
        y,x=np.nonzero(top_boundary(opaque))
        self.assertGreater(len(y),50)
        self.assertEqual(y.min(),160)
        self.assertLess(y.max(),164)
        self.assertGreater(x.min(),50)
        self.assertLess(x.max(),150)

    def test_range_axes_require_separate_visible_wrists(self):
        body=np.zeros((63,3))
        body[[5,6],1]=-.45
        body[[13,14],1]=.45
        body[62,0]=.24
        body[41,0]=-.24
        for yaw,tilt in [(45,35),(-135,-35),(180,0)]:
            p=body@axes(yaw,tilt).T
            pose=np.c_[p[:,:2]*.8+.5,np.ones(len(p))]
            field=np.zeros((120,120,3))
            for idx in (5,6,13,14,62,41):
                x,y=np.rint(pose[idx,:2]*120).astype(int)
                field[y-2:y+3,x-2:x+3]=p[idx]*[1,1,-1]+[0,0,2]
            result=range_axes(field,pose)
            self.assertAlmostEqual(result["pitch"],tilt)
            self.assertAlmostEqual((result["yaw"]-yaw+180)%360-180,0)
            pose[62]=pose[41]
            self.assertIsNone(range_axes(field,pose)["yaw"])
