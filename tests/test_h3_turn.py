"""Synthetic, offline checks for the private photographic workflow."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

WORKERS = Path(__file__).resolve().parents[1] / "proof/83-body"
with patch.object(sys, "path", [str(WORKERS), *sys.path]):
    import h3_colour
    import h3
    import h3_quality
    import h3_turn
    import h3_probe
    import h3_panels
    import h3_session
    import pod_spend


class Audit(unittest.TestCase):
    def test_depth_display_ignores_background_and_bad_pointmap_values(self):
        import importlib
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            import h3_publish
            metrics=importlib.import_module("h3_metrics")
        # A grey studio wall with valid-looking normal vectors and extreme
        # negative depth corrupted the entire displayed greyscale.
        rgb=np.full((100,80,3),120,"uint8")
        rgb[10:90,20:60]=[205,160,119]
        rgb[30:44,28:52]=[28,54,170]
        n=np.zeros((100,80,3))
        n[:,:,2]=1.
        z=np.full(rgb.shape[:2],-132.)
        z[10:90,20:60]=np.linspace(1.7,1.9,40)
        z[41,30]=-100.
        z[40,30]=91.
        mask=metrics.subject_range(rgb,z,n)
        self.assertTrue(mask[36,34])
        self.assertFalse(mask[0,0] or mask[41,30] or mask[40,30])
        self.assertAlmostEqual(np.ptp(z[mask]),.2)
        # Neutral purple in the transition should never punch a hole
        # in valid foreground. Real pointmap errors remain excluded.
        rgb[26:34,26:54]=[136,116,142]
        self.assertFalse(metrics.subject_range(rgb,z,n,transition=False)[30,41])
        self.assertTrue(metrics.subject_range(rgb,z,n)[30,41])
        rgb[26:34,26:54]=[216,201,207]
        self.assertFalse(metrics.subject_range(rgb,z,n,transition="dark")[30,41])
        self.assertTrue(metrics.subject_range(rgb,z,n)[30,41])
        self.assertFalse(metrics.subject_range(rgb,z,n)[40,30])
        with self.assertRaises(ValueError):
            metrics.subject_range(rgb,np.zeros_like(z),n)

    def test_single_original_per_camera(self):
        source="a"*64
        spec=[h3_turn.camera_spec(v,"scan48",source) for v in h3_turn.VIEWS if v!="front"]
        self.assertEqual(len({tuple(d["angle"]) for d in spec}),9)
        for d in spec:
            self.assertEqual(d["guides"],["scan48.png"])
            self.assertEqual(d["anchor"],source)
            self.assertEqual(d["size"],(5632,8448))
            self.assertEqual(d["sampler"],"lcm")
            self.assertEqual(h3.job_seed(d),12346)
            self.assertIn("opaque blue",d["prompt"])
            self.assertIn(f'{abs(d["angle"][0])} degrees',d["prompt"])
        for name in ("front","left45"):
            with self.assertRaises(ValueError):
                h3_turn.camera_spec(name,"scan48" if name=="front" else "turn48_rear",source)

    def test_receipt_must_match_the_frozen_camera_separately_from_graph(self):
        name="capture48_left"
        spec=json.loads(json.dumps(h3_turn.prescribed(name)))
        r=dict(study=spec,variant=name,inputs={h3_turn.ANCHOR+".png":h3_turn.ANCHOR_SHA},
               seed=h3.EDIT_SEED,size=list(h3.SIZE))
        h3_turn.verify_camera(name,r)
        for edit in (dict(seed=h3.SEED),dict(inputs={"last.png":h3_turn.ANCHOR_SHA}),
                     dict(study=dict(spec,angle=[45,0])),dict(study=dict(spec,prompt="New view"))):
            with self.assertRaises(ValueError):
                h3_turn.verify_camera(name,dict(r,**edit))

    def test_second_instruction_keeps_the_first_pair_and_one_source(self):
        for view in ("left","left45","rear","right","high","low","left135","right135","right45"):
            d=h3_turn.prescribed("capture48_"+view)
            self.assertEqual(d["guides"],["blend48.png"])
            self.assertEqual(d["anchor"],h3_turn.ANCHOR_SHA)
            self.assertEqual("greater forward projection" in d["prompt"],view not in ("left","left45","rear"))
            self.assertEqual("low, short, narrow" in d["prompt"],view not in ("left","left45"))
            self.assertEqual("rounded and lower" in d["prompt"],view in ("left135","right135","low"))
            self.assertIn("fully covering chest, pelvis and seat", d["prompt"])

    def test_rear_change_preserves_every_other_setting(self):
        baseline=h3_turn.prescribed("capture48_rear")
        revised=h3_turn.prescribed("capture48_rear2")
        positive=h3_turn.prescribed("capture48_rear3")
        self.assertEqual([k for k in positive if revised[k]!=positive[k]],["prompt"])
        self.assertNotRegex(positive["prompt"],r"\b(no|not|without|avoid|never|compression|waistband|seam)\b")
        self.assertEqual([k for k in baseline if revised[k]!=baseline[k]],["prompt"])
        for item in (revised,positive,h3_turn.prescribed("capture48_low")):
            self.assertIn("entire underside from every angle", item["prompt"])
            self.assertIn("fully covering chest, pelvis and seat", item["prompt"])
            self.assertIn("central gluteal cleft",item["prompt"])
            self.assertIn("perineum",item["prompt"])
        self.assertEqual(revised["angle"],[180,0])
        self.assertNotIn("perineum",baseline["prompt"])

    def test_elevation_cues_are_explicit_and_keep_the_same_anchor(self):
        baseline=h3_turn.prescribed("capture48_high")
        revision=h3_turn.prescribed("capture48_high2")
        self.assertEqual([k for k in baseline if revision[k]!=baseline[k]],["prompt"])
        for item, cue in ((revision,"ceiling-mounted"),(h3_turn.prescribed("capture48_low"),"glass floor")):
            p=item["prompt"]
            self.assertIn(cue,p[:250])
            self.assertIn("entire underside from every angle",p)
            self.assertIn("fully covering chest, pelvis and seat",p)
            self.assertNotIn("turntable",p)
            self.assertEqual(item["guides"],["blend48.png"])

    def test_profile_measurement_is_independent_of_facing_direction(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            import h3_publish
            from h3_profile import dimensions
        a=np.full((1100,400,3),245,dtype=np.uint8)
        a[50:1050,100:300]=[190,122,114]
        a[281:338,58:108]=[202,144,122]
        a[500:562,273:298]=[30,50,175]
        left=dimensions(a,"left")
        self.assertEqual(left,dimensions(a[:,::-1],"right"))
        self.assertAlmostEqual(left["projection"],.042)
        self.assertAlmostEqual(left["top"],.45)

    def test_rear_comparison_separates_a_higher_corner_from_larger_area(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            from h3_profile import posterior
        image=np.full((1100,600,3),245,dtype=np.uint8)
        image[50:1050,200:400]=[210,156,132]
        image[480:580,250:350]=[37,68,181]
        image[480:520,50:100]=[205,123,101]  # hand never adds hip width
        measure=posterior(image)
        self.assertEqual((measure["top"],measure["width"],measure["hip"]),(.43,.5,200))
        image[450:484,275:325]=[37,68,181]
        tip=posterior(image)
        self.assertEqual((tip["top"],tip["upper"]),(.40,.25))
        self.assertGreater(tip["area"],measure["area"])

    def test_registered_projection_uses_original_height_and_rejects_gaps(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            from h3_profile import projection
        ref=np.zeros((1100,300),bool)
        ref[50:1050,100:200]=True
        mesh=ref.copy()
        mesh[50:112]=False
        mesh[280:345,68:100]=True
        self.assertAlmostEqual(projection(mesh,ref)["projection"],.032)
        mesh[315]=False
        self.assertIsNone(projection(mesh,ref))

    def test_possible_skin_sources_count_triangles_once_and_separate_conflicts(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            from h3_sources import TEN, table, agreement
        def view(margin):
            return dict(margin=np.array(margin),ink=np.zeros(5,bool),clean=np.array(margin)>0)
        views={k:view([0]*5) for k in TEN}
        views["Front"]=view([.02,0,0,.005,0])
        views["Rear"]["ink"][1:3]=True
        views["L 135"]=view([.025,.04,0,0,0])
        views["High"]=view([0,0,0,0,.05])
        result,images,only=table(views,np.array([.1,.2,.3,.2,.2]))
        self.assertEqual(result["four"]["eligible"],.1)
        self.assertEqual(result["four"]["optimistic"],.3)
        self.assertEqual(result["six"]["repeated"],.1)
        self.assertEqual(result["ten"]["rear"],.4)
        self.assertEqual(result["ten"]["conflict"],.2)
        self.assertEqual(result["ten"]["unmarked"],.3)
        self.assertEqual(only["High"],.2)
        self.assertEqual(only["Front"],0.)
        self.assertEqual(images["ten"].tolist(),[2,4,3,0,1])
        both=agreement(views["High"],views["Rear"])
        self.assertFalse(both["clean"].any())
        self.assertTrue(both["ink"][1])
        self.assertFalse(both["margin"].any())

    def test_preferred_profile_is_an_anchor_and_never_held(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            import h3_body
        names=["Front","Left","Right","Rear","L 45"]
        pins={k:dict.fromkeys(h3_body.PINS,"0"*64) for k in names}
        config=dict(group="set",step=.008,withheld=["L 45"],profile="Right",
                    protectProfile=True, allowMiss=True, carve=True)
        book=dict(groups={"set":dict(jobs=names,title="Control")},fits={"trial":config},files=pins)
        with patch.object(h3_body,"describe",side_effect=lambda n,p:dict(name=n)):
            target=h3_body.recipe("trial",book)
            self.assertEqual(target["alignment"]["anchors"],["Front","Right"])
            self.assertNotIn("L 45",target["fit"])
            stages={s["id"]:s for s in target["stages"]}
            for stage in ("relaxed","carved"):
                self.assertEqual(stages[stage]["settings"],dict(rank=1,protect=["Front","Right"]))
            config["profile"]="Left"
            self.assertNotEqual(target["inputs"]["selection"],h3_body.recipe("trial",book)["inputs"]["selection"])
            config["withheld"]=["Left"]
            with self.assertRaises(ValueError):
                h3_body.recipe("trial",book)

    def test_joint_camera_keeps_signs_offsets_and_pixel_centres(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            from h3_surfaces import joint_camera
            from h3_block import axes
        f=dict(camera=dict(yaw=-45,pitch=35,offset=[.03,-.05],scale=1.09),
               box=[80,60,640,1080], size=[800,1200])
        p=np.array([[.2,.25,.05],[-.07,-.19,-.08]])
        expected=(p@axes(-45,35)[:2].T*1.09+[.03,-.05])*1080+[400,600]
        xyz=p*[1.71,-1.71,1.71]
        pixels=joint_camera(f,(600,400)).project(xyz)[:,:2]
        np.testing.assert_allclose(pixels,(expected+.5)/2-.5,atol=1e-6)
        with self.assertRaises(ValueError):
            joint_camera(f,(600,450))

    def test_shrinking_blue_can_still_reduce_clear_colour(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            from h3_rear import measure
        image=np.full((300,320,3),[197,140,130],dtype="uint8")
        image[100:211,100:220]=[16,34,197]
        region=(60,60,200,180)
        first,picture=measure(image,1500,region,175)
        self.assertEqual(picture.shape,(180,200,3))
        self.assertEqual(first["fade"],0)
        image[85:221,85:235]=[141,135,150]
        image[113:207,110:210]=[16,34,197]
        changed,_=measure(image,1500,region,175)
        self.assertEqual(changed["fade"],28)
        self.assertLess(changed["regular"],first["regular"])
        self.assertGreater(changed["soft"],first["soft"])
        self.assertLess(changed["clear"]["10"],first["clear"]["10"])
        self.assertLess(changed["clear"]["10"],changed["clear"]["5"])
        for invalid in [(0,0,180,180),(115,110,120,105)]:
            with self.assertRaises(ValueError):
                measure(image,1500,invalid,175)
        image[:]=[188,148,128]
        with self.assertRaises(ValueError):
            measure(image,1500,region,175)

    def test_field_packet_is_private_repeatable_and_refuses_existing_results(self):
        from zipfile import ZipFile
        with patch.object(sys, "path", [str(WORKERS), *sys.path]):
            import h3_map_job as job
        name = "capture48_rear4"
        with tempfile.TemporaryDirectory() as tmp, patch.object(job, "ROOT", Path(tmp)):
            folder = Path(tmp) / name
            folder.mkdir()
            png = folder / "image.png"
            png.write_bytes(b"synthetic")
            (folder / "graph.json").write_text("private")
            (folder / "ssh").write_text("private")
            home = Path(tmp) / "packets"
            receipt = dict(variant=name, study={"view": "rear"}, sha256=h3.digest(png),
                           extensions=h3.digest(WORKERS / "h3-turn-models.json"))
            packet = job.stage(receipt, home)
            self.assertEqual(packet, job.stage(receipt, home))
            self.assertEqual(packet.stem, h3.digest(packet))
            self.assertFalse(packet.stat().st_mode & 0o077)
            with ZipFile(packet) as data:
                self.assertEqual(set(data.namelist()), {*job.CODE, "requirements.txt",
                                                     name + "/image.png", name + "/receipt.json"})
                self.assertEqual(json.loads(data.read(name + "/receipt.json")), receipt)
                self.assertEqual(data.read(name + "/image.png"), b"synthetic")
            with self.assertRaises(ValueError):
                job.stage(dict(receipt, sha256="0"*64), home)
            (folder / "fields.npz").touch()
            with self.assertRaises(ValueError):
                job.stage(receipt, home)

    def test_field_return_rejects_another_image_model_grid_or_nonfinite_sample(self):
        with patch.object(sys, "path", [str(WORKERS), *sys.path]):
            import h3_map_job as job
        grids = {"full": {"size": [5, 6]}, "_crop": {"size": [7, 8]}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(job, "REGIONS", grids):
            folder = Path(tmp)
            path = folder / "fields.npz"
            receipt = dict(study={"view": "rear"}, sha256="0"*64, extensions="a"*64)
            values = dict(pose=np.ones((63, 3), "float32"))
            for k in ("normal", "pointmap"):
                values[k] = np.ones((6, 5, 3), "float32")
                values[k + "_crop"] = np.ones((8, 7, 3), "float32")
            np.savez(path, **values)
            info = dict(image=receipt["sha256"], models=receipt["extensions"], view="rear",
                        regions=grids, seconds={"normal": 1, "pose": 2, "pointmap": 3},
                        sha256=h3.digest(path))
            def check(**update):
                h3.write(folder / "fields.json", dict(info, **update))
                return job.verify_return(receipt, folder)
            self.assertEqual(check(), info["sha256"])
            for change in (dict(image="1"*64), dict(models="2"*64), dict(view="front"),
                           dict(regions={}), dict(sha256="3"*64)):
                with self.assertRaises(ValueError):
                    check(**change)
            values["normal_crop"][0, 0, 0] = np.nan
            np.savez(path, **values)
            with self.assertRaises(ValueError):
                check(sha256=h3.digest(path))

    def test_camera_flags_wrap_at_the_rear_and_keep_pose_checks(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            from h3_report import camera_flags
        rear=dict(target=[180,0],yaw=-179.9,pitch=-.7,residual=.005,wristSensitivity=2)
        self.assertEqual(camera_flags(rear),[])
        missed=dict(rear,target=[45,35],yaw=30,pitch=2,wristSensitivity=9.)
        self.assertEqual(camera_flags(missed),["yaw","pitch","pose"])

    def test_direct_camera_prompts_have_one_local_coverage_instruction(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            from h3_brief import brief,coverage
            clean=h3_turn.prescribed("capture48_rear4")
        for view in h3_turn.VIEWS:
            p=brief(view)
            self.assertNotRegex(p.lower(),r"turntable|rotating table|platform|glass|floor|pedestal|\bseat\b")
            self.assertEqual(p.count(coverage(view)),1)
            self.assertEqual(p.count("cobalt"),1)
            if view in {"rear","low","left135","right135"}:
                self.assertNotRegex(p,r"nipple|areola|chest|pubic|bust|eyes|navel|cleft")
            elif view in {"front","left45","right45","high"}:
                self.assertNotRegex(p,r"buttock|perineum|cleft|back of")
        self.assertIn("Both soles",brief("low"))
        self.assertIn("gluteal midline",clean["prompt"])
        self.assertEqual(clean["prompt"].count("perineum"),1)
        self.assertEqual(clean["prompt"],brief("rear"))
        original=h3_turn.prescribed("capture48_rear")
        self.assertEqual([k for k in clean if clean[k]!=original[k]],["prompt"])

    def test_clean_camera_plan_reuses_the_front_and_avoids_old_prompt_edits(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            from h3_brief import plan,brief,INWARD,EDGE
            with patch.object(h3_turn,"camera_prompt",side_effect=AssertionError("historical prompt")):
                work=list(plan(h3_turn.VIEWS))
                trial,=plan(["rear"],inward=True)
            for name in ("capture48_clean_rear","capture48_clean_front","capture48_clean_side"):
                with self.assertRaises(ValueError):
                    h3_turn.prescribed(name)
        self.assertEqual(len(set(w["job"] for w in work)),10)
        self.assertEqual(work[0]["image"],h3_turn.ANCHOR_SHA)
        for w in work[1:]:
            self.assertEqual(w["angle"],w["target"])
            self.assertEqual(w["guides"],[h3_turn.ANCHOR+".png"])
            self.assertEqual(w["prompt"],brief(w["view"]))
            self.assertEqual(w["seed"],h3.EDIT_SEED)
        rear=next(p for p in work if p["view"]=="rear")
        self.assertFalse(rear["needsImage"])
        self.assertEqual(rear["prompt"].replace(EDGE,INWARD),trial["prompt"])
        with self.assertRaises(ValueError):
            list(plan(["right"],inward=True))

    def test_dark_floor_cannot_extend_the_mask_or_framing(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            from h3_body import observed
        image=np.full((256,180,3),220,"uint8")
        image[20:233,60:120]=[209,165,148]
        image[120:145,75:100]=[35,59,132]
        image[233:236,:]=90
        image[238:,65:115]=[158,121,108]
        normal=np.ones(image.shape,"f")
        seen=h3_colour.interior_figure(image)
        self.assertTrue(seen[125,91])
        self.assertFalse(seen[233:].any())
        mask,_=observed(image,normal)
        self.assertFalse(mask[:,0].any())
        self.assertFalse(mask[238:].any())
        image[0:20,60:120]=[199,141,120]
        with self.assertRaises(ValueError):
            h3_colour.interior_figure(image)

    def test_graph_requires_a_connected_sampler_and_conditioning(self):
        def node(kind,**links):
            return dict(class_type=kind,inputs={k:[v,1 if k=="latent_image" else 0] for k,v in links.items()})
        graph={
            "file":node("SaveImage",images="out"),
            "out":node("VAEDecode",vae="vae",samples="sample"),
            "vae":node("VAELoader"),"text":node("CLIPLoader"),"rng":node("RandomNoise"),
            "model":node("UNETLoader"),"schedule":node("BasicScheduler",model="model"),
            "cond":node("MiniMaxH3ImageConditioning",clip="text",vae="vae"),
            "guide":node("BasicGuider",model="model",conditioning="cond"),
            "lcm":node("SamplerLCM"),"old":node("KSamplerSelect"),
            "sample":node("SamplerCustomAdvanced",sampler="lcm",noise="rng",
                          latent_image="cond",guider="guide",sigmas="schedule"),
        }
        h3_quality.verify_path(graph,"SamplerLCM")
        for name,port,bad in [("sample","sampler",["old",0]),("sample","latent_image",["cond",0]),
                              ("out","samples",["rng",0]),("cond","vae",["text",0])]:
            with patch.dict(graph[name]["inputs"],{port:bad}),self.assertRaises(ValueError):
                h3_quality.verify_path(graph,"SamplerLCM")

    def test_seed_controls_and_camera_cues(self):
        self.assertEqual(h3.job_seed(None), 12345)
        self.assertEqual(h3.job_seed({"seed":12346}), 12346)
        with self.assertRaises(ValueError):
            h3.job_seed({"seed":0})
        for key,(yaw,tilt) in h3_turn.VIEWS.items():
            if not yaw:
                continue
            prompt = h3_turn.turntable(key)
            self.assertIn(f"{abs(yaw)} degrees",prompt)
            self.assertIn("opaque blue",prompt)
            if tilt:
                self.assertIn("DOWN" if tilt > 0 else "UP",prompt)

    def test_graph_comparison_counts_each_intervention(self):
        from copy import deepcopy
        def node(kind,**values):
            return dict(class_type=kind,inputs=values)
        original={
            "out":node("SaveImage",images=["decode",0],filename_prefix="A"),
            "decode":node("VAEDecode",samples=["sample",0]),
            "sample":node("SamplerCustomAdvanced",guider=["g",0],latent_image=["c",1],
                          noise=["n",0],sampler=["s",0]),
            "g":node("BasicGuider",conditioning=["c",0]),
            "n":node("RandomNoise",noise_seed=12345),
            "s":node("KSamplerSelect",sampler_name="euler"),
            "c":node("C",width=5632,height=8448,prompt="A",**{"images.image_1":["in",0]}),
            "in":node("LoadImage",image="source.png"),
        }
        changed=deepcopy(original)
        changed["out"]["inputs"]["filename_prefix"]="B"
        self.assertEqual(h3_quality.compare(original,changed),[])
        for key,field,value,diff in [("s","sampler_name","lcm","sampler"),
                                    ("n","noise_seed",12346,"seed"),
                                    ("in","image","new.png","input"),
                                    ("c","height",4096,"canvas"),
                                    ("c","prompt","B","other")]:
            edit=deepcopy(changed)
            edit[key]["inputs"][field]=value
            self.assertEqual(h3_quality.compare(original,edit),[diff])
        edit["n"]["inputs"]["noise_seed"]=42
        self.assertEqual(h3_quality.compare(original,edit),["seed","other"])


class Coverage(unittest.TestCase):
    def test_native_sampling_uses_pixel_centres(self):
        with patch.object(sys,"path",[str(WORKERS),*sys.path]):
            from h3_local import sample
        ramp=np.indices((6,12),dtype="f")[1]
        # Source photograph is twice the field size. A native window
        # wholly covering field columns 2..5 must hit their centres.
        box=(4,0,12,12)
        grid=sample(ramp,box,(6,4),(24,12))
        np.testing.assert_array_equal(grid,ramp[:,2:6])

    def test_native_rectangles_stay_on_the_one_camera(self):
        pose=np.zeros((63,3))
        pose[1:3,:2]=[.5,.1]
        pose[21:42,:2]=[1,1]
        regions=h3_colour.detail_boxes((5632,8448),pose)
        self.assertEqual(regions["_head"],(2048,0,3584,2048))
        self.assertEqual(regions["_hand"],(4480,6912,5632,8448))
        with self.assertRaises(ValueError):
            h3_colour.detail_boxes((512,768),pose)

    def test_inward_rim_changes_only_the_annulus(self):
        image=Image.new("RGB",(300,400),(210,147,125))
        image.paste((20,40,185),(108,106,131,172))
        original=np.asarray(image)
        y,x=np.indices(original.shape[:2])
        distance=np.hypot(y-192,x-150)
        hard=np.asarray(h3_colour.extra_mark(image,"Hard"))
        for kind,amount in h3_colour.RIMS.items():
            trial=np.asarray(h3_colour.extra_mark(image,kind))
            self.assertTrue(np.array_equal(trial[distance>=15],original[distance>=15]))
            inside=distance<15*(1-amount)
            self.assertTrue(np.array_equal(trial[inside],hard[inside]))
            if amount:
                self.assertGreater(np.count_nonzero(trial!=hard),100)
        image.paste((0,35,180),(152,190,154,199))
        with self.assertRaises(ValueError):
            h3_colour.extra_mark(image,"Quarter")

    def test_low_edge_instruction_keeps_the_opaque_core(self):
        with patch.object(h3_turn,"digest",return_value=h3.PORTRAIT):
            first=h3_turn.design("even48")
            inset=h3_turn.design("inset48")
        self.assertIn("well below the navel",inset["prompt"])
        self.assertIn("underside and seat",inset["prompt"])
        self.assertIn("INSIDE",inset["prompt"])
        self.assertEqual(first,dict(inset,prompt=first["prompt"]))

    def test_equal_brightness_controls(self):
        image=Image.new("RGB",(300,400),(210,147,125))
        image.paste((20,40,185),(108,106,131,172))
        original=np.asarray(image)
        painted=h3_colour.pigment(original)
        blue=np.asarray(h3_colour.spot(image))
        disk=np.any(blue!=original,axis=2)
        self.assertFalse((disk&painted).any())
        for kind,changed,reference in (("grey",disk,blue),("bright",disk,original),
                                       ("neutral",painted,original)):
            controlled,error=h3_probe.control(image,kind)
            sample=np.asarray(controlled)
            self.assertLess(error,.005)
            self.assertTrue(np.array_equal(sample[~changed],original[~changed]))
            self.assertTrue(np.all(np.any(sample[changed]!=original[changed],axis=1)))
            difference=(h3_probe.decode(sample[changed])-h3_probe.decode(reference[changed]))@h3_probe.LUMA
            self.assertLess(float(np.max(abs(difference))),.005)
        self.assertTrue(np.array_equal(np.asarray(h3_probe.control(image,"repeat")[0]),original))

    def test_broad_filter_preserves_an_affine_plane_across_zero_thickness_mark(self):
        from types import SimpleNamespace
        y,x=np.indices((400,300),dtype="f")
        z=.001*x+.0005*y
        normal=np.broadcast_to(np.array([0,0,1.],dtype="f"),(*x.shape,3))
        view=SimpleNamespace(z=z,normal=normal,valid=np.ones_like(z,dtype=bool))
        rgb=np.full((*x.shape,3),170,np.uint8)
        rgb[140:240,100:200]=[15,55,176]
        changed,direction=h3_colour.broad(rgb,view)
        self.assertLess(float(np.max(abs(changed-z))),.0015)
        self.assertTrue(np.array_equal(direction,normal))
        self.assertTrue(np.array_equal(changed[:100],z[:100]))
        self.assertFalse(np.shares_memory(changed,z))

    def test_boundary_includes_blue_and_margin(self):
        rgb=np.full((1023,682,3),190,np.uint8)
        rgb[490:530,300:370]=[15,55,176]
        excluded=h3_colour.exclude(rgb)
        self.assertTrue(excluded[489:531,300:370].all())
        self.assertTrue(excluded[480,338])
        self.assertFalse(excluded[479,338])
        self.assertFalse(excluded[110,340])

    def test_control_only_changes_the_disk(self):
        source = Image.new("RGB",(150,200),(210,143,120))
        y,x = np.indices((200,150))
        mask=(x-75)**2+(y-106)**2<7.5**2
        edited=np.asarray(h3_colour.spot(source))
        self.assertTrue(np.array_equal(np.any(edited!=np.asarray(source),axis=2),mask))
        self.assertTrue(np.all(edited[mask,2]>edited[mask,0]))
        self.assertEqual(source.getpixel((75,106)),(210,143,120))

    def test_native_panels_exclude_no_pixels(self):
        tile=np.full((99,130,3),255,np.uint8)
        tile[12:80,10:55]=[125,90,35]
        tile[10:93,75:124]=[160,90,62]
        im=Image.fromarray(tile)
        parts=[]
        for box in h3_panels.bounds(im,["left","right"]):
            image,(x,y)=h3_panels.extract(im,box)
            self.assertEqual(image.width*3,image.height*2)
            parts.append(np.asarray(image)[y:y+box[3],x:x+box[2]-box[0]])
        self.assertTrue(np.array_equal(np.concatenate(parts,axis=1),tile))
        with self.assertRaises(ValueError):
            h3_panels.bounds(Image.new("RGB",im.size,"black"),["left","right"])


class Expenses(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name)
        self.root=self.base/"turn"
        self.root.mkdir()
        self.start=datetime(2026,12,21,10,tzinfo=timezone.utc)
        self.now=self.start+timedelta(hours=1)
        self.remote=dict(id="p",name="rental",cost=.59,createdAt=self.start.isoformat(),
            stopAt=(self.start+timedelta(hours=2)).isoformat(),dataCenterId=h3_session.DC,
            gpu=dict(id=h3_session.GPU,count=1),cloud="SECURE",status="RUNNING")
        for name in ["pod","requested"]:
            self.save(name,dict(id="p",name="rental",requested=self.start.isoformat()))

    def save(self,name,record):
        (self.root/(name+".json")).write_text(json.dumps(record))

    def test_first_bill_retains_creation_second_fractions(self):
        created=self.start+timedelta(milliseconds=77)
        checked=self.start+timedelta(milliseconds=220)
        self.remote["createdAt"]=created.isoformat()
        with (patch.object(h3_session,"ROOT",self.root),
              patch.object(h3_session,"api",return_value=self.remote),
              patch.object(h3_session,"datetime",wraps=datetime) as clock, patch("builtins.print")):
            clock.now.return_value=checked
            h3_session.verify()
        self.assertEqual(h3_session.read(self.root/"billing.json")["checked"],checked.isoformat())
        first=pod_spend.estimate(self.base)["pods"][0]
        self.assertEqual(first["untilStop"],1.22999)
        self.assertGreater(first["estimate"],0)

    def test_one_hour_includes_disk_and_requires_deletion(self):
        self.save("billing",dict(self.remote,checked=self.now.isoformat()))
        totals=pod_spend.estimate(self.base)
        self.assertFalse(totals["verifiedClosed"])
        self.assertEqual(totals["estimateUSD"],.615)
        self.assertEqual(totals["throughStopsUSD"],1.23)
        self.save("deleted",dict(id="different",verified=self.now.isoformat()))
        with self.assertRaises(ValueError):
            pod_spend.estimate(self.base)
        self.save("deleted",dict(id="p",verified=self.now.isoformat()))
        totals=pod_spend.estimate(self.base)
        self.assertTrue(totals["verifiedClosed"])
        self.assertEqual(totals["throughStopsUSD"],.615)

    def test_cpu_fit_may_use_the_tail_without_a_new_lease(self):
        stop=self.start+timedelta(minutes=h3_session.MAX_MINUTES)
        self.remote["stopAt"]=stop.isoformat()
        self.now=stop-timedelta(minutes=6)
        with patch.object(h3_session,"ROOT",self.root), patch.object(h3_session,"api",return_value=self.remote) as api, \
                patch.object(h3_session,"now",lambda:self.now),patch("builtins.print"):
            with self.assertRaises(RuntimeError):
                h3_session.verify(active=True)
            with self.assertRaises(RuntimeError):
                h3_session.verify(active=True,single="submit")
            h3_session.verify(active=True,single="geometry")
            h3_session.verify(active=True,fit=True)
            self.now=stop-timedelta(minutes=3)
            with self.assertRaises(RuntimeError):
                h3_session.verify(active=True,fit=True)
            h3_session.verify()
            self.assertEqual([c.args[0] for c in api.call_args_list],["GET"]*6)

    def test_read_only_then_bounded_renewal(self):
        calls=[]
        def fake(verb,path,data=None):
            calls.append(verb)
            self.remote.update(data or {})
            return self.remote.copy()
        with patch.object(h3_session,"ROOT",self.root), patch.object(h3_session,"api",fake), \
                patch.object(h3_session,"now",lambda:self.now),patch("builtins.print"):
            h3_session.verify()
            self.assertEqual(calls,["GET"])
            h3_session.verify(active=True)
            self.assertEqual(calls,["GET","GET","PATCH","GET"])
            self.now+=timedelta(hours=1)
            h3_session.verify(active=True,renew=True)
            self.assertEqual(self.remote["stopAt"],(self.start+timedelta(minutes=235)).isoformat())
            self.assertLess(h3_session.remaining_deadline(self.start,.62), self.start+timedelta(minutes=225))
            self.remote["id"]="wrong"
            with self.assertRaises(RuntimeError):
                h3_session.verify(active=True)
            self.assertEqual(len((self.root/"leases.jsonl").read_text().splitlines()),3)
            self.assertFalse((self.root/"billing.tmp").exists())
