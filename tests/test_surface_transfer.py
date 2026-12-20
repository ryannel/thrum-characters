"""Audit disjoint groups so a new layer cannot take credit for covered rays."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof" / "80-surface"))
from generalisation import groups, orientation


class TransferTests(unittest.TestCase):
    def test_signed_contribution_keeps_missing_and_spill(self):
        from contribution import difference
        mask=np.array([[True]*6+[False,False]])
        prior=np.array([[1,1,1,0,1,0,1,0]],bool)
        after=np.array([[1,1,1,1,0,0,1,1]],bool)
        dz=np.array([[1.,-2.,.25,99.,-99.,0.,1.,1.]])
        result,ink=difference((prior,dz*0.),(after,dz),mask,.25)
        for k in ('newlyCovered','lost','missingBoth','farther','nearer','outsideBefore'):
            self.assertEqual(result[k],1)
        self.assertEqual(result['outsideAfter'],2)
        self.assertEqual(result['common'],3)
        np.testing.assert_array_equal(ink[0,:,3]!=0,[True,True,False,True,True,False,False,False])
        self.assertEqual(len(set(map(tuple,ink[0,ink[0,:,3]>0]))),4)

    def test_contribution_requires_consecutive_steps_and_fixed_evidence(self):
        from contribution import compatible
        a=dict(used=['a'],sheet='one',stage=1,cameras={'a':1},range={'a':2})
        b=dict(a,used=['a','b'],stage=2)
        compatible(a,b)
        for changed in (dict(stage=4),dict(sheet='two'),dict(used=['b','a']),
                        dict(cameras={'a':2}),dict(range={'a':1})):
            with self.assertRaises(ValueError):
                compatible(a,dict(b,**changed))

    def test_only_newly_observed_rays_count_as_gain(self):
        domain = np.array([[True, True, True, True, True, False]])
        before = np.array([[1, 0, -1, -1, 1, -1]])
        after = np.array([[1, 2, 3, -1, -1, 4]])
        result = groups(domain, before, after, 2)
        for i, k in enumerate(("inherited", "replaced", "gained", "missing", "lost")):
            np.testing.assert_array_equal(result[k], np.arange(domain.size)[None, :] == i)
        np.testing.assert_array_equal(sum(result.values()), domain)

    def test_relabelled_front_hit_is_an_error(self):
        with self.assertRaises(ValueError):
            groups(np.ones(2, bool), np.array([0, 1]), np.array([1, 1]), 2)

    def test_direction_is_relative_to_the_first_camera(self):
        frame = {"R": [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]}
        self.assertEqual(orientation(frame, frame), dict(yaw=0.0, pitch=0.0))
        self.assertEqual(orientation(frame, {"R": np.eye(3)}), dict(yaw=90.0, pitch=0.0))

class SeriesTest(unittest.TestCase):
    def item(self,stage,recipe='a',key=None):
        k=key or str(stage)
        return dict(sheet='test',stage=stage,cameras={'front':1},range={},solverKey=recipe,
                    key=k,changes={'front':{'previous':str(stage-1)}})

    def test_earlier_steps_keep_finished_sculpt_and_invalidate_wrong_overlay(self):
        from make_heads import merge_series
        items=[self.item(i) for i in [3,4,10]]
        result=merge_series(items,[self.item(1),self.item(2,key='new')],2)
        self.assertEqual([x['stage'] for x in result],[1,2,3,4,10])
        self.assertNotIn('changes',result[2])
        self.assertIn('changes',result[3])
        self.assertIn('changes',items[0])
        self.assertNotIn('changes',result[-1])

    def test_incomplete_change_cannot_mix_recipes_or_camera_fits(self):
        from make_heads import merge_series
        for key in ['sheet','range','cameras','solverKey']:
            old=[self.item(10)]
            fresh=[dict(self.item(1),**{key:'changed'})]
            self.assertIsNone(merge_series(old,fresh,10))
            self.assertEqual(merge_series(old,fresh,1),fresh)



class ExportAuditTests(unittest.TestCase):
    def fixture(self):
        # Four rays. Two reach observed geometry, one reaches the inferred
        # base and the fourth misses. Clean agreement cannot be 2 out of 2.
        sample=dict(median=.4,p95=2.)
        patch=dict(largest=1,box=[0,0,1,1])
        score=dict(valid=4,covered=3,missing=1,agreeing=2,within=.5,passed=False,
                   median=.5,p95=None,coveredP95=1.5,signedMedianObserved=.3,
                   tolerance=1.,near=patch,far=patch,holes=patch)
        layer=dict(unmatchedMm=2.1)
        return dict(rays=dict(domain=4,covered=3,missed=dict(pixels=1),spill=dict(pixels=1),
                    baseDisk=dict(fitted=2,inside=1,outside=1,fittedCoverage=.5,depth=score),
                    rangeOutliers=0,absentDepth=0,absentNormal=0,depth=sample,surface=sample,
                    detail=dict(gain=.6,alignment=.3,samples=2,domain=4),
                    widths=dict(rows=dict(endpoints=sample)),layers=dict(model=layer,reference=layer),
                    seams=dict(partial=0),creases=dict(regions=dict(pixels=0)),quiet={},
                    agreement=dict(depth=score),angle10=score.copy()))

    def test_denominators_include_misses_and_separate_inference(self):
        from assessment import flatten
        source=self.fixture()
        row=flatten('person',1,'key','one',source)
        self.assertEqual(row['coverage'],.75)
        self.assertEqual(row['fittedCoverage'],.5)
        self.assertEqual(row['depth_within'],.5)
        self.assertIsNone(row['depth_p95'])
        self.assertEqual(row['sharedDepthP95'],2.)
        self.assertEqual(row['spill'],1)
        source['rays']['angle10']['within']=2./3.
        with self.assertRaises(ValueError):
            flatten('person',1,'key','one',source)

    def test_unexplained_hits_fail_the_audit(self):
        from assessment import flatten
        source=self.fixture()
        source['rays']['baseDisk']['fitted']=3
        with self.assertRaises(ValueError):
            flatten('person',1,'key','one',source)



class SurfaceSupportTests(unittest.TestCase):
    def test_strict_majority_excludes_ties_misses_and_seal(self):
        from surface_support import classify
        h=np.array([[-1,0,0,0,1,1,2,2,3,4]])
        use=np.array([[1,1,1,1,1,1,0,0,1,1]],bool)
        agrees=np.array([[1,1,1,0,1,0,1,1,1,1]],bool)
        visible,observed,joint=classify(h,use,agrees,3)
        np.testing.assert_array_equal(visible,[True,True,True])
        np.testing.assert_array_equal(observed,[True,True,False])
        np.testing.assert_array_equal(joint,[True,False,False])

    def test_area_uses_disjoint_faces_and_credits_shared_samples_once(self):
        from surface_support import partitions
        faces=np.arange(1.,6.)
        seen=np.array([[0,1,1,0,1],[0,0,0,1,1]],bool)
        observed=seen.copy()
        observed[0,1]=False
        agree=observed.copy()
        agree[0,2]=False
        table=partitions(faces,seen,observed,agree,['A','B'])
        self.assertEqual(list(table['groups'].values()),[1.,2.,3.,4.,5.])
        self.assertEqual(table['byView']['A']['firstInOrder'],8.)
        self.assertEqual(table['byView']['A']['exclusive'],3.)
        self.assertEqual(table['byView']['B']['firstInOrder'],4.)
        reversed_order=partitions(faces,seen[::-1],observed[::-1],agree[::-1],['B','A'])
        self.assertEqual(table['groups'],reversed_order['groups'])
        self.assertEqual(reversed_order['byView']['B']['firstInOrder'],9.)
        self.assertEqual(reversed_order['byView']['A']['exclusive'],3.)
        with self.assertRaises(ValueError):
            partitions(faces,seen,agree,observed,['A','B'])



class SectionRulerTests(unittest.TestCase):
    def test_exact_width_and_missing_samples_at_different_scales(self):
        from feature_checks import sections
        from depth.camera import Camera
        y,x=np.mgrid[-100:320,-220:221]
        mask=x==x
        for scale in (.1,1.,10.):
            c=Camera(np.eye(3),5./scale,[220.,100.,0.])
            z=np.float32((.11*y+.35*x+np.maximum(0.,18.-np.abs(x/5.)))*scale)
            rows=sections(z,mask,c,62.5*scale)
            # The original ruler reflects the Gaussian at the chord ends.
            # On a slope one half-height crossing shifts by a grid interval.
            self.assertAlmostEqual(rows[2]["width"]/scale,18.2,places=4)
            horizontal=np.float32(z-.35*x*scale)
            self.assertAlmostEqual(sections(horizontal,mask,c,62.5*scale)[2]["width"]/scale,18.4)
            self.assertAlmostEqual(rows[2]["belowPupils"]/scale,19.)
            rows=sections(z,mask&((x!=0)|(y!=95)),c,62.5*scale)
            self.assertIsNone(rows[2]["width"])
            self.assertEqual(rows[2]["missing"],1)
            self.assertIsNotNone(rows[3]["width"])

    def test_profile_sign_and_lost_rows_are_counted_on_both_sides(self):
        from feature_checks import outlines
        from depth.camera import Camera
        from scipy.spatial.transform import Rotation
        p=np.zeros((478,2))
        p[[5,2,17,152],1]=[-7.,-12.,-19.,-28.]
        expected=np.zeros((60,86),bool)
        expected[:,22:-22]=True
        extra=np.zeros_like(expected)
        extra[:,18:-18]=True
        extra[6]=False
        for side in (-90,90):
            c=Camera(Rotation.from_euler('y',side,degrees=True).as_matrix(),2.,[43,0,0])
            result=outlines(expected,extra,c,p)
            self.assertEqual(result["bridge"]["absent"],1)
            self.assertEqual(result["bridge"]["median"],2.)
            self.assertEqual(result["tip"]["absent"],0)
            self.assertEqual(outlines(extra,expected,c,p)["tip"]["median"],-2.)


class SimultaneousRayTests(unittest.TestCase):
    def test_pixel_crossings_retain_disconnected_thin_slivers(self):
        from ray_witness import walk
        from depth.camera import Camera
        c=Camera(np.eye(3),1.,[0,0,0])
        m=np.array([[False,True,False,True,False]])
        ends=np.array([[-50,0,1],[50,0,-1.]])
        for scale in (.01,1.,100.):
            np.testing.assert_allclose(walk(c,m,ends,[-50*scale,50*scale]),
                                       np.array([[.5,1.5],[2.5,3.5]])*scale)

    def test_pinhole_intersection_and_conflict_sets(self):
        from ray_witness import walk,common,conflicts
        from depth.section import Sensor
        c=Sensor(np.eye(3),2.,[0.,0.,0.],[0.,0.],.25,1.5)
        m=np.array([[False],[True],[True],[False]])
        # v = 3t/(1-t/4), solve t at half-pixel edges.
        ends=np.array([[0,0,0],[0,-1,1.]])
        a=walk(c,m,ends,[0.,1.])
        np.testing.assert_allclose(a,[[.5/3.125,2.5/3.625]])
        self.assertEqual(common(a,[[a[0][1],1.]]),[])
        masks=dict(a=[[0,1],[2,3]],b=[[.5,2.5]],c=[[1.,2.],[2.7,3.]])
        self.assertEqual(conflicts(masks),[('a','b','c')])
        self.assertRaises(ValueError,walk,c,m,ends*5,[0.,5.])

