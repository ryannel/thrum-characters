"""Known illumination, skin features and a view of the wrong side of an ear."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'pipeline'))
import surface_light as light
from perioral_light import balance_atlas, balance_tile, common_ev, lateral_ev, mouth_axis


class MouthExposure(unittest.TestCase):
    def test_matched_skin_and_unsupported_tiles_do_not_change(self):
        tile = np.full((128,128,4),[121,95,79,174],'B')
        ref = np.full((32,32,3),[121,95,79],'f')
        outside = np.ones((32,32),'f')
        for mask,base in [(outside,ref),(outside*0,ref*.54)]:
            original = tile.copy()
            self.assertEqual(balance_tile(tile,base,mask),0.)
            np.testing.assert_array_equal(tile,original)

    def test_relative_correction_keeps_fine_detail_and_coverage(self):
        outside = np.ones((32,32),'f')
        for value in (56,128,182):
            tile = np.full((128,128,4),[value]*3+[170],'B')
            tile[63:66,55:58,:3] -= 18
            ref = np.full((32,32,3),(value+14.025)*2.**(.5/2.4)-14.025,'f')
            was = tile.copy()
            gain = balance_tile(tile,ref,outside)
            self.assertAlmostEqual(gain,.5,delta=.035)
            np.testing.assert_array_equal(tile[:,:,3],was[:,:,3])
            self.assertGreater(float(tile[62,56,0])-float(tile[64,56,0]),16)
            self.assertAlmostEqual(float(np.median(tile[:,:,0])),ref[0,0,0],delta=1.)

    def test_mouth_and_voice_layout(self):
        n = 256
        atlas = np.full((5*n//2,4*n,4),[80,70,65,161],'B')
        ref = np.full((512,512,3),[126,110,102],'B')
        before = atlas.copy()
        rect = [.385,.555,.23,.23]
        gains = balance_atlas(atlas,ref,rect)
        self.assertEqual(len(gains),8)
        self.assertTrue(min(gains)>.5)
        np.testing.assert_array_equal(atlas[2*n:],before[2*n:])
        np.testing.assert_array_equal(atlas[:,:,3],before[:,:,3])
        y,x = (np.indices((n,n),dtype='f')+.5)/n
        inside = cv2.remap(light.lip_distance(),(x*.23+.385)*light.SIZE-.5,
                           (y*.23+.555)*light.SIZE-.5,cv2.INTER_LINEAR)==0
        self.assertGreater(inside.sum(),100)
        np.testing.assert_array_equal(atlas[:n,:n][inside],before[:n,:n][inside])
        with self.assertRaises(ValueError):
            balance_atlas(atlas[:-1],ref,rect)

    def test_joint_lighting_requires_lip_skin_and_pose_agreement(self):
        y,x = np.indices((96,96),dtype='f')
        d = np.maximum(0.,np.hypot(x-47.5,(y-47.5)*2.)-29.)
        axis = mouth_axis(d)
        for value in (56,145):
            ref = np.full((96,96,3),[value+15,value,value-8],'f')
            ref[d==0] *= [.88,.61,.77]
            ref[44:49,22:31] *= .57  # An asymmetric mark in the neutral skin
            def cue(ev,coverage=255):
                tex = np.full((96,96,4),coverage,'f')
                tex[:,:,:3] = (ref+14.025)*np.exp2(-np.broadcast_to(ev,d.shape)[:,:,None]/2.4)-14.025
                return lateral_ev(tex,ref,d)
            for sign in (-1,1):
                ev = sign*.37*axis
                self.assertAlmostEqual(cue(ev),.37*sign,places=4)
                self.assertEqual(cue(ev*(d==0)),0.)
                self.assertEqual(cue(ev*(d>0)),0.)
                self.assertEqual(cue(np.where(d==0,ev,-ev)),0.)
                self.assertEqual(cue(ev,50),0.)
                self.assertEqual(cue(abs(ev)),0.)
                self.assertEqual(cue(ev*((x>59)&(x<61))),0.)
        np.testing.assert_array_equal(common_ev([.34]*4+[-.23]*4),np.zeros(8))
        np.testing.assert_allclose(common_ev([-.38]*6+[-.91,0.]),[-.38]*7+[0.],atol=.001)

    def test_supported_lip_correction_only_changes_exposure_by_column(self):
        n = 256
        axis = np.arange(n,dtype='f')/n-.5
        tile = np.full((n,n,4),[125,93,76,210],'B')
        tile[:,:,:3] = np.rint((tile[:,:,:3]+14.025)*np.exp2(-axis[None,:,None]/2.4)-14.025)
        atlas = np.tile(tile,(2,4,1))
        before = atlas.copy()
        skin = np.full((512,512,3),[125,93,76],'B')
        balance_atlas(atlas,skin,[.385,.555,.23,.23])
        y,x = (np.indices((n,n),dtype='f')+.5)/n
        d = cv2.remap(light.lip_distance(),(x*.23+.385)*light.SIZE-.5,
                      (y*.23+.555)*light.SIZE-.5,cv2.INTER_LINEAR)
        lip = d==0
        a = before[:n,:n,:3][lip].astype('f')
        b = atlas[:n,:n,:3][lip].astype('f')
        shift = 2.4*np.log2((b+14.025)/(a+14.025))
        self.assertGreater(float(shift.max()),.1)
        self.assertLess(float(np.ptp(shift,axis=1).max()),.04)
        self.assertLess(float(b.std(axis=0).max()),float(a.std(axis=0).max())*.5)
        np.testing.assert_array_equal(atlas[:,:,3],before[:,:,3])

    def test_asymmetric_exposure_of_an_edge_is_not_a_light_vote(self):
        # A moving edge makes the inner lip disagree with the surrounding
        # skin in half the rows. Dropping pairs over two stops would retain
        # just the supporting half and shift an already balanced pose.
        n = 96
        y,x = np.indices((n,n))
        d = np.maximum(0.,abs(y-47.5)-14.).astype('f')
        ref = np.full((n,n,3),[137,98,85],'f')
        tile = np.full((n,n,4),255.,'f')
        tile[:,:,:3] = (ref+14.025)*np.exp2(-.35*mouth_axis(d)[None,:,None]/2.4)-14.025
        tile[(d==0)&(y<48)&(x<48),:3] = 15.
        self.assertEqual(lateral_ev(tile,ref,d),0.)


class TestLightTransfer(unittest.TestCase):
    def test_only_agreement_allows_transfer(self):
        zeros = np.zeros(5)
        a = np.array([-.8, -.2, .3, -.75, .37])
        b = np.array([.6, -.5, .8, -.2, .0])
        np.testing.assert_allclose(light.agreement(zeros, a, b), [0., -.2, .3, -.2, 0.])

    def test_no_new_gradient_or_mirrored_pigment(self):
        n = 111
        y, x = np.indices((n,n), dtype='f')
        a = np.full((n,n), -.2, 'f')
        b = .65*x/n
        c = .3*b
        self.assertFalse(self.gain(a,b,c).any())
        self.assertFalse(self.gain(b,b,a).any())
        self.assertFalse(self.gain(b,c,b).any())
        self.assertFalse(self.gain(b,a,2*b).any())
        freckles = ((x-24)**2+(y-33)**2) < 3.
        tone = np.full((n,n,3), [181,141,123], 'f')
        tone[freckles] -= 40.
        orig = tone.copy()
        gain = self.gain(b, a, c)
        self.assertGreater(gain[n//2,8] - gain[n//2,-9], .20)
        light.apply_gain(tone, gain)
        # A scalar exposure changes neither chromatic ratios nor the
        # contrast of a small mark. It never writes a reflected mark.
        np.testing.assert_allclose((tone+14.025)/(orig+14.025),
                                   np.exp2(gain/2.4)[:, :, None].repeat(3, axis=2), atol=.0002)
        self.assertGreater(tone[33, n-25, 0], tone[33,24,0]+4.)

    @staticmethod
    def gain(direct, side, native):
        a = np.ones_like(direct)
        ear = np.zeros_like(direct)
        return light.band_gain([direct,side,native], a, a, ear)

    def test_both_key_directions_and_different_skin_tones(self):
        y, x = np.indices((128,128), dtype='f')
        for side in (-1,1):
            for grey in (60., 170.):
                base = np.full((128,128,3), grey, 'f')
                direct = -.68*np.exp(-((x-64+side*25)/32)**2)
                gain = self.gain(direct, .06*direct, .14*direct)
                self.assertLess(np.std(direct+gain), .52*np.std(direct))
                light.apply_gain(base, gain)
                self.assertGreater(base[64,64-side*25,1], grey)
                self.assertTrue(np.all(np.isfinite(base)))

    def test_registered_ear_is_independent_of_opposite_occlusion(self):
        rng = np.random.default_rng(42)
        shape = (light.SIZE, light.SIZE)
        data = cv2.GaussianBlur(rng.standard_normal(shape).astype('f'), (0,0), 3.)
        side = data*.5+.7
        side[:, :shape[1]//2] *= -1.
        matches = light.registered(side, data)
        self.assertEqual([x['accept'] for x in matches], [False, True])
        mask = light.ear_mask(np.ones_like(data), matches)
        self.assertFalse(mask[:, :shape[1]//2].any())
        self.assertTrue(mask[:, shape[1]//2:].all())
        self.assertFalse(any(x['accept'] for x in light.registered(0.*data, 0.*data)))

    def test_empty_ear_support(self):
        confidence = np.ones((3,4,3), 'f')
        interior = np.ones((3,4), 'f')
        interior[:,0] = 0
        confidence[:,1,0] = 0  # neck cut
        confidence[:,2,1] = 0  # occluded
        out = light.ear_support(confidence, interior)
        np.testing.assert_equal(out, [[0,0,0,1]]*3)

    def test_duplicate_rim_and_clear_control(self):
        *_, d, rim, ear = light.regions()
        n = len(d)
        skin = np.full((n,n,3), [165,134,106], 'f')
        skin[d > .14] *= .54
        normal = np.zeros_like(skin)
        normal[:,:,2] = 1.
        saved = skin.copy()
        self.assertEqual(light.rim_return(skin, normal)['correctedTexels'], 0)
        np.testing.assert_array_equal(skin, saved)
        outside = cv2.distanceTransform((rim < .55).astype('B'), cv2.DIST_L2, 5)
        mark = (outside > 1.) & (outside < 4.) & (d < .001)
        skin[mark] *= .55
        normal[mark] = [.28, 0., .96]
        bright = skin[mark].mean()
        result = light.rim_return(skin, normal)
        self.assertGreater(result['correctedTexels'], 0)
        self.assertGreater(skin[mark].mean(), bright+8)
        self.assertLess(normal[mark,0].mean(), .21)
        np.testing.assert_allclose(np.linalg.norm(normal,axis=-1), 1., atol=1e-6)
        np.testing.assert_array_equal(skin[d > .33],saved[d > .33])
        np.testing.assert_array_equal(skin[ear > .1],saved[ear > .1])

    def test_symmetric_shadow_can_survive_a_pair_check(self):
        y, x = np.indices((128,128), dtype='f')
        signal = -.67*np.exp(-((abs(x-63.5)-25)/14)**2)
        mask = np.ones_like(signal)
        zeros = mask*0
        self.assertFalse(self.gain(signal, zeros, zeros).any())
        fix = light.shared_contrast([signal, zeros, zeros], mask, mask)
        self.assertGreater(fix[:,38].mean(),.28)
        self.assertFalse(light.shared_contrast([signal,zeros,signal],mask,mask).any())
        self.assertFalse(light.shared_contrast([signal,zeros,zeros],mask,zeros).any())
        # A visible consistent pigment is not considered a cast.
        self.assertFalse(light.shared_contrast([signal]*3,mask,mask).any())

    def test_mixed_evidence_requires_a_directional_cue(self):
        y,x = np.indices((128,128),dtype='f')
        x = .65*np.sin(x/11.)
        y = .2*np.cos(y/16.)
        normals = np.stack([x,y,np.sqrt(1.-x*x-y*y)],axis=2)
        direct = .73*x
        white = np.ones_like(x)
        zero = 0.*x
        cameras = [direct, direct, zero]
        self.assertFalse(light.shared_contrast(cameras,white,white).any())
        self.assertFalse(light.shared_contrast(cameras,white,white,0.*normals).any())
        gain = light.shared_contrast(cameras,white,white,normals)
        self.assertLess(float(np.std(direct+gain)),float(np.std(direct))*.65)
        self.assertFalse(light.shared_contrast([zero,direct,direct],white,white,normals).any())
        self.assertFalse(light.shared_contrast([direct]*3,white,white,normals).any())
        self.assertTrue(np.all(np.isfinite(gain)))

    def test_tint_needs_exposure_and_joint_coverage(self):
        n = light.SIZE
        area = light.regions()[2]>.5
        plain = np.full((n,n,3),[157,123,101],'f')
        marked = plain.copy()
        marked[area] *= np.float32([.91,.73,.71])
        shift = area.astype('f')*.32
        trust = np.ones_like(shift)
        views = (marked,plain,plain)
        self.assertIsNone(light.cast_tint(views,shift*0,trust))
        self.assertIsNone(light.cast_tint(views,shift,None))
        self.assertFalse(light.cast_tint(views,shift,trust*0).any())
        self.assertFalse(light.cast_tint([marked,marked,plain],shift,trust).any())
        tint = light.cast_tint(views,shift,trust)
        self.assertLess(np.median(tint[area,0]),-.1)
        coloured, exposure = marked.copy(), marked.copy()
        light.apply_gain(coloured,shift,tint)
        light.apply_gain(exposure,shift)
        np.testing.assert_allclose(light.level(coloured),light.level(exposure),atol=2.e-6)
        covered = light.exposed_skin()==0
        self.assertFalse(tint[covered].any())
        np.testing.assert_allclose(coloured[covered],exposure[covered],rtol=0.,atol=2.e-5)
