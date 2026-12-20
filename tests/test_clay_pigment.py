"""Calibrated exposure, material and occlusion checks on synthetic inputs."""
from pathlib import Path
import sys
import unittest
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from clay import pigment,ear_colour
from turnaround.illumination import balance
from capture_light import BRIDGE,WINGS,paired


def fixture(dark):
    # No real face pixels. Coordinates are expressed relative to the eyes.
    span=130
    y,x=np.mgrid[:3*span,:3*span]/span-1.5
    p=np.zeros((478,2))
    for ids,a,b in [((33,133,263,362),.5,0),((108,67,337,297),.38,-.6),
                    ((103,54,332,284),.76,-.48),((101,117,330,346),.57,.4)]:
        p[list(ids)]=[(-a,b),(-a,b),(a,b),(a,b)]
    for j,(a,b,c) in enumerate(BRIDGE):
        p[[a,b,c]]=[[-.2,.1*j+.14],[.2,.1*j+.14],[0,.1*j+.14]]
    p[1]=[0,.62]
    p=(p+1.5)*span
    rgb=np.broadcast_to(np.array([1.,.79,.65])*173,(*x.shape,3)).copy()
    for i,(l,r) in enumerate(WINGS):
        p[[l,r]]=[[1.24*span,(2.+i*.06)*span],[1.76*span,(2.+i*.06)*span]]
    labels=np.zeros_like(rgb,dtype='uint8')
    fg=(x**2+(y/1.26)**2)<1.02**2
    labels[fg,0]=255
    rgb[fg]*=np.exp2(.22*dark*x[fg,None])
    return np.uint8(rgb),p,labels


class ExposureInput(unittest.TestCase):
    def test_equal_brightness_preserves_every_byte(self):
        image,p,label=fixture(0)
        clean,result=balance(image,p,label)
        self.assertFalse(result['applied'])
        np.testing.assert_array_equal(clean,image)

    def test_tilt_in_either_direction_background_and_freckles(self):
        for direction in (-1,1):
            image,p,label=fixture(direction)
            image[185:188,155:159]//=2
            original=image.copy()
            before=paired(image,p)
            self.assertIn('uneven side lighting',before['flags'])
            clean,result=balance(image,p,label)
            self.assertTrue(result['applied'])
            self.assertLess(abs(paired(clean,p)['sideEV']),abs(before['sideEV'])/2)
            background=label[:,:,0]==0
            np.testing.assert_array_equal(clean[background],image[background])
            np.testing.assert_array_equal(original,image)
            self.assertLess(float(clean[186,156,0]),.65*clean[186,163,0])
            self.assertGreater(float(clean[186,233,0]),.95*clean[186,229,0])

    def test_invalid_segmentation_cannot_condition_a_capture(self):
        rgb,p,mask=fixture(1)
        with self.assertRaises(ValueError):
            balance(rgb,p,mask[:-1])
        with self.assertRaises(ValueError):
            balance(rgb,p,mask*0)


class Surface(unittest.TestCase):
    def test_white_reflection_needs_a_change_of_chroma(self):
        from capture_light import linear
        from turnaround.illumination import encode
        base=np.array([[[176,117,83],[131,82,57],[68,126,180]]],dtype='f')
        # A purely diffuse change of intensity must survive, even when
        # it is as bright as a white reflection on the same material.
        diffuse=encode(linear(base)*1.3).astype('f')
        np.testing.assert_allclose(pigment.glare(diffuse,base),diffuse,atol=.01)
        reflected=encode(linear(base)+.15).astype('f')
        cleaned=pigment.glare(reflected,base)
        self.assertTrue((abs(cleaned-base).sum(2)<abs(reflected-base).sum(2)).all())
        grey=np.full_like(base,145)
        np.testing.assert_allclose(pigment.glare(grey+40,grey),grey+40,atol=.01)

    def test_fitted_cavity_is_protected_but_uniform_wing_stays_flat(self):
        from surface_light import regions
        _,_,_,_,depth,rim,_=regions()
        y,x=np.where(rim>.25)
        flat=np.full((*rim.shape,3),145,'uint8')
        normal=np.broadcast_to(np.uint8([128,128,255]),flat.shape).copy()
        signal=np.ones(rim.shape,'f')
        pigment.passages(flat,normal,signal)
        cavity=depth>.8
        self.assertGreater(cavity.sum(),10)
        self.assertTrue(np.all(signal[cavity]==0))
        exterior=(rim<.01)&(depth<.01)
        self.assertTrue(np.all(flat[exterior]==145))
        self.assertTrue(np.all(signal[exterior]==1))
        self.assertLess(float(flat[cavity].mean()),115)
        for side in (-1,1):
            image=np.full_like(flat,145)
            tx=int(x.mean()+side*.53*np.ptp(x))
            ty=int(y.mean()-.45*np.ptp(y))
            image[ty-5:ty+6,tx-6:tx+7]=99
            pigment.passages(image,normal.copy())
            self.assertGreater(image[ty,tx].mean(),115)
            np.testing.assert_array_equal(image[:ty-92],flat[:ty-92])

    def test_uniform_skin_and_linear_gradient_supply_no_pores(self):
        label=np.zeros((128,128,3),'B')
        label[:,:,0]=255
        ramp=np.arange(128,dtype='B')[None,:,None]+np.uint8(70)
        for src in [np.full_like(label,137),np.broadcast_to(ramp,label.shape).copy()]:
            band=pigment.bands(src,label,7)
            self.assertLess(abs(band[24:-24,24:-24,0]).max(),.00001)
            self.assertEqual(float(band[64,64,1]),1.)
        label[30:68,:,1]=255
        self.assertEqual(float(pigment.bands(src,label,7)[50,64,1]),0.)

    def test_fine_only_detail_is_zero_where_no_cameras_contribute(self):
        rgb=np.full((256,256,3),168,'uint8')
        signal=np.float32(np.random.default_rng(16).normal(0,.02,(256,256)))
        pigment.enhance(rgb,signal,np.zeros_like(signal))
        self.assertTrue((rgb==168).all())

    def test_match_uses_folds_but_rejects_flat_and_aligned_views(self):
        yy,xx=np.mgrid[:256,:256]
        patch=((xx-128)/34.)**2+((yy-128)/53.)**2<1.
        flat=np.full((256,256,3),150,'B')
        self.assertIsNone(ear_colour.match(flat,flat,patch,2.,64.))
        random=np.random.default_rng(94)
        tex=cv2.GaussianBlur(random.standard_normal(patch.shape),(0,0),3.)
        a=flat.copy()
        a[patch]=np.uint8(np.clip(150+tex[patch,None]*120,30,225))
        self.assertFalse(ear_colour.match(a,a,patch,2.,64.)['applied'])
        b=np.roll(a,(14,-22),axis=(0,1))
        result=ear_colour.match(a,b,patch,2.,64.)
        self.assertTrue(result['applied'])
        np.testing.assert_allclose(result['offsetMm'],[-11,7],atol=1.)
        self.assertGreater(min(result['sections']),result['displacedPeak'])
