"""Colour-supported coverage and the exact native map sample transport."""
import base64
import unittest
import zlib

import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_photo_release as release
    import h3_photo_finish as finish
    import h3_photo_probe as probe
    import h3_photo_trace as trace
    from depth.photo_fields import perimeter, period


class Outside(unittest.TestCase):
    def test_long_unsupported_notch_is_reacquired_from_photo_only(self):
        fg = np.zeros((320,260),bool)
        fg[35:286,34:190] = True
        image = np.full((*fg.shape,3),220,np.uint8)
        image[fg] = [188,136,106]
        old = fg.copy()
        old[90:202,165:190] = False
        new,record = perimeter.inspect(image,old)
        self.assertTrue(record["before"]["weak"]>90)
        np.testing.assert_array_equal(new,fg)
        self.assertFalse(record["after"]["weak"])

    def test_unreliable_foreground_cannot_grow(self):
        prior = np.zeros((270,240),bool)
        prior[32:231,31:190] = True
        image = np.full((*prior.shape,3),217,np.uint8)
        image[prior] = [210,207,206]
        mask,record = perimeter.inspect(image,prior)
        np.testing.assert_array_equal(prior,mask)
        self.assertTrue(record["after"]["weak"]>100)
        bad = prior.copy()
        bad[15,16] = True
        with self.assertRaises(ValueError):
            perimeter.patrol(image,bad)

    def test_visible_dark_to_light_step_removes_background(self):
        im = np.full((300,380,3),220,"uint8")
        real = np.zeros(im.shape[:2],bool)
        real[42:165,48:320] = True
        im[real] = (48,56,94)
        old = real.copy()
        old[165:182,112:263] = True
        kept,info = perimeter.inspect(im,old)
        np.testing.assert_array_equal(real,kept)
        self.assertEqual(info["before"]["runs"][0]["review"]["removed"],151*17)

    def test_shadow_colour_alone_is_insufficient(self):
        row = np.full((72,3),130,np.uint8)
        row[40:] = 220
        self.assertIsNone(perimeter.crossing(row,"warm"))
        self.assertEqual(perimeter.crossing(row,"dark"),39)
        with self.assertRaises(ValueError):
            perimeter.crossing(row,"other")


class LocalPattern(unittest.TestCase):
    def test_flat_and_slanted_ranges_survive_only_the_measured_diagonal(self):
        y,x = np.indices((92,80))
        a,b = period.carrier(y.shape)
        shape = .03+.02*x-.001*y+.00004*x*y
        mark = (2.*a-b)*1.e-5
        keep = (x>4)&(y>4)
        delta = period.fit(shape+mark,shape+15*mark,keep,pitch=8,adaptive=True)
        np.testing.assert_allclose(delta[16:-9,16:-9],mark[16:-9,16:-9],atol=2.e-9)
        self.assertFalse(delta[~keep].any())
        with self.assertRaises(ValueError):
            period.fit(shape+mark,shape+15*mark,keep,pitch=16,adaptive=True)

    def test_masked_cells_never_contribute_to_phase_or_height(self):
        y,x = np.indices((64,64))
        a,b = period.carrier(y.shape)
        mark = a*1.e-5+b*1.e-5
        visible = (x<18)|(x>30)
        fixed = period.fit(mark,mark*12,visible,pitch=8,adaptive=True)
        other = np.where(visible,mark,13.)
        np.testing.assert_allclose(period.fit(other,other*12,visible,pitch=8,adaptive=True),fixed)

    def test_browser_payload_keeps_original_sixteen_bits_and_window(self):
        n = np.array([[[1,32768,32768],[0,0,0]]],np.uint16)
        z = np.array([[65535,0]],np.uint16)
        tile = release.pack(n,z,np.array([[17,0]],np.uint8))
        raw = zlib.decompress(base64.b64decode(tile["bytes"]))
        self.assertEqual(raw,bytes([1,0,0,128,0,128,255,255,17])+bytes(9))
        z[0,0] = 0
        with self.assertRaises(ValueError):
            release.pack(n,z,np.zeros_like(z,np.uint8))
        with self.assertRaises(ValueError):
            release.pack(n.astype(np.uint8),z,np.zeros_like(z,np.uint8))

    def test_inspector_checks_channel_order_signed_depth_and_crop(self):
        n = np.array([[[1,32768,65535],[0,0,0]]],np.uint16)
        z = np.array([[65535,0]],np.uint16)
        crop = np.array([[17,0]],np.uint8)
        tile = release.pack(n,z,crop)
        finish.check_pixels(tile,n,z)
        with self.assertRaises(ValueError):
            finish.check_pixels(tile,n[:,:,::-1],z)
        with self.assertRaises(ValueError):
            finish.check_pixels(tile,n,z-1)
        with self.assertRaises(ValueError):
            finish.check_pixels(release.pack(n,z,crop*0),n,z)
        with self.assertRaises(ValueError):
            finish.check_pixels(tile,n[:,:1],z[:,:1])

    def test_marked_link_is_parsed_locally_and_only_for_this_pair(self):
        proof = release.read(release.HERE/release.PIN)
        q = "http://127.0.0.1:5204/references/?mx=5240&my=3460&on=b&"
        short = q+"fields="+proof["menu"]
        expanded = q+"geometry="+proof["menu"]+"&b="+proof["keys"]["maps"]
        for url in (short,expanded+"&note=Look+closer"):
            self.assertEqual(trace.linked(url,proof),(5240,3460))
        for url in (short+"&mx=30",short+"&a=bad",short.replace("5240","-1"),
                    short.replace("3460","8448"),expanded.replace(proof["keys"]["maps"],proof["keys"]["body"]),
                    short.replace("on=b","on=c"),short.replace("references","sculpt")):
            with self.assertRaises(ValueError):
                trace.linked(url,proof)

    def test_slope_strip_separates_unobserved_and_zero_angle(self):
        mask = np.array([[True,True,True,False]])
        vec = np.array([[0,0,1],[1,0,0],[0,0,0]],"f")
        deg = np.array([0.,18.3443,180.])
        ok = np.array([True,True,False])
        tile = probe.pack(vec,deg,ok,mask)
        samples = np.frombuffer(zlib.decompress(base64.b64decode(tile["bytes"])),dtype="<u2").reshape(-1,4)
        np.testing.assert_array_equal(samples,[[32768,32768,65535,0],[65535,32768,32768,1834],
                                               [0,0,0,65535],[0,0,0,0]])
        with self.assertRaises(ValueError):
            probe.pack(vec,deg,~ok,mask)
        with self.assertRaises(ValueError):
            probe.pack(vec,deg,np.array([1.,1.,0.]),mask)
        with self.assertRaises(ValueError):
            probe.pack(vec,deg+180,ok,mask)

    def test_pins_match_exports_and_both_contact_crops(self):
        report = release.read(release.HERE/"photo-perimeter.json")
        current = release.read(release.HERE/release.PIN)
        self.assertEqual(current["outline"],report["outline"]["outline"])
        self.assertEqual(report["outline"]["after"]["weak"],56)
        self.assertEqual(current["finger"]["withinOne"],current["finger"]["lines"])
        for row in report["repeats"].values():
            self.assertLess(row["adaptive"]["edge"][1],row["fixed"]["edge"][1])
            self.assertLess(row["adaptive"]["inner"][1],row["fixed"]["inner"][1])
