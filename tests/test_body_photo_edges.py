"""Paired colour controls, support guards and edge-scale comparisons."""
import unittest

import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_photo_edges as edges
    import h3_photo_height_control as ranges
    from depth.photo_fields import rims


class ColourControl(unittest.TestCase):
    def setUp(self):
        y,x = np.indices((161,161))
        self.radius = 32.
        self.mark = np.hypot(y-80,x-80)<self.radius
        self.n = np.zeros((*x.shape,3),"f")
        self.n[:,:,2] = 1.
        self.centre = (80.,80.)
        self.r = np.full(120,self.radius)

    def test_smooth_placebo_keeps_original_values(self):
        for fn in (rims.estimate,rims.broad):
            delta,record = fn(self.n,self.centre,self.r,guard=1.)
            self.assertEqual(record["changed"],0)
            self.assertFalse(delta.any())

    def test_mark_having_two_exits_is_refused(self):
        mark = self.mark.copy()
        mark[78:82,100:105] = False
        with self.assertRaises(ValueError):
            rims.rays(mark,self.centre)

    def test_missing_support_cannot_justify_a_change(self):
        self.n[:116] = 0.
        with self.assertRaises(ValueError):
            rims.estimate(self.n,self.centre,self.r)

    def test_compact_residual_leaves_non_adjacent_measurements_alone(self):
        y,x = np.indices(self.mark.shape)
        radial = np.hypot(y-80,x-80)-self.radius
        angle = .1*np.exp(-radial**2/1.6)
        self.n[:,:,0] = np.sin(angle)
        self.n[:,:,2] = np.cos(angle)
        delta,info = rims.estimate(self.n,self.centre,self.r,guard=1.)
        self.assertGreater(info["changed"],0)
        self.assertFalse(delta[abs(radial)>6].any())
        self.assertLess(np.linalg.norm((self.n+delta)[:,:,0]),np.linalg.norm(self.n[:,:,0]))
        np.testing.assert_allclose(np.linalg.norm(self.n+delta,axis=2),1.,atol=2.e-6)

    def test_chord_scales_use_the_same_complete_spokes(self):
        valid = np.ones_like(self.mark)
        valid[80:,109:] = False
        scans = edges.sites(self.mark,(0,0),valid,(4,8))
        sizes = {len(x) for x,y in scans.values()}
        self.assertEqual(len(sizes),1)
        for x,y in scans.values():
            self.assertTrue(valid[y,x].all())
            self.assertTrue(self.mark[y,x][:,:4].all())
            self.assertFalse(self.mark[y,x][:,4:].any())
        with self.assertRaises(ValueError):
            edges.sites(self.mark,(0,0),valid&False,(4,8))

    def test_no_height_guess_through_background_or_a_quiet_surface(self):
        z = np.full((161,161),1.25)
        radii = np.full(720,self.radius)
        pulse,report = ranges.profile(z,self.centre,radii,1.)
        self.assertIsNone(pulse)
        self.assertEqual(report["complete"],720)
        z[120:] = 0.
        pulse,report = ranges.profile(z,self.centre,radii,1.)
        self.assertIsNone(pulse)
        self.assertTrue(0<report["complete"]<720)

    def test_wide_height_probe_reads_a_coherent_known_ring_without_mutation(self):
        y,x = np.indices(self.n.shape[:2])
        t = np.hypot(y-80,x-80)/self.radius-1.
        z = 2.+.001*np.exp(-(t/.09)**2)
        original = z.copy()
        pulse,report = ranges.profile(z,self.centre,np.full(720,self.radius),1.)
        self.assertTrue(report["trigger"])
        self.assertIsNotNone(pulse)
        self.assertGreater(report["peak"],.0009)
        np.testing.assert_array_equal(z,original)

    def test_native_edges_and_controls_keep_inference_out_of_direct_pair(self):
        pair = edges.read(edges.HERE/"photo-perimeter.json")
        z = edges.read(edges.HERE/ranges.PIN)
        audit = edges.read(edges.HERE/edges.PIN)
        self.assertEqual(audit["depth"],z["field"])
        self.assertEqual(audit["control"],edges.sha(edges.HERE/"photo-controls.json"))
        for row in z["current"].values():
            self.assertLess(row["wide"]["complete"],720)
            self.assertEqual(row["compact"]["complete"],720)
            self.assertFalse(any(v["trigger"] for v in row.values()))
        for name,record in audit["experiments"].items():
            if "profiles" in record:
                self.assertEqual(record["profiles"]["lower"]["changed"],0)
                self.assertNotEqual(record["field"],audit["normal"])
        for side in audit["crossings"].values():
            self.assertEqual(set(side),{"4","12","24"})
            self.assertEqual(len({trial["count"] for s in side.values() for trial in s.values()}),1)
        self.assertEqual(pair["photo"],audit["photo"])

    def test_preexisting_colour_experiments_improve_only_clear_cases(self):
        pairs = edges.read(edges.HERE/"photo-controls.json")
        self.assertEqual(len(pairs),9)
        for method in ("narrow","broad"):
            improved = 0
            for record in pairs.values():
                self.assertEqual(record[method]["placebo"]["changed"],0)
                before = record["original"]["rim"][0]
                after = record[method]["rim"][0]
                self.assertLessEqual(after,before)
                improved += after<before
            self.assertEqual(improved,6)
