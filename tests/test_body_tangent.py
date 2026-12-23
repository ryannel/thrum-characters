"""An edit at a detail boundary must preserve the measured support and broad surface."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_hollow as replay
    from h3_tangent_audit import excess
    from depth.integration import tangents
    from sculpt.surface import Surface


class DirectionTransfer(unittest.TestCase):
    def setUp(self):
        self.base = np.tile([0.,0.,1.],(3,1))
        self.target = np.tile([1.,0.,0.],(3,1))
        self.mix = np.array([0.,.25,1.])

    def test_confidence_acts_on_direction(self):
        result = tangents.transfer(self.base,self.target,self.mix)
        np.testing.assert_allclose(np.linalg.norm(result,axis=1),1.)
        np.testing.assert_array_equal(result[0],self.base[0])
        np.testing.assert_array_equal(result[2],self.target[2])
        np.testing.assert_allclose(result[1],np.array([1.,0.,1.])/np.sqrt(2.))
        linear = tangents.transfer(self.base,self.target,self.mix,linear=True)
        self.assertAlmostEqual(linear[1,2]/linear[1,0],3.)

    def test_transfer_is_equivariant_under_camera_rotation(self):
        r = np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
        a = tangents.transfer(self.base,self.target,self.mix)@r
        b = tangents.transfer(self.base@r,self.target@r,self.mix)
        np.testing.assert_allclose(a,b)

    def test_undefined_direction_and_bad_confidence_are_rejected(self):
        for other,mix in [(self.target,self.mix+1.),(self.target,self.mix[:1]),
                          (-self.base,self.mix),(self.target*0,self.mix)]:
            with self.assertRaises(ValueError):
                tangents.transfer(self.base,other,mix)

    def test_protect_broad_fit(self):
        a,b = self.base.copy(),self.base.copy()
        a[0] += .2
        b[1] -= .1
        result,marked = tangents.local_edit(self.base,a,b)
        np.testing.assert_array_equal(result[0],a[0])
        np.testing.assert_array_equal(result[1:],b[1:])
        np.testing.assert_array_equal(marked,[True,False,False])
        b[0,2] += 1.e-7
        with self.assertRaises(ValueError):
            tangents.local_edit(self.base,a,b)

    def test_two_scales_of_direction_change(self):
        flat = np.broadcast_to(self.base[0],(31,35,3))
        cut = flat.copy()
        cut[18,17] = [.12,0.,np.sqrt(1.-.12**2)]
        use = np.zeros(flat.shape[:2],bool)
        use[15,17] = True
        self.assertEqual(excess(flat,flat,cut,use)["large"],1)
        self.assertEqual(excess(flat,cut,cut,use)["large"],0)
        self.assertEqual(excess(cut,flat,cut,use)["slight"],0)
        cut[18,17] = 0.
        with self.assertRaises(ValueError):
            excess(flat,cut,flat,use)
        with self.assertRaises(ValueError):
            excess(flat,flat,cut,use)

    def test_the_two_final_fits_share_a_parent(self):
        parent = replay.stages("guardedshift")
        current,previous = replay.stages(None),replay.stages("safespan")
        self.assertEqual(current,replay.stages("hinges"))
        self.assertEqual((*current,("joint","joint")),replay.stages("joint"))
        self.assertEqual((*replay.stages("joint"),("banks","banks")),replay.stages("banks"))
        self.assertEqual((*replay.stages("banks"),("bends","bends")),replay.stages("bends"))
        self.assertEqual((*replay.stages("bends"),("seams","sides")),replay.stages("sides"))
        self.assertEqual((*parent,("profile","hinges")),current)
        self.assertEqual((*parent,("profile","safespan")),previous)
        with self.assertRaises(ValueError):
            replay.stages("firmspan")

    def test_replay_checks_each_export_against_the_frozen_mesh(self):
        xyz = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        mesh = Surface(xyz,np.array([[0,1,2]]),np.zeros(3))
        marks = np.array([1.,0.,0.])
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            mesh.export(folder/"source.glb",marks)
            expected = replay.digest(folder/"source.glb")+".glb"
            copy,labels = replay.signed(folder,"candidate",mesh,marks,expected)
            np.testing.assert_array_equal(copy.xyz,mesh.xyz)
            np.testing.assert_array_equal(labels,marks)
            with self.assertRaises(ValueError):
                replay.signed(folder,"other",mesh,marks[::-1],expected)

    def test_failed_replay_never_replaces_output(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            old = folder/"hollow"/"prior.glb"
            old.parent.mkdir()
            old.write_bytes(b"old")
            with patch.object(replay.front,"DEST",folder),patch.object(replay,"rebuild",side_effect=ValueError):
                with self.assertRaises(ValueError):
                    replay.run(fresh=True)
            self.assertEqual(list(old.parent.iterdir()),[old])
            self.assertEqual(old.read_bytes(),b"old")
