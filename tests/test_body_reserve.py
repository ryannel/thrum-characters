"""An evaluation-only depth pair must not enter the fit."""
import unittest
import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_depth_reserve as reserve


class ReservedDepth(unittest.TestCase):
    def test_partition_changes_neither_control_nor_input(self):
        rng = np.random.default_rng(16)
        data = {"pointmap"+str(i):rng.normal(size=(5,6,3)).astype("f") for i in range(4)}
        data["normal"] = data["pointmap0"]+1.
        odd = data["pointmap1"]
        reduced = reserve.separate(data)
        source = reserve.fit.combine([data["pointmap0"],data["pointmap2"]])
        trial = reserve.fit.combine([reduced["pointmap"+str(i)] for i in (0,2,1,3)])
        np.testing.assert_array_equal(source,trial)
        self.assertIs(data["pointmap1"],odd)
        self.assertIs(reduced["normal"],data["normal"])
        for i in (1,3):
            self.assertFalse(any(np.shares_memory(data["pointmap"+str(i)],q) for q in reduced.values()))
        with self.assertRaises(ValueError):
            reserve.separate({"pointmap0":source})

    def test_never_select_registration_blocks_or_missing_measurements(self):
        ok = np.zeros((300,300),bool)
        ok[20:-20,20:-20] = True
        z = np.zeros_like(ok,"f")
        d = z.copy()
        d[128,46] = .002
        d[128,45] = .003
        masks = reserve.regions(ok,ok,z,d)
        self.assertFalse(masks["blocks"][128,128])
        self.assertFalse(masks["blocks"][128,25])
        self.assertTrue(masks["blocks"][128,46])
        self.assertTrue(masks["conflict"][128,45])
        self.assertEqual(masks["conflict"].sum(),1)
        changed = ok.copy()
        changed[128,45] = False
        with self.assertRaises(ValueError):
            reserve.regions(ok,changed,z,d)

    def test_joint_count_requires_same_ray(self):
        z = np.array([[0,.0015,.0006]])
        angles = np.array([[5.,0.,6.]])
        areas = {"head":np.ones(z.shape,bool)}
        out = reserve.score(z,np.zeros_like(z),areas,angles)["head"]
        self.assertEqual((out["within1"],out["within5"],out["both"]),(2,2,1))
        with self.assertRaises(ValueError):
            reserve.score(z,np.full_like(z,np.nan),areas,angles)
        with self.assertRaises(ValueError):
            reserve.score(z,z,areas,-angles)
