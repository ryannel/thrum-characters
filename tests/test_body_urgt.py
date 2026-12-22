"""Offline controls for the same-photo geometry comparison. No weights or downloads."""
from types import SimpleNamespace
import unittest
import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_urgt as run
    import h3_urgt_review as view
    import h3_urgt_audit as audit
    import h3_capture_fit as fit
    import h3_timing as timing


class TestGeometry(unittest.TestCase):
    def test_native_coverage_and_displaced_isolated_joins(self):
        for name,count in (("standard",121),("dense",216),("repeat",216)):
            cfg=view.grid(name)
            self.assertEqual(cfg["count"],count)
            self.assertEqual(len(cfg["x"])*len(cfg["y"]),count)
            self.assertEqual(cfg["network"],[518,518])
            for k,span,total in zip(("x","y"),cfg["box"],view.SIZE):
                self.assertEqual(cfg[k][0],0)
                self.assertEqual(cfg[k][-1]+span,total)
                self.assertTrue(np.all((np.diff(cfg[k])>0)&(np.diff(cfg[k])<span)))
        for k in ("x","y"):
            self.assertTrue(np.all(np.subtract(view.grid("repeat")[k][1:-1],view.grid("dense")[k][1:-1])==16))
        with self.assertRaises(ValueError):
            view.grid("unregistered")

    def test_calibration_recovers_view_order_and_scale_on_held_blocks(self):
        h,w=210,192
        y,x=np.mgrid[:h,:w].astype("f")
        normal=view.unit(np.stack((np.sin(x/16),np.cos(y/20),np.ones_like(x)),axis=-1))
        z=.001*x+.0001*y**1.5
        observed=SimpleNamespace(z=z*.813-.2,normal=normal,valid=np.ones(z.shape,bool))
        fake=normal[:,:,[2,0,1]]*np.array([-1,1,-1],"f")
        result=view.calibrate(z,fake,observed)
        self.assertAlmostEqual(result["scale"],.813,places=5)
        self.assertAlmostEqual(result["bias"],-.2,places=5)
        self.assertLess(result["held"]["normal"]["p95"],.001)
        self.assertLess(result["held"]["depth"]["p95Mm"],.001)
        np.testing.assert_allclose(view.axes(fake,result),normal)

    def test_additive_precision_control_is_local_and_keeps_model_residual(self):
        a=np.linspace(.78,.93,10000,dtype=np.float32).reshape(100,100)
        offset=np.zeros_like(a)
        offset[12,34]=-.25
        prediction=a.astype("f2").astype("f")+offset
        restored=view.restore_precision(prediction,a)
        np.testing.assert_array_equal(restored,a+offset)
        self.assertNotEqual(float(restored[0,0]),float(prediction[0,0]))
        with self.assertRaises(ValueError):
            view.restore_precision(prediction,a[:90])

    def test_seam_score_moves_with_boundary_and_uses_same_stencil(self):
        shape=(100,100)
        g=dict(x=[0,40],y=[0,40],box=[60,60])
        z=np.zeros(shape,"f")
        n=np.zeros((*shape,3),"f")
        n[:,:,2]=1.
        for arr in (z,z.T):
            arr[:,40:60]+=.001
        q=audit.seam_probe({"edge":(z,n),"flat":(np.zeros_like(z),n)},g,np.ones(shape,bool))
        self.assertAlmostEqual(q["edge"]["edge"]["depth"]["medianMm"],1.)
        self.assertEqual(q["edge"]["nearby"]["depth"]["medianMm"],0)
        self.assertEqual(q["flat"]["edge"]["depth"]["medianMm"],0)
        self.assertEqual(q["flat"]["edge"]["turn"]["count"],400)

    def test_holdback_is_removed_before_fitting(self):
        jobs={"normal1024","normal1536",*(f"pointmap{i}" for i in range(4))}
        for name in fit.REGIONS.values():
            jobs.update(k+name[0] for k in ("normal","pointmap","held"))
        arrays={name:object() for name in jobs}
        data=fit.training_arrays(arrays,dict(jobs=jobs))
        self.assertTrue(all(not key.startswith("held") for key in data))
        self.assertNotIn("normal_footA",data)
        with self.assertRaises(ValueError):
            fit.OneFrame({},dict(jobs=jobs),arrays)

    def test_mismatched_runtime_pairs_are_rejected(self):
        first=dict(seconds=1,size=[3328,4992])
        second=dict(seconds=3,size=[5632,8448])
        self.assertEqual(timing.compare((first,1),(second,1))["ratio"],3)
        with self.assertRaises(ValueError):
            timing.compare((first,1),(second,2))
