"""Front controls must preserve rays, sign, native detail and the two-call limit."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT/'proof/83-body'), str(ROOT/'pipeline'), *sys.path]):
    # The camera study has a different module named capture. Restore the
    # study-specific imports and their path initialisers after discovery.
    names={p.stem for p in (ROOT/'proof/82-references').glob('*.py')}
    names.update(('h3_publish','h3_front_maps','h3_front_nano'))
    previous={k:sys.modules.pop(k) for k in names if k in sys.modules}
    try:
        import h3_front_maps as maps
        import h3_front_resolution as res
        import h3_front_nano as nano
        import h3_phase_audit as phase
        import h3_window_audit as windows
    finally:
        for name in names:
            sys.modules.pop(name,None)
        sys.modules.update(previous)


class PairedFields(unittest.TestCase):
    def test_full_bleed_windows_undo_offsets_before_intersecting_support(self):
        tile=np.arange(128,dtype="f").reshape(8,16)
        def grid(dx):
            return np.pad(tile,((0,0),(dx,0)),mode="constant")[:,:16]
        with patch.object(phase.local,"array",side_effect=lambda part,key:grid(2 if key.endswith("2") else 0)), \
                patch.object(phase.np,"load",side_effect=lambda path,**kw:grid(int(path.stem[-1]))):
            for count in (1,2,4):
                result=phase.window_z("hand0",count=count)
                np.testing.assert_array_equal(result[:,:13],tile[:,:13])
            self.assertEqual(result.shape,tile.shape)

    def test_a_centred_slope_cannot_detect_the_checkerboard(self):
        y,x=np.indices((31,33))
        p=(x*.1+y*.3)/1000.
        n=phase.forward(p,1000.)
        region=np.pad(np.ones((29,31),bool),1)
        grid=.00025*(-1.)**(x+y)
        one=phase.slope_statistics(p+grid,n,1000.,region)
        self.assertLess(one["centred"]["median"],.001)
        self.assertGreater(one["triangle"]["median"],20)
        self.assertTrue(all(v["median"]>20 for v in one["other"]))
        four=phase.combine([p+grid,p+grid,p-grid,p-grid])
        clean=phase.slope_statistics(four,n,1000.,region)
        self.assertLess(clean["triangle"]["median"],.001)
        self.assertEqual(clean["mixedQuarterMm"],[0.,0.])
        with self.assertRaises(ValueError):
            phase.slope_statistics(four,n,1000.,~region)
        with self.assertRaises(ValueError):
            phase.combine([p,p[:,:-1]])

    def test_registered_patch_retains_pixel_centres(self):
        y,x=np.indices((20,16))
        a=(x+10*y).astype("f")
        b=windows.in_box(a,[20,10,36,30],[22,14,34,26],(12,12))
        np.testing.assert_array_equal(b,a[4:16,2:14])
        with self.assertRaises(ValueError):
            windows.in_box(a,[20,10,36,30],[19,12,34,30],(12,12))

    def test_integer_phase_undo_never_mixes_the_rays(self):
        y,x = np.indices((19,768))
        raw=np.stack([x,y,x*0.],axis=2).astype(float)
        # One-pixel-wide, deep notch. Any horizontal filtering would attenuate it.
        raw[:,310,2]=5.
        noise=np.cos(np.pi*(x+y)/2.)[:,:,None]
        def prediction(key):
            dx=0 if key.endswith("fp32") else int(key[-1])
            return np.roll(raw,dx,axis=1)+noise
        with patch.object(res,'field',side_effect=prediction):
            for i in [0,1]:
                np.testing.assert_allclose(maps.paired_raw(i),raw[:,43:725],atol=1.e-11)
            with self.assertRaises(ValueError):
                maps.paired_raw(2)

    def test_slopes_use_camera_axes(self):
        y,x=np.indices((40,27))
        n=maps.camera_slopes((2*x-y)/4.,4.)
        np.testing.assert_allclose(n, np.broadcast_to(np.array([-2,-1,1])/np.sqrt(6),n.shape))
        with self.assertRaises(ValueError):
            maps.camera_slopes(np.zeros((1,5)),4.)
        with self.assertRaises(ValueError):
            maps.camera_slopes(x,-1.)

    def test_registration_reserves_the_other_blocks(self):
        y,x=np.indices((152,132))
        z=x*.01+y*.02
        held=(x//48+y//48)%2==1
        view=SimpleNamespace(z=.3-.125*z+.004*held,valid=np.ones_like(z,dtype=bool))
        fit,check=res.register(z,view)
        np.testing.assert_allclose(fit,[-.125,.3])
        self.assertEqual(check["medianMm"],4.)
        with self.assertRaises(ValueError):
            res.register(-z,view)

    def test_offline_cannot_submit(self):
        with patch.dict(nano.os.environ,THRUM_OFFLINE="1"),patch.object(nano,"plan") as p:
            with self.assertRaises(RuntimeError):
                nano.submit("any")
            p.assert_not_called()

    def test_transport_failure_restores_limit_and_forbids_requeue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fence=root/'limit-to'
            fence.write_bytes(b"paused\n")
            trial=root/'test'
            def send(path,row,image):
                path.mkdir()
                self.assertEqual(fence.read_bytes(),b"orla")
                raise RuntimeError("quota")
            with (patch.dict(nano.os.environ,THRUM_OFFLINE="0"),
                  patch.object(nano.capture,'BANK',root),
                  patch.object(nano,'BANK',trial),
                  patch.object(nano,'plan',return_value=('approved',dict.fromkeys(nano.FIELDS),b'img')),
                  patch.object(nano.capture,'send',side_effect=send) as sent):
                with self.assertRaises(ValueError):
                    nano.submit("outdated")
                with self.assertRaisesRegex(RuntimeError,'quota'):
                    nano.submit('approved')
                self.assertEqual(fence.read_bytes(),b"paused\n")
                with self.assertRaises(FileExistsError):
                    nano.submit('approved')
                sent.assert_called_once()
