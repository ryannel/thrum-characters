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
    finally:
        for name in names:
            sys.modules.pop(name,None)
        sys.modules.update(previous)


class PairedFields(unittest.TestCase):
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
