"""First-hollow controls on synthetic fields without any private study."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
with patch.object(sys,"path",[str(ROOT/"proof/83-body"),str(ROOT/"pipeline"),*sys.path]):
    import h3_front_transfer as transfer
    import h3_transfer_review as review
    import h3_transfer_audit as audit
    from depth.rays import View, Camera, face_geometry


def fixture():
    y,x=np.mgrid[:60,:46]
    mask=(y>3)&(y<56)&(x>3)&(x<42)&~((y>37)&(x==15))
    valid=mask&(y>4)
    # A power-of-two pitch makes all projected pixel positions exact
    # after float32 export, including those next to the top left corner.
    height=np.where(mask,(.3*x-.4*y-5)/1024.,0.).astype("f")
    directions=transfer.unit(np.broadcast_to([-.3,-.4,1.],(*x.shape,3))).astype("f")
    cam=Camera(np.eye(3),1024.,[23,30,0.])
    return View("Front",cam,height,valid,directions,foreground=mask)


class Transfer(unittest.TestCase):
    def test_head_stamp_on_inclined_plane_with_one_pixel_gap(self):
        v=fixture()
        z=transfer.body(v,v.z,v.normal)
        self.assertTrue(np.allclose(z[v.foreground],v.z[v.foreground],atol=1.e-7))
        m=transfer.sheet(v,z)
        check=review.check_projection(v,m,z)
        self.assertEqual(check["inferred"],38)
        self.assertEqual(m.topology()["components"],1)
        self.assertTrue(np.allclose(face_geometry(m.xyz,m.faces)[0],v.normal[23,20],atol=2.e-5))
        with self.assertRaises(ValueError):
            review.check_projection(v,m,z+.001)
        v2=fixture()
        with self.assertRaises(ValueError):
            transfer.sheet(v2,v2.z[1:])

    def test_only_the_strong_direction_change_triggers_detail(self):
        n=fixture().normal.copy()
        gate=transfer.turn_support(n)
        self.assertTrue(np.all(gate==0))
        n[:,1:10,1]=.9
        s=transfer.turn_support(transfer.unit(n))
        self.assertTrue(np.all(s[:,9]==1.))
        self.assertTrue(np.all(s[:,25:]==0.))
        with self.assertRaises(ValueError):
            transfer.turn_support(n[:,:,0])

    def test_no_energy_on_forehead_when_fields_agree(self):
        n=fixture().normal
        restored=transfer.fuse(n,n,np.ones(n.shape[:2]))
        self.assertTrue(np.allclose(n,restored))
        self.assertTrue(np.allclose(transfer.fuse(n,-n,np.ones(n.shape[:2])),n))
        self.assertTrue(np.allclose(transfer.fuse(n,n*[1,-1,1],np.zeros(n.shape[:2])),n))

    def test_corner_origin_and_last_row_are_clipped(self):
        self.assertEqual(transfer.extent((0,0,5632,8448),(30,20)),(0,38,0,58))
        with self.assertRaises(ValueError):
            transfer.extent((0,0,5632,8450),(30,20))

    def test_never_score_a_missed_ray_as_a_hit(self):
        v=fixture()
        shown=v.valid.copy()
        shown[12,20]=False
        row=audit.direction_score(v.normal,v.normal,v.valid,shown)
        self.assertEqual(row["missing"],1)
        self.assertEqual(row["within5"],int(v.valid.sum())-1)
        self.assertEqual(row["over10"],1)
