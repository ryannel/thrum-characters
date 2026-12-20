"""Side framing changes as soon as the groom bounds move."""
import copy,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('scripts','pipeline')]
from compare_rebuild import paired_hair
from groom_camera import cameras,check,match


class GroomCamera(unittest.TestCase):
    def setUp(self):
        self.cam=dict(position=[0.,.2,1.],target=[0.,.2,0.],quaternion=[0.,0.,0.,1.],
                      projection=[4,0,0,0,0,4,0,0,0,0,-1,-1,0,0,-.01,0])
        self.config=dict(subject='one',size=720,wind=.42,light='Capture',lod=0,lensMm=110)
        self.report=dict(**self.config,mask='mask',head='first',
                         views=[dict(mode='all',angle=a,bare='base',camera=copy.deepcopy(self.cam))
                                for a in (0.,1.54)])

    def test_equal_yaw_disguises_a_change_of_pivot_and_distance(self):
        second=copy.deepcopy(self.report)
        second['head']='second'
        second['views'][0]['bare']='refit'
        self.assertEqual(paired_hair((self.report,second)),[('all',0.),('all',1.54)])
        for k in self.cam:
            b=copy.deepcopy(second)
            b['views'][1]['camera'][k][0]+=.001
            with self.assertRaisesRegex(ValueError,'camera'):paired_hair((self.report,b))

    def test_replay_allows_subset_but_checks_camera_and_conditions(self):
        report=self.report
        self.assertEqual(cameras(report,self.config,[1.54])[1.54],self.cam)
        with self.assertRaisesRegex(ValueError,'angle'):cameras(report,self.config,[-1.54])
        for k in self.config:
            with self.assertRaisesRegex(ValueError,k):cameras(report,{**self.config,k:None},[0.])
        row=dict(report['views'][0],mode='cards',camera=copy.deepcopy(self.cam))
        report['views'].append(row)
        cameras(report,self.config,[0.])
        row['camera']['projection'][0]=3
        with self.assertRaisesRegex(ValueError,'projection'):cameras(report,self.config,[0.])

    def test_invalid_or_non_finite_matrix_cannot_pass_even_when_repeated(self):
        for value in (None,[],[1]*15,[float('nan')]*16,[0]*16,[True]*16):
            with self.assertRaises(ValueError):check(dict(self.cam,projection=value))
        b=dict(self.cam,position=[0.,.2,1.+1.e-14])
        match(b,self.cam)

    def test_legacy_same_head_requires_identical_bare_renders(self):
        for row in self.report['views']:del row['camera']
        old=copy.deepcopy(self.report)
        paired_hair((self.report,old))
        old['views'][1]['bare']='drift'
        with self.assertRaisesRegex(ValueError,'camera'):paired_hair((self.report,old))
        old=copy.deepcopy(self.report)
        old['head']='other'
        with self.assertRaisesRegex(ValueError,'camera'):paired_hair((self.report,old))
