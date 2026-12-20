"""Digital aperture intersection with holes and moving visibility."""
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from depth.camera import Camera
from depth.intervals import Cells,locate
from depth.rays import View


def frame(angle=0,pitch=0.,scale=1.,offset=(6.,5.,0.)):
    return Camera(Rotation.from_euler('YX',[angle,pitch],degrees=True).as_matrix(),scale,offset)


def exhaustive(cam,pixel,targets,bounds):
    """Split at every crossing of a horizontal or vertical pixel edge."""
    start = cam.unproject(np.r_[pixel,0.])
    end = cam.unproject(np.r_[pixel,1.])
    events = list(bounds)
    for camera,m in targets:
        p = camera.project(start)[:2]
        slope = camera.project(end)[:2]-p
        for off,rate,n in zip(p,slope,m.shape[::-1],strict=True):
            if rate:
                events.extend((np.arange(n+1)-.5-off)/rate)
    knots = np.unique([q for q in events if bounds[0]<=q<=bounds[1]])
    samples = .5*(knots[1:]+knots[:-1])
    points = start+(end-start)*samples[:,None]
    allowed = np.ones(len(points),bool)
    for camera,m in targets:
        x,y = np.floor(camera.project(points)[:,:2]+.5).T.astype(int)
        h,w = m.shape
        inside = (x>=0)&(x<w)&(y>=0)&(y<h)
        allowed &= inside
        allowed[inside] &= m[y[inside],x[inside]]
    return bool(allowed.any())


class IntervalTests(unittest.TestCase):
    def test_exact_agreement_against_all_cell_crossings(self):
        random = np.random.default_rng(42)
        src = frame(8,19,1.24,(6.4,4.2,-.81))
        targets = [(frame(-41,13,.83),random.random((9,13))>.54),
                   (frame(88,-45),random.random((11,14))>.66),
                   (frame(166,28,1.36),random.random((10,12))>.53)]
        group = [Cells.from_mask(b,m) for b,m in targets]
        points = random.random((301,2))*[17.,14.]-[1.,2.]
        bounds = np.sort(random.uniform(-9.,9.,size=points.shape),axis=1)
        for finite in (True,False):
            state,z = locate(src,points,group,bounds if finite else None)
            self.assertFalse((state<0).any())
            truth = [exhaustive(src,p,targets,b if finite else [-100.,100.])
                     for p,b in zip(points,bounds,strict=True)]
            self.assertTrue(any(truth) and not all(truth))
            np.testing.assert_array_equal(state,truth)
            keep = state==1
            q = src.unproject(np.column_stack((points[keep],z[keep])))
            self.assertTrue(all(b.contains(q).all() for b in group))
            if finite:
                self.assertTrue(((bounds[keep,0]<=z[keep])&(z[keep]<=bounds[keep,1])).all())

    def test_two_disconnected_intervals_and_an_empty_joint_set(self):
        a,b = frame(),frame(-90)
        D = np.zeros((11,13),bool)
        D[5,[1,10]] = True
        E = np.zeros_like(D)
        E[5,6]=True
        src = [[6.,5.]]
        sides,centre = [Cells.from_mask(b,m) for m in (D,E)]
        self.assertEqual(locate(a,src,[sides])[0][0],1)
        self.assertEqual(locate(a,src,[centre])[0][0],1)
        self.assertEqual(locate(a,src,[sides,centre])[0][0],0)
        self.assertEqual(locate(a,src,[sides],[[-1.,2.]])[0][0],0)
        self.assertEqual(locate(a,src,[sides],budget=1)[0][0],-1)
        self.assertEqual(locate(a,src,[sides],levels=0)[0][0],-1)

    def test_an_unresolved_cell_contact_cannot_be_a_failure(self):
        a,b = frame(),frame(-90)
        x=np.indices((11,13))[1]
        one,two = [Cells.from_mask(b,m) for m in (x<5,x>=5)]
        state,z = locate(a,[[6.,5.]],[one,two])
        self.assertEqual(state[0],-1)
        self.assertTrue(np.isnan(z[0]))

    def test_nonzero_margin_extends_past_camera_array(self):
        b=frame(-90,scale=2.)
        m=np.zeros((11,13),bool)
        m[4,0]=True
        query = np.array([b.unproject(np.array([-1.9,4.,0.]))])
        self.assertFalse(Cells.from_mask(b,m).contains(query)[0])
        self.assertTrue(Cells.from_mask(b,m,margin=1.).contains(query)[0])

    def test_fixed_depth_and_parallel_strict_inputs(self):
        a=frame()
        c=Cells.from_mask(a,np.ones((9,10),bool))
        x = [[8.,8.],[20.,10.]]
        with self.assertRaises(ValueError):
            locate(a,x,[c])
        state,z = locate(a,x,[c],[[1.,1.],[0.,0.]])
        np.testing.assert_array_equal(state,[1,0])
        self.assertEqual(z[0],1.)
        for arg in ([[2.,1.],[0.,1.]],[[np.nan,1.],[0.,0.]],[[1.,1.]]):
            with self.assertRaises(ValueError):
                locate(a,x,[c],arg)
        with self.assertRaises(ValueError):
            locate(a,x,[])

    def test_check_labels_full_source_masks_and_unmodified_depth(self):
        from turnaround.ray_check import probe,describe
        a,b = frame(),frame(-90)
        mask = np.zeros((11,13),bool)
        mask[3:7,5:8] = True
        cells = Cells.from_mask(b,mask)
        domain = np.zeros_like(mask)
        domain[2:7,6] = True
        valid = domain.copy()
        valid[3,6] = False
        z = np.zeros(domain.shape)
        z[5,6] = 4.
        original = z.copy()
        view = View('source',a,z,valid)
        small = probe(view,domain,[cells],.1,block=2)
        normal = probe(view,domain,[cells],.1)
        for key in small:
            np.testing.assert_array_equal(small[key],normal[key])
        np.testing.assert_array_equal(normal['labels'][2:7,6],[3,5,1,2,1])
        summary = describe(normal)
        self.assertEqual(summary['valid'],4)
        self.assertEqual(summary['boundedRejected'],2)
        self.assertEqual(summary['freeRejected'],1)
        self.assertEqual(summary['noDepth'],1)
        self.assertEqual(summary['rangeConflict'],1)
        self.assertEqual(summary['undecided'],0)
        np.testing.assert_array_equal(view.z,original)
        with self.assertRaises(ValueError):
            probe(view,np.zeros_like(domain),[cells],.1)
