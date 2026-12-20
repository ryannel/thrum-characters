"""Native depth support, occlusion and independent camera checks."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from depth.camera import Camera
from depth.rays import View,digest
from depth import peers,steps,fusion
from raster import raster
from turnaround import support
from clay import balance
from depth.evaluate import summarize
from depth.relative import Precision


def camera(yaw=0.,scale=1.,offset=(10.,10.,0.)):
    return Camera(Rotation.from_euler('y',yaw,degrees=True).as_matrix(),scale,np.array(offset))


def view(label,yaw=0.,depth=4.,mask=None,foreground=None,**kw):
    if mask is None:
        mask = np.ones((21,21),bool)
    z = np.broadcast_to(np.float32(depth),mask.shape).copy()
    return View(label,camera(yaw,**kw),z,mask,foreground=foreground)


def point():
    mask = np.zeros((21,21),bool)
    mask[10,10] = True
    return view('a',mask=mask)


class PeersTest(unittest.TestCase):
    def test_change_of_frame_for_mixed_crop_scale_and_units(self):
        a,b = camera(73.,scale=708.,offset=(122.,2.,.001)),camera(-23.,offset=(-41.,7.,-3.))
        x = np.array([[0.,0.,0.],[501.,1024.,-3.],[53.,94.,6.7]])
        matrix,bias = peers.change_of_frame(a,b)
        np.testing.assert_allclose(x@matrix+bias,b.project(a.unproject(x)),atol=1.e-12)

    def test_near_far_and_matching_surface(self):
        for d,tag,expected in [(2.,'agree',(1,0)),(1.,'inFront',(0,1)),(3.,'behind',(0,0))]:
            f = peers.Footprint.from_view(view('b',60.,d))
            y,n,r = peers.compare(point(),f,.1)
            self.assertEqual((y.sum(),n.sum()),expected)
            self.assertEqual(r[tag],1)
            self.assertEqual(r['paired'],1)

    def test_edge_cannot_fake_a_measurement_by_interpolation(self):
        z = np.ones((21,21),'f')
        z[:,14:] = 3.
        # The measured projection is exactly between the low and high values.
        f = peers.Footprint.from_view(view('b',60.,z,offset=(13.5-2.*np.sqrt(3),10.,0.)))
        y,n,r = peers.compare(point(),f,.1)
        self.assertEqual(r['ambiguous'],1)
        self.assertFalse(y.any() or n.any())

    def test_missing_value_clipped_field_and_true_background(self):
        mask = np.zeros((21,21),bool)
        mask[:,:11] = True
        for fg,off,rim,reject in [(None,10.,0.,False),(np.ones_like(mask),10.,0.,False),
                                 (mask,10.,0.,True),(mask,10.,3.,False),(mask,21.,0.,False)]:
            f = peers.Footprint.from_view(view('b',60.,2.,mask=mask,foreground=fg,offset=(off,10.,0.)))
            y,n,r = peers.compare(point(),f,.1,rim=rim)
            self.assertFalse(y.any())
            self.assertEqual(bool(n.any()),reject)
            self.assertEqual(r['outside'],int(reject))

    def test_no_parallel_votes_and_mixed_evidence_kept(self):
        others = [peers.Footprint.from_view(v) for v in
                  (view('same'),view('opposite',179.),view('support',60.,2.),view('contrary',-60.,.5))]
        y,n,info = peers.evidence(point(),others,.1)
        self.assertEqual(list(info),['support','contrary'])
        self.assertEqual((y[10,10],n[10,10]),(1,1))
        with self.assertRaises(ValueError):
            peers.evidence(point(),others+others,.1)

    def test_no_change_with_block_shape(self):
        a = view('a',10.)
        z = np.arange(441,dtype='f').reshape(21,21)/50.
        b = peers.Footprint.from_view(view('b',31.,z))
        A,B,report = peers.compare(a,b,.3)
        C,D,other = peers.compare(a,b,.3,rows=3)
        np.testing.assert_array_equal(A,C)
        np.testing.assert_array_equal(B,D)
        self.assertEqual(report,other)
        self.assertEqual(report['unknown']+report['outside']+report['paired'],441)
        self.assertEqual(report['paired'],sum(report[k] for k in ('inFront','behind','ambiguous','agree')))


class PortraitSupportTest(unittest.TestCase):
    def test_bad_oblique_is_scored_but_cannot_vote_in_four_view_fit(self):
        # All ten central rays see the origin, except one corrupted oblique.
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            native = Path(tmp)
            raw = dict(calibration='test',views={})
            valid = np.ones((21,21),bool)
            for k,angle in zip(support.DENSE,(0,45,90,135,180,-135,-90,-45,90,-90),strict=True):
                axis = 'x' if k in ('above','below') else 'y'
                c = Camera(Rotation.from_euler(axis,angle,degrees=True).as_matrix(),1.,[10.,10.,0.])
                depth = np.full(valid.shape,-3. if k=='left45' else 0.,'f')
                file = native/(k+'.npz')
                np.savez(file,z=depth,valid=valid,domain=valid)
                raw['views'][k] = dict(camera=c.record(),mask=digest(valid),reference=digest(depth),
                                       pack=support.sha(file))
            support.save(native/'registration.json',raw)
            limits = dict(depth=dict(toleranceSpan=.1))
            four = support.prepare(native,raw,native/'four',limits,1.,4)
            ten = support.prepare(native,raw,native/'ten',limits,1.,10)
            for count,group,expected in [(4,four,(2,0,1)),(10,ten,(7,1,3))]:
                group.verify(raw,native,limits,1.,count)
                self.assertEqual(len(group.manifest['views']),10)
                self.assertEqual(group.manifest['views']['left45']['valid'],valid.size)
                values = group.load('front')
                self.assertEqual(tuple(values[k][10,10] for k in ('yes','no','code')),expected)
                with self.assertRaisesRegex(ValueError,'camera set'):
                    group.verify(raw,native,limits,1.,10 if count==4 else 4)
            (four.folder/'front.npz').write_bytes((ten.folder/'front.npz').read_bytes())
            with self.assertRaisesRegex(ValueError,'native support'):
                four.load('front')
            support.save(ten.folder/'index.json',dict(ten.manifest,calibration='changed'))
            with self.assertRaisesRegex(ValueError,'camera set'):
                ten.verify(raw,native,limits,1.,10)

    def test_four_uses_no_auxiliary_vote_or_duplicate_portrait(self):
        source = list(support.DENSE)
        main = ('front','left','rear','right')
        self.assertEqual(support.witnesses(source,4),main)
        self.assertEqual(support.witnesses(source+['atlasFront'],4),('atlasFront',*main[1:]))
        self.assertNotIn('front',support.witnesses(source+['atlasFront'],10))
        with self.assertRaises(ValueError):
            support.witnesses(source[:-1],4)

    def test_category_accounting_keeps_holes_and_opposed_samples(self):
        codes = np.array([[1,1,3],[0,2,255]],'uint8')
        values = np.array([[0.,np.nan,.5],[1.,2.,np.nan]],'f')
        valid = codes!=255
        stats = summarize(values,valid,.6)
        result = support.assess(codes,{'depth':values},{'test':((0,0),np.s_[:,:],valid)},dict(depth=stats))
        grouped = result['depth']['groups']
        self.assertEqual(grouped['supported']['valid'],2)
        self.assertEqual(grouped['supported']['holes']['largest'],1)
        self.assertEqual(grouped['opposed']['within'],0.)
        self.assertEqual(result['depth']['supportedRegions']['test']['within'],.5)
        codes[0,1] = 255
        with self.assertRaises(ValueError):
            support.assess(codes,{'depth':values},{},dict(depth=stats))

    def test_shared_gain_equals_per_view_weights_without_touching_normals(self):
        views = [view('a'),view('b',60.)]
        spec = Precision(1.,((2.,.5),),slopes=.6)
        class Inputs:
            def factor(self,v):
                return np.full_like(v.z,2. if v.name=='a' else 5.,dtype=float)
        inputs = Inputs()
        adjusted,tuned = balance.weighted(views,spec,inputs)
        for before,after in zip(views,adjusted,strict=True):
            self.assertIs(before.z,after.z)
            self.assertIs(before.valid,after.valid)
            self.assertAlmostEqual(before.weight*spec.slopes**2,after.weight*tuned.slopes**2)
            local,s = steps.reweight(before,inputs.factor(before))
            self.assertAlmostEqual(before.weight,local.weight*s**2)
            np.testing.assert_allclose(local.weight*np.sqrt(local.range_confidence),
                                       after.weight*np.sqrt(after.range_confidence))


class TransferTest(unittest.TestCase):
    def test_support_scales_range_without_reweighting_the_normal_equations(self):
        a = view('one')
        counts = np.arange(a.z.size).reshape(a.z.shape)%8
        factor = steps.relative_weight(counts,7-counts)
        b,adjust = steps.reweight(a,factor)
        self.assertGreater(factor.min(),0.)
        self.assertGreater(factor.max(),1.)
        self.assertAlmostEqual(b.weight*adjust**2,a.weight)
        np.testing.assert_allclose(b.weight*np.sqrt(b.range_confidence),a.weight*factor)
        self.assertIs(b.z,a.z)
        self.assertIs(b.valid,a.valid)
        c,extra = steps.reweight(b,steps.relative_weight(counts,counts))
        self.assertEqual(extra,1.)
        np.testing.assert_array_equal(b.range_confidence,c.range_confidence)
        with self.assertRaises(ValueError):
            steps.relative_weight(-counts,counts)
        with self.assertRaises(ValueError):
            steps.reweight(a,np.zeros_like(factor))

    def test_strip_energy_includes_exact_endpoints_and_stops_at_occlusion(self):
        y = np.array([3,5])
        x = np.array([10,10])
        sign = np.array([1,-1])
        delta = np.array([2,-2])
        observed = np.zeros((21,21),'f')
        rendered = observed.copy()
        observed[3,:13] = 10.
        rendered[3,:11] = 10.
        observed[5,12:] = 10.
        rendered[5,10:] = 10.
        target = view('test',depth=observed)
        hit = np.ones_like(observed,'i')
        def loss(h):
            return steps.transferred(target,rendered,h,y,x,0,sign,delta,2.)
        np.testing.assert_allclose(loss(hit),8*np.log(26.))
        hit[3,12] = hit[5,10] = -1
        np.testing.assert_array_equal(loss(hit),0.)

    def test_foreground_edge_takes_the_lateral_step_and_stops(self):
        back = np.array([[-10,-10,0],[10,-10,0],[10,10,0],[-10,10,0]],float)
        first = np.array([[-7.,-7.,12.],[.4,-7.,10.],[.4,7.,10.],[-7.,7.,12.]])
        v = np.vstack((back,first))
        t = np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
        goal = v.copy()
        goal[4:,0] += 2.
        h,_,z = raster(camera().project(goal),t,21)
        obs = View('right',camera(),z,h>=0)
        axis = np.zeros_like(v)
        axis[4:,0] = 1.
        maps = fusion.basis(axis)
        def equations(p):
            return list(steps.rows(obs,p,t,maps,tolerance=1.,reach=3.))
        trial = equations(v)
        self.assertTrue(trial)
        k = np.ones(len(v))
        for J,b,w in trial:
            self.assertTrue(np.all(w>0))
            np.testing.assert_allclose(J@k*2,b,atol=1.e-6)
            self.assertGreater(np.sum(w*b),0)
        self.assertFalse(equations(goal))
        with self.assertRaises(ValueError):
            list(steps.rows(obs,v,t,maps,tolerance=0.,reach=2.))


if __name__=='__main__':
    unittest.main()
