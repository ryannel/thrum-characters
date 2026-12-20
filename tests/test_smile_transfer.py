"""An opening can bound a prediction without becoming a smile observation."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from compact_fit import TEMPLATE,REAL,digest,read_prior,targets
from smile_transfer import support,limit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from inspect_smile import opening,trace


class SmileMeasurement(unittest.TestCase):
    def test_posterior_wall_score_ignores_teeth_and_the_opposite_side(self):
        blank=np.full((120,320),-1.e8)
        parts={k:blank.copy() for k in ('Teeth','Gingiva','Tongue','Mouth','Face')}
        parts['Mouth'][50:70,50:270]=-24.
        parts['Mouth'][50:70,50:105]=-70.
        parts['Teeth'][50:70,82:190]=-9.
        parts['Tongue'][50:70,255:270]=-19.
        corners=opening(parts,10,back=-43.)['corners']
        self.assertEqual(corners['imageLeft']['behindArchMm2'],6.4)
        self.assertEqual(corners['imageLeft']['enamelMm2'],9.6)
        self.assertEqual(corners['imageRight']['wallMm2'],13.)
        self.assertEqual(corners['imageRight']['behindArchMm2'],0.)
        parts['Face'][:]=-1.
        for row in opening(parts,10,back=-43.)['corners'].values():
            self.assertFalse(any(row.values()))

    def test_subpixel_seams_and_disconnected_fragments_do_not_inflate_width(self):
        z=np.full((120,220),-10000.)
        fields={k:z.copy() for k in ('Teeth','Gingiva','Tongue','Mouth')}
        fields['Face']=np.full_like(z,1.)
        fields['Mouth'][30:50,70:150]=2.
        fields['Mouth'][40,15:151]=2.
        fields['Teeth'][35:50,80:140]=3.
        fields['Gingiva'][30:39,80:140]=2.5
        fields['Teeth'][70:90,14:34]=3.
        result=opening(fields,10)
        self.assertEqual(result['visibleWidthMm'],8.)
        self.assertEqual(result['centreMm'],2.)
        self.assertEqual(result['Teeth']['areaMm2'],9.)
        self.assertEqual(result['Gingiva']['areaMm2'],3.)
        self.assertGreater(result['unfilteredMm2'],result['visibleMm2'])
        fields['Face'][:]=4.
        self.assertEqual(opening(fields,10)['visibleWidthMm'],0.)

    def test_measurement_tracks_both_corners_and_their_seal(self):
        ends=np.asarray([[-22.,1.,0.],[0.,0.,0.],[22.,1.,0.]]*2)
        deltas=np.asarray([[-4.,4.,0.],[0.,5.,0.],[5.,4.,0.],
                           [-4.,4.,0.],[0.,-3.,0.],[5.,4.,0.]])
        info=dict(rest=ends.flatten().tolist(),split=3,deltas=dict(test=deltas.flatten().tolist()))
        a=trace(info,{'test':.5})
        self.assertEqual(a['widthMm'],48.5)
        self.assertEqual(a['splitMm'],0.)
        self.assertEqual(a['wetGapMm'],4.)
        self.assertEqual(a['upperArcMm'],.5)
        self.assertEqual(trace(info,{})['widthMm'],44.)


class SmileTransfer(unittest.TestCase):
    def fit(self,outer=5.,inner=6.,lift=4.,alignment=.4,anchor=-63.):
        def sample(opened):
            width=50.+outer*opened
            raw=46.+inner*opened
            lm=np.zeros((478,2))
            lm[[61,291],0]=[-width/2,width/2]
            lm[[78,308],0]=[-raw/2,raw/2]
            lm[13,1]=anchor+opened*lift
            t=1.-np.linspace(-1.,1.,41)**2
            top=anchor+t*opened*lift
            bottom=anchor-t*opened*10.
            lips=np.array([top+t*6.,top,bottom,bottom-t*8.])
            span=raw if opened else width
            m=dict(width=span,aperture=top[20]-bottom[20],left=-span/2,right=span/2,lips=lips.tolist())
            if opened:
                m.update(cornerInsetMm=[(width-raw)/2]*2,pairedEnamel=dict(confidence=.95,
                    bands=dict(maxilla=dict(yMm=[anchor+lift-1.,anchor+lift-8.]))))
            return dict(mouth=m,alignmentMm=alignment,landmarks=lm)
        return SimpleNamespace(identity=dict(captureMode='compact',priorSha256=digest(TEMPLATE)),
                studies={k:sample(k=='stretch') for k in REAL})

    def test_limit_within_the_two_corresponding_tracks_and_registration(self):
        fit=self.fit()
        bounds=support(fit.studies,read_prior()['motion'])
        self.assertAlmostEqual(bounds['widthMm'],56.8)
        prior=read_prior()['motion']['full']
        self.assertAlmostEqual(bounds['upperRatio'],4.4/prior['lips'][1][20])
        # Moving the coordinate origin cannot affect relative travel.
        shifted=support(self.fit(anchor=-79.).studies,read_prior()['motion'])
        self.assertAlmostEqual(bounds['upperRatio'],shifted['upperRatio'])
        self.assertAlmostEqual(bounds['widthMm'],shifted['widthMm'])
        large=support(self.fit(outer=16.,inner=14.,lift=11.).studies,read_prior()['motion'])
        b,c=np.linspace(0.,2.,41),-np.linspace(0.,3.,41)
        width,upper,lower=limit(large,60.,b,c,np.zeros(41))
        self.assertEqual(width,60.)
        self.assertIs(upper,b)
        self.assertIs(lower,c)

    def test_noise_and_missing_or_conflicting_evidence_abstain(self):
        cases=[self.fit(alignment=3.),self.fit(outer=.6),self.fit(inner=-2.),self.fit(lift=.2)]
        for mutate in [
                lambda f:f.update(prior=True),
                lambda f:f.update(alignmentMm=np.nan),
                lambda f:f['mouth'].pop('cornerInsetMm'),
                lambda f:f['mouth'].pop('pairedEnamel'),
                lambda f:f['mouth']['pairedEnamel'].update(confidence=.3),
                lambda f:f['mouth']['pairedEnamel'].update(bands={}),
                lambda f:f['mouth']['pairedEnamel']['bands']['maxilla'].update(yMm=[-50.,-60.]),
                lambda f:f['mouth']['pairedEnamel']['bands']['maxilla'].update(yMm=[-60.,-59.])]:
            fit=self.fit()
            mutate(fit.studies['stretch'])
            cases.append(fit)
        for f in cases:self.assertIsNone(support(f.studies,read_prior()['motion']))

    def test_width_and_lift_are_bounded_without_moving_the_measured_jaw(self):
        f=self.fit()
        original=deepcopy(f)
        original.studies['stretch']['mouth'].pop('pairedEnamel')
        prior=targets(original)
        calibrated=targets(f)
        self.assertEqual(set(f.studies),set(REAL))
        for k,r in calibrated.studies.items():
            if k in REAL:
                self.assertIs(r,f.studies[k])
                continue
            self.assertTrue(r['prior'])
            self.assertNotIn('source',r)
            a,b=r['mouth'],prior.studies[k]['mouth']
            if k not in ('gentle','full','laugh'):
                self.assertEqual(a,b)
                continue
            self.assertLess(a['aperture'],b['aperture'])
            self.assertLessEqual(a['width'],b['width'])
            if k=='full':self.assertLess(a['width'],b['width'])
            self.assertGreater(a['width'],f.studies['neutral']['mouth']['width'])
            self.assertAlmostEqual(a['left']+a['right'],b['left']+b['right'])
            q=np.asarray(a['lips'])
            self.assertTrue(np.all(np.diff(q,axis=0)<=1.e-10))
            np.testing.assert_allclose(q[1,[0,-1]],q[2,[0,-1]])
            np.testing.assert_allclose(q[2:,20],np.asarray(b['lips'])[2:,20])
            self.assertAlmostEqual(a['aperture'],q[1,20]-q[2,20])

    def test_broad_supported_and_measured_smiles_untouched(self):
        f=self.fit(outer=22.,inner=20.,lift=12.)
        baseline=deepcopy(f)
        baseline.studies['stretch']['mouth'].pop('pairedEnamel')
        old=targets(baseline)
        for key,row in targets(f).studies.items():
            if row.get('prior'):self.assertEqual(row['mouth'],old.studies[key]['mouth'])
        f.identity['captureMode']='full'
        f.studies['full']=deepcopy(f.studies['stretch'])
        self.assertIs(targets(f),f)

    def arches(self,offset=0.,scale=1.):
        f=self.fit(outer=7.,inner=6.,lift=6.,alignment=.43)
        m=f.studies['stretch']['mouth']
        x=np.arange(-22.,22.5,.5)
        m['pairedEnamel'].update(centralPair=dict(xMm=(np.arange(-1.,2.)*8.*scale+offset).tolist()),
                edges=dict(maxilla=np.c_[x*scale+offset,x*0.-62.,x*0.-69.].tolist()))
        for r in f.studies.values():
            r['landmarks'][:,0]=r['landmarks'][:,0]*scale+offset
            mouth=r['mouth']
            for k in ('left','right'):mouth[k]=mouth[k]*scale+offset
            mouth['width']*=scale
        m['cornerInsetMm']=(np.array(m['cornerInsetMm'])*scale).tolist()
        return f

    def test_limit_lateral_excess_without_lowering_a_supported_centre(self):
        results=[]
        for offset,scale in [(0.,1.),(-12.2,1.1),(8.2,.9)]:
            f=self.arches(offset,scale)
            bound=support(f.studies,read_prior()['motion'])
            self.assertIsNotNone(bound['lateral'])
            self.assertAlmostEqual(bound['widthMm'],(.5*(52.+57.))*scale+.86)
            bound['upperRatio']=1.
            b=-57.+np.linspace(-.9,.9,41)
            c=b-12.*(1.-np.linspace(-1.,1.,41)**2)
            w,high,low=limit(bound,60.*scale,b,c,b*0.-63.)
            self.assertLess(w,60.*scale)
            self.assertLess(high[0],b[0])
            self.assertEqual(high[20],b[20])
            self.assertEqual(low[20],c[20])
            self.assertAlmostEqual(high[-1]-high[0],b[-1]-b[0])
            np.testing.assert_array_equal(high[[0,-1]],low[[0,-1]])
            self.assertTrue((high>=low).all())
            results.append(high)
            # One unexpectedly high edge is not enough to change either.
            b[:19]-=6.
            c[:19]-=6.
            self.assertIs(limit(bound,w,b,c,b*0.-63.)[1],b)
        for x in results[1:]:np.testing.assert_allclose(x,results[0])

    def test_no_lateral_bound_with_incomplete_or_conflicting_teeth(self):
        for change in (lambda p:p.update(centralPair=None),
                       lambda p:p['centralPair'].update(xMm=[-4.,6.,14.]),
                       lambda p:p['edges'].update(maxilla=p['edges']['maxilla'][:50]),
                       lambda p:p['edges'].update(maxilla=[[0.,1.]]),
                       lambda p:p['edges'].update(maxilla=[[x,t,-45.] for x,t,b in p['edges']['maxilla']])):
            f=self.arches()
            change(f.studies['stretch']['mouth']['pairedEnamel'])
            bounds=support(f.studies,read_prior()['motion'])
            self.assertIsNone(bounds['lateral'])
            self.assertAlmostEqual(bounds['widthMm'],57.86)
