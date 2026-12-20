"""Directional relief inequalities on known surfaces and moving rays."""
from pathlib import Path
import sys
import unittest
from dataclasses import replace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from depth import chords,fusion,relative
from depth.rays import View
from depth.camera import Camera
from raster import raster


def fixture(unit=1.,offset=(20.25,20.125,0.)):
    pts = np.linspace(-20,20,11)
    x,y = np.meshgrid(pts,pts)
    v = np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]*unit
    ix = np.arange(x.size).reshape(x.shape)
    a,b,c,d = [k.ravel() for k in (ix[:-1,:-1],ix[:-1,1:],ix[1:,1:],ix[1:,:-1])]
    faces = np.vstack((np.c_[a,b,c],np.c_[a,c,d]))
    camera = Camera(np.eye(3),1./unit,offset)
    h,_,z = raster(camera.project(v),faces,41)
    normal = np.zeros((*h.shape,3))
    normal[...,2] = 1.
    obs = View('plane',camera,z,h>=0,normal=normal)
    pr = relative.Precision(3.*unit,((6.*unit,.8*unit),))
    maps = fusion.basis(np.tile([0.,0.,1.],(len(v),1)))
    return v,faces,obs,pr,maps


class ChordTest(unittest.TestCase):
    def test_integration_recovers_quartic_in_rotated_image_axes(self):
        for dx,dy in [(3.,0.),(0.,2.),(2.,2.),(1.,-1.)]:
            u = np.linspace(-1.,1.,5)
            z = 2.+.3*u-1.6*u*u+.6*u**3+.2*u**4
            slope = .3-3.2*u+1.8*u**2+.8*u**3
            k = slope/(dx**2+dy**2)
            n = np.c_[-dx*k,dy*k,np.ones_like(k)]
            n /= np.linalg.norm(n,axis=1)[:,None]
            self.assertAlmostEqual(chords.integral(n,dx,dy),chords.height(z))
            self.assertAlmostEqual(chords.integral(n[::-1],-dx,-dy),chords.height(z))

    def test_plane_and_correct_relief_ignore_incorrect_normals(self):
        v,t,obs,pr,maps = fixture()
        self.assertFalse(list(chords.rows(obs,v,t,maps,pr)))
        v[:,2] = 2.*np.exp(-(v[:,0]/5.)**2)
        h,_,z = obs.render(v,t)
        r = replace(obs,z=z,valid=h>=0)
        self.assertFalse(list(chords.rows(r,v,t,maps,pr)))
        self.assertFalse(list(chords.rows(replace(obs,normal=None),v,t,maps,pr)))

    def test_unsupported_ridge_derivative_and_units(self):
        # A non-integral offset keeps every ray off a shared edge, where
        # either adjacent triangle may be first and the derivative can jump.
        for unit in (1.,.001):
            v,t,obs,pr,maps = fixture(unit)
            v[:,2] = 2.*unit*np.exp(-(v[:,0]/(5.*unit))**2)
            stats = {}
            rows = list(chords.rows(obs,v,t,maps,pr,stats=stats))
            self.assertGreater(stats['active'],0)
            for block,target,w in rows:
                self.assertTrue(np.all(w>0))
                np.testing.assert_allclose(block@(-v[:,2]),target,atol=2.e-6*unit,rtol=0.)
            trial = stats['energy']/unit**4
            if unit==1.:
                mass = trial
            else:
                self.assertAlmostEqual(trial/mass,1.,places=5)

    def test_on_shared_edges_either_first_hit_reproduces_the_height(self):
        for unit in (1.,.001):
            v,t,obs,pr,maps = fixture(unit,offset=(20.,20.,0.))
            v[:,2] = 2.*unit*np.exp(-(v[:,0]/(5.*unit))**2)
            rows = list(chords.rows(obs,v,t,maps,pr))
            self.assertTrue(rows)
            for block,target,w in rows:
                np.testing.assert_allclose(block@(-v[:,2]),target,atol=2.e-6*unit,rtol=0.)

    def test_intermediate_obstruction_and_holes_break_the_span(self):
        v,t,o,p,maps = fixture()
        v[:,2] = np.exp(-(v[:,1]/7.)**2)
        h,_,z = o.render(v,t)
        from depth.rays import face_geometry
        cosine = face_geometry(v,t)[0]@o.camera.R[2]
        clear = list(chords.chords(o,h,z,cosine,p))
        self.assertTrue(any(np.any((y[0]<20)&(y[-1]>20)) for (y,_),_,_ in clear))
        for mode in ('mask','hit','normal','prior'):
            mask = o.valid.copy()
            cover = h.copy()
            norm = o.normal.copy()
            prior = np.ones_like(mask,dtype=float)
            if mode=='mask':
                mask[20] = False
            elif mode=='hit':
                cover[20] = -1
            elif mode=='normal':
                norm[20] = 0.
            else:
                prior[20] = 0.
            test = replace(o,valid=mask,normal=norm,confidence=prior)
            rows = list(chords.chords(test,cover,z,cosine,p))
            self.assertTrue(rows)
            for (y,x),_,_ in rows:
                self.assertFalse(np.any((y.min(0)<=20)&(y.max(0)>=20)),mode)

    def test_ridge_between_independent_estimates_is_unforced(self):
        v,t,o,p,maps = fixture()
        v[:,2] = 2.*np.exp(-(v[:,1]/7.)**2)
        h,_,z = o.render(v,t)
        # One field asks for twice this bend. The other is a flat normal.
        target = replace(o,z=z*2,valid=h>=0)
        self.assertFalse(list(chords.rows(target,v,t,maps,p)))


    def test_retention_prior_applies_to_original_inliers_only(self):
        v,t,o,p,maps = fixture()
        w = v.copy()
        w[:,2] += .4
        depth = o.z.copy()
        depth[:,10:20] += 2.8
        depth[:,20:] += 4.
        o = replace(o,z=depth,normal=None)
        stats = {}
        ((block,rhs,mass),) = list(chords.constraints(w,t,[o],maps,p,original=v,stats=stats))
        y,x = np.where(o.valid & (np.abs(o.z)<=p.absolute))
        self.assertEqual(len(y),len(mass))
        self.assertEqual(stats['plane']['active'],0)
        np.testing.assert_allclose(mass[x<10],1.)
        np.testing.assert_allclose(mass[x>=10],(3./.8)**2)
        np.testing.assert_allclose(block@np.full(len(v),-.4),rhs,atol=1.e-7)
        self.assertFalse(list(chords.constraints(w,t,[o],maps,p)))

    def test_actual_occluder_blocks_correction(self):
        v,t,o,p,maps = fixture()
        curved = v.copy()
        curved[:,2] = 2.*np.exp(-(v[:,1]/7.)**2)
        screen = v.copy()
        screen[:,2] = 4.
        self.assertTrue(list(chords.constraints(curved,t,[o],maps,p,original=v)))
        self.assertFalse(list(chords.constraints(curved,t,[o],maps,p,original=v,occluder=(screen,t))))


if __name__=='__main__':
    unittest.main()
