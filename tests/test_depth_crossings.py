"""Continuity of detector segments on projected meshes."""
from pathlib import Path
import importlib.util
import numpy as np
import hashlib
import json
import sys
import unittest

STUDY=Path(__file__).resolve().parents[1]/'proof/78-depth'
sys.path.insert(0,str(STUDY.parents[1]/'pipeline'))
from depth import scanline,fusion
from depth.rays import View
from depth.camera import Camera
from raster import raster
spec=importlib.util.spec_from_file_location('crossings',STUDY/'crossings.py')
cross=importlib.util.module_from_spec(spec)
spec.loader.exec_module(cross)


class ProjectedEdgeWalk(unittest.TestCase):
    def strip(self,x,z=None):
        # The detector segment is y=0. Choose asymmetric rows so a vertex
        # on the scan mesh never coincides with the test line by accident.
        n=len(x)
        if z is None:
            z=np.linspace(38.,-19.,n)
        v=np.c_[np.repeat(x,2),np.tile([-1.,2.],n),np.repeat(z,2)]
        base=2*np.arange(n-1)[:,None]
        t=np.stack([base+[0,2,1],base+[1,2,3]],axis=1).reshape(-1,3)
        return v,t

    def walk(self,v,t,start,end,p=0.,q=1.):
        result,count,last=cross.trace(v,t,cross.neighbors(t),[[p,0.]],[[q,0.]],[start],[end])
        return result[0],count[0],last[0]

    def test_adjacent_centres_on_one_face_and_diagonal_are_continuous(self):
        v,t=self.strip([-1.,2.])
        self.assertEqual(self.walk(v,t,0,0,q=.25),('continuous',0,0))
        v,t=self.strip([-.3,1.1])
        self.assertEqual(self.walk(v,t,0,1),('continuous',1,1))
        self.assertEqual(self.walk(v,t,1,0,1.,0.),('continuous',1,0))

    def test_steep_tessellation_is_invariant_to_scale_and_winding(self):
        for count in (12,123):
            x=np.r_[-.01,np.linspace(.05,.95,count),1.01]
            v,t=self.strip(x)
            p=np.array([[0.,0.],[1.,0.]])
            for scale in (.01,1.,1024.):
                t[::2]=t[::2,::-1]
                outcome,steps,_=cross.trace(v*scale,t,cross.neighbors(t),p*scale,p[::-1]*scale,
                                     [0,len(t)-1],[len(t)-1,0])
                self.assertEqual(outcome.tolist(),['continuous']*2)
                self.assertEqual(steps.tolist(),[len(t)-1]*2)

    def test_turn_and_detached_limb_stay_active(self):
        v,t=self.strip([-.1,.4,.6,.35,1.1])
        self.assertEqual(self.walk(v,t,0,len(t)-1)[0],'turn')
        v,t=self.strip([-.1,.4,1.1])
        back=v.copy()
        back[:,2]-=50.
        # Foreground ends in mid-scan, exposing a second sheet.
        v=np.vstack([v,back])
        self.assertEqual(self.walk(v,np.vstack((t[:2],t+6)),0,5)[0],'open')
        # Projected continuation reaches the last pixel, but another
        # surface is in front there. A different first hit is not a match.
        self.assertEqual(self.walk(v,np.vstack((t,t+6)),0,7)[0],'other')

    def test_vertices_and_nonmanifold_ties_have_no_continuity_certificate(self):
        v,t=self.strip([-.1,.4,1.1])
        # Triple incidence at a seam.
        t=np.vstack((t,t[2]))
        self.assertEqual(self.walk(v,t,0,3)[0],'ambiguous')
        v,t=self.strip([-.1,.4,1.1])
        v[2,1]=0.
        self.assertNotEqual(self.walk(v,t,0,3)[0],'continuous')
        with self.assertRaises(ValueError):
            cross.neighbors(np.array([[0,1,1]]))

    def test_subpixel_hit_and_edge_not_an_interior_sample(self):
        v,t=self.strip([-.1,.4,.6,.35,1.1])
        a=scanline.adjacency(t)
        p,q=np.array([[0.,0.]]),np.array([[1.,0.]])
        for scale in (1.e-3,1.,1.e4):
            u=v.copy()
            u[:,2]*=scale
            edge=scanline.locate(u,t,a,p,q,[0],[len(t)-1])
            self.assertEqual(edge.status.tolist(),['fold'])
            self.assertEqual(set(edge.edge[0]),{4,5})
            np.testing.assert_allclose(edge.alpha,[.6],atol=5.e-7)
            np.testing.assert_allclose(edge.bary@v[edge.edge[0],:2],[[.6,0.]],atol=5.e-7)
            for shift,expected in [(1,.4),(-1,-.6),(2,1.4),(-2,-1.6)]:
                np.testing.assert_allclose(edge.distance(np.array([shift])),expected,atol=5.e-7)
            with self.assertRaises(ValueError):
                edge.distance([0])

    def test_gradient_and_interpolation_recover_tilted_boundary_velocity(self):
        # A diagonal fold, translated along its screen normal, advances
        # farther than the displacement on the horizontal scanline.
        v,t=self.strip([-.5,.25,.6,.4,1.2])
        v[:,0]+=v[:,1]*.2
        p,q=np.array([[0.,0.]]),np.array([[1.,0.]])
        def locate(projected):
            return scanline.locate(projected,t,scanline.adjacency(t),p,q,[1],[7])
        edge=locate(v)
        self.assertEqual(edge.status.tolist(),['fold'])
        self.assertAlmostEqual(edge.cosine[0],1/np.hypot(1.,.2),places=6)
        move=np.zeros_like(v)
        move[4,:2]=[.06,.02]
        move[5,:2]=[.01,-.03]
        expected=edge.normal[0]@(edge.bary[0]@move[edge.edge[0],:2])
        measured=(locate(v+move*.01).alpha[0]-locate(v-move*.01).alpha[0])/.02
        self.assertAlmostEqual(measured*edge.cosine[0],expected,places=5)

    def test_steep_depth_change_produces_no_subpixel_switch(self):
        v,t=self.strip([-1.,3.8,5.2,12.],[19.,19.,-2.,-2.])
        v[:,1]=np.tile([1.37,-12.1],len(v)//2)
        camera=Camera(np.eye(3),1.,[0.,0.,0.])
        valid=np.ones((10,11),bool)
        sensor=View('sensor',camera,np.where(np.indices(valid.shape)[1]<=5,16.,1.),valid)
        h,_,z=sensor.render(v,t)
        self.assertTrue((h>=0).all())
        np.testing.assert_allclose(z[:,4]-z[:,5],15.,atol=5.e-6)
        logs=[]
        maps=fusion.basis(np.tile([1.,0.,0.],(len(v),1)))
        self.assertFalse(list(scanline.constraints(v,t,sensor,maps,2.,1.,
                                               diagnostics=lambda *r: logs.extend(r[-1].status))))
        self.assertEqual(logs,['continuous']*10)

    def test_equal_step_still_moves_real_near_limb_and_respects_fixed_occluder(self):
        front,ft=self.strip([-1.,4.4],[21.,15.6])
        back,bt=self.strip([-1.,12.],[1.,1.])
        v,t=np.vstack((front,back)),np.vstack((ft,bt+4))
        v[:,1]=np.tile([1.37,-12.1],len(v)//2)
        valid=np.ones((10,11),bool)
        for unit in (1.,.001):
            camera=Camera(np.eye(3),1./unit,[0.,0.,0.])
            maps=fusion.basis(np.tile([1.,0.,0.],(len(v),1)))
            for sign in (-1,1):
                z=unit*np.where(np.indices(valid.shape)[1]<=4+sign,16.,1.)
                sensor=View('sensor',camera,z,valid)
                args=(v*unit,t,sensor,maps,unit*2.,unit)
                matrix,goal,w=list(scanline.constraints(*args))[0]
                self.assertEqual(set(matrix.nonzero()[1]),{2,3})
                self.assertTrue((w>0).all())
                np.testing.assert_allclose(matrix@np.ones(len(v)),1.)
                np.testing.assert_allclose(goal/unit,.6 if sign>0 else -.4,atol=5.e-7)
                occluder=((v[4:]+[0.,0.,50.])*unit,bt)
                self.assertFalse(list(scanline.constraints(*args,occluder=occluder)))

    def test_reject_invalid_geometry_or_segment(self):
        with self.assertRaises(ValueError):
            scanline.adjacency(np.array([[0.,1.,2.]]))
        with self.assertRaises(ValueError):
            scanline.adjacency(np.array([[0,0,2]]))
        v,t=self.strip([0.,1.])
        for q,a,b in [([1.,0.],[-1],[1]),([2.,0.],[0],[1]),([1.,0.],[0],[5])]:
            with self.assertRaises(ValueError):
                scanline.locate(v,t,scanline.adjacency(t),[[0.,0.]],[q],a,b)

    def test_tiny_detector_case_replays_both_folds_and_the_missed_pixel(self):
        source=json.loads((STUDY/'control/scan-witness.json').read_text())
        self.assertEqual(source['detector'],hashlib.sha256(Path(scanline.__file__).read_bytes()).hexdigest())
        camera=Camera(**source['camera'])
        x,y=source['x'],source['y']
        expected=source['cases']['sensor']['depth'][1][1]
        for key,row in source['cases'].items():
            faces=np.asarray(row['faces'])
            vertices=camera.project(np.asarray(row['vertices']))
            self.assertLess(len(faces),80)
            h,_,z=raster(vertices,faces,x+2,y+2)
            region=np.s_[y-1:y+2,x-1:x+2]
            np.testing.assert_array_equal(np.asarray(row['originalIDs'])[h[region]],row['hit'])
            np.testing.assert_array_equal(z[region],row['depth'])
            self.assertEqual(abs(z[y,x]-expected)<=source['tolerance'],key!='integer')
            for axis,interval in enumerate(row['limitsPx']):
                self.assertEqual(interval[0]<0.<interval[1],key!='integer')
                self.assertLess(interval[1]-interval[0],.02)
                self.assertEqual(len([s for s in row['envelopes'][axis] if s['face']==30042]),1)
            if key=='integer':
                for r in source['scans']:
                    p,q=map(np.asarray,(r['near'],r['far']))
                    rim=scanline.locate(vertices,faces,scanline.adjacency(faces),
                                        p[None],q[None],[h[p[1],p[0]]],[h[q[1],q[0]]])
                    self.assertEqual(rim.status[0],'fold')
                    self.assertAlmostEqual(rim.distance([1])[0],r['remainingPx'],places=9)

    def test_cold_starts_keep_the_original_bounds_and_holdout(self):
        def result(k):
            return json.loads((STUDY/'control'/(k+'.json')).read_text())
        control=result('scanline')
        self.assertTrue(control['identical'])
        self.assertEqual(control['sha256'],result('subpixel-control')['sha256'])
        self.assertTrue(any(g for g in control['checks']))
        for key in ('crossings','crossings-old-control','crossings-integer-control',
                    'crossings-interior-control','subpixel-control','scanline'):
            r=result(key)
            self.assertEqual(r['precision'],control['precision'])
            self.assertEqual(r['start'],control['start'])
            self.assertEqual(r['unchanged'],0.)
            self.assertEqual(set(r['exported']),{'front','left','rear','right','held'})
            for k,rec in r['exported'].items():
                d=rec['depth']
                self.assertEqual(d['tolerance'],control['start'][k]['depth']['tolerance'])
                self.assertEqual(d['valid'],control['start'][k]['depth']['valid'])
                missed={'front':54,'right':341} if key in ('crossings','crossings-old-control') else {}
                self.assertEqual(d['valid']-d['agreeing'],missed.get(k,0))


if __name__=='__main__':
    unittest.main()
