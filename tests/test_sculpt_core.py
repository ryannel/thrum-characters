"""Neutral sculpt regressions. Use generated solids and immutable sensor data."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"pipeline"), str(ROOT/".cache/surface80/deps")]
from base import unit
from depth.camera import Camera
from depth.shell.field import Exposure
from depth.shell.surface import topology,normals
from depth.shell.solid import density,remesh
from depth.shell.clip import crop
from depth.shell.boundary import loop
from depth.shell.volume import lattice,solve
from depth.shell.slopes import correction
from depth.shell.common_width import CommonLines
from depth.shell.patches import matches


def cube():
    v=np.float64([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                  [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    t=np.int32([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,4],[1,5,4],
                [1,2,5],[2,6,5],[2,3,6],[3,7,6],[3,0,7],[0,4,7]])
    return v,t


class SolidTest(unittest.TestCase):
    def test_fill_only_inaccessible_cavity_before_smoothing(self):
        from depth.shell.solid import fill_hidden
        z=np.zeros((36,36,36),'f')
        z[6:30,6:30,6:30]=1.
        z[12:22,12:22,12:22]=0.
        z[3:15,17,17]=0.
        z[6:12,7:10,7:10]=0.
        z[12:16,11,11]=.65
        fixed,count=fill_hidden(z,.49,1)
        self.assertGreater(count,600)
        self.assertEqual(fixed[17,17,17],1.)
        np.testing.assert_array_equal(fixed[:10],z[:10])
        self.assertEqual(fixed[12,11,11],z[12,11,11])
        self.assertEqual(fill_hidden(z,.49,0)[1],0)
        z[3:15,14:20,14:20]=0.
        self.assertEqual(fill_hidden(z,.49,1)[1],0)

    def test_one_outside_independent_of_nested_parts(self):
        v,t=cube()
        full,origin=density(v,t,.1,4)
        both,other=density(np.vstack([v,.58*v]),np.vstack([t,t+8]),.1,4)
        np.testing.assert_array_equal(origin,other)
        np.testing.assert_allclose(full,both)
        self.assertAlmostEqual(full.sum()*.001,8.,places=4)
        x,f,state=remesh(v,t,2.,pitch=.06)
        self.assertTrue(state['closed'])
        self.assertEqual(state['euler'],2)
        y,u,_=remesh(v*11,t,22.,pitch=.06)
        np.testing.assert_array_equal(u,f)
        np.testing.assert_allclose(y,x*11,atol=.00002)

    def test_open_inputs_and_mixed_boundaries_fail(self):
        v,t=cube()
        w,f=crop(v,t,2,-.375)
        ids=loop(f,len(w))
        self.assertEqual(len(ids),8)
        self.assertTrue(np.all(w[ids,2]==-.375))
        with self.assertRaises(ValueError):density(w,f,.125,4)
        with self.assertRaises(ValueError):loop(np.vstack([f,f+len(w)]),len(w)*2)

    def test_continuous_displacement_cannot_move_a_locked_axis(self):
        v,t=cube()
        matrix,_=lattice(v,.83)
        np.testing.assert_allclose(np.asarray(matrix.sum(1)),1.,atol=1.e-10)
        unit_x=np.broadcast_to([.13,.14,0.],v.shape)
        weight=np.full(len(v),7.)
        axes=np.broadcast_to(np.diag([1.,1.,0.]),(len(v),3,3))
        locks=np.ones(len(v))
        move=solve(v,[(v,unit_x,axes,weight)],.83,locks,reg=.04)
        np.testing.assert_allclose(move,unit_x,atol=.002)
        locks[0]=0.
        locked=solve(v,[(v,unit_x,axes,weight)],.83,locks,reg=.04)
        np.testing.assert_array_equal(locked[0],np.zeros(3))
        opposite=solve(v,[(v,unit_x,axes,weight),(v,-unit_x,axes,weight)],.83,locks,reg=.04)
        np.testing.assert_allclose(opposite,0.,atol=1.e-12)


class ReliefTest(unittest.TestCase):
    def test_exported_normal_derivative_on_curved_and_open_fans(self):
        from depth.shell.normal_jacobian import derivative,assemble
        rng=np.random.default_rng(42)
        v,t=cube()
        v=v.astype(float)
        axis=unit(rng.normal(size=v.shape))
        step=rng.normal(size=len(v))
        for faces in (t,t[:-2]):
            initial=normals(v,faces)
            current,mass,J=derivative(v,faces,axis)
            np.testing.assert_allclose(current,initial,atol=2.e-8)
            self.assertTrue(np.all(mass>0))
            h=1.e-5
            actual=(normals(v+h*axis*step[:,None],faces)-normals(v-h*axis*step[:,None],faces))/(2*h)
            np.testing.assert_allclose(np.column_stack([a@step for a in J]),actual,atol=1.e-7)
            K,f=assemble(v,faces,axis,current,current,np.ones(len(v)))
            self.assertGreaterEqual(step@(K@step),-1.e-8)
            np.testing.assert_array_equal(f,0.)

    def test_strain_projection_locks_correct_shape_and_recovers_tilt(self):
        from depth.shell.strain_fit import project
        from scipy.sparse.linalg import spsolve
        # A nonuniform triangulation catches inconsistent area weighting.
        v=np.float32([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],[.31,-.42,0]])
        t=np.int32([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        axis=normals(v,t)
        weights=np.ones(len(v),'f')
        for s in (1.,13.):
            a,b,_=project(v*s,t,axis,axis,axis,weights,4.*s,.05)
            np.testing.assert_array_equal(b,np.zeros(len(v)))
            self.assertGreater(np.linalg.eigvalsh(a.toarray()).min(),0.)
            wanted=unit(axis+[-.23,.12,0])
            aa,bb,_=project(v*s,t,axis,axis,wanted,weights,5.*s,.025)
            d=spsolve(aa,bb)/s
            np.testing.assert_allclose(d,v[:,0]*.23-v[:,1]*.12,atol=.023)

    def test_area_guide_is_invariant_to_scale_and_translation(self):
        from depth.shell.field_axis import field_axis
        from depth.shell.surface import subdivide
        v,t=cube()
        for _ in range(3):v,t=subdivide(v,t)
        a=field_axis(v,t,.23)
        b=field_axis(v*4.+[.1,2.,9.],t,.92)
        np.testing.assert_allclose(a,b,atol=.00001)
        self.assertTrue(np.all(np.sum(v*a,axis=1)>.91))

class SensorTest(unittest.TestCase):
    def test_zero_displacement_at_a_correct_surface_and_recover_a_new_fold(self):
        y,x=np.mgrid[-40:41,-40:41].astype('f')
        bump=np.exp(-(x*x+y*y)/(2*6.**2))*1.4
        dy,dx=np.gradient(bump)
        target=unit(np.stack([-dx,dy,np.ones_like(x)],2))
        flat=target*0+[0.,0.,1.]
        good=np.ones(x.shape,bool)
        for radius in (.17,1.,100.):
            still=correction(bump*radius,target,target,good,1./radius,24.*radius)
            self.assertTrue(np.array_equal(still,np.zeros_like(bump)))
            change=correction(bump*0,flat,target,good,1./radius,24.*radius)
            amplitude=(change[40,40]-change[40,0])/radius
            self.assertGreater(amplitude,1.22)
            self.assertLess(amplitude,1.41)
            blocked=correction(bump*0,flat,target,~good,1./radius,24.*radius)
            self.assertTrue(np.all(blocked==0))

    def test_patch_offsets_preserve_pixel_sign_and_reject_flat_samples(self):
        y,x=np.mgrid[-64:65,-64:65].astype('f')
        mask=np.ones(y.shape,bool)
        def feature(u,v):
            z=np.exp(-(u*u+v*v)/(2*6.**2))
            return unit(np.dstack((u*z*.24,v*z*.24,np.ones_like(z))))
        model=feature(x,y)
        target=feature(x-7,y+3)
        pc=matches(model,mask,target,mask,60.)
        good=pc[:,4]>.18
        self.assertGreater(good.sum(),2)
        np.testing.assert_allclose(np.median(pc[good,2:4],axis=0),[7,-3],atol=.24)
        self.assertFalse(matches(model*0,mask,target,mask,60.).size)

    def test_common_axis_uses_only_projected_widths(self):
        y,x=np.mgrid[-40:41,-40:41]
        mask=x*x+y*y<=36**2
        fields=[]
        for i,degrees in enumerate([(0,0),(90,0),(0,90)]):
            r=Rotation.from_euler('xy',degrees,degrees=True).as_matrix()
            c=Camera(r,36.,np.array([40.,40.,0.]))
            fields.append(Exposure(str(i),c,mask,np.where(mask,14.*i,0.),
                          np.dstack((x,-y,np.ones_like(x))),mask))
        frame=CommonLines(fields,1.,np.zeros(3))
        p=np.zeros((3,7))
        np.testing.assert_allclose(frame.residual(p),0.,atol=1.e-6)
        p[2,5]=.1
        self.assertGreater(abs(frame.residual(p)).max(),.099)
        p[:,6]+=100.
        self.assertLess(abs(frame.residual(p)).max(),.101)


class WidthTest(unittest.TestCase):
    def test_projected_motion_constrains_only_observed_axis(self):
        from depth.shell.envelope import interpolate
        x=np.column_stack([np.linspace(-2.,2.,101),np.zeros((101,2))])
        def strip(axis):
            return [x,np.array(axis),np.full(101,.7),np.full(101,.04)]
        a=interpolate(x,[strip([0.,1.,0.])],.32,.08)
        b=interpolate(x,[strip([0.,1.,0.]),strip([0.,0.,1.])],.32,.08)
        np.testing.assert_array_equal(a[:,[0,2]],0.)
        np.testing.assert_array_equal(b[:,0],0.)
        np.testing.assert_allclose(b[:,1],a[:,1],atol=.00001)
        np.testing.assert_allclose(b[50,1:],[.645,.645],atol=.04)

    def test_cull_preserves_triangle_ids_and_barycentrics(self):
        from depth.section import raster_camera
        c=Camera(np.eye(3),1.,np.zeros(3))
        q=np.float32([[0,0,2],[0,6,2],[6,0,2],[0,0,5],[0,6,5],[6,0,5]])
        t=np.int32([[3,5,4],[0,1,2]])
        hit,b,z=raster_camera(c,q,t,8,8,exterior_only=True)
        self.assertEqual(hit[1,2],1)
        self.assertEqual(z[1,2],2.)
        np.testing.assert_allclose(b[1,2],[1/6,2/6],atol=1.e-6)
        both,_,z2=raster_camera(c,q,t,8,8)
        self.assertEqual(both[1,2],0)
        self.assertEqual(z2[1,2],5.)

    def test_oblique_open_attachment_has_one_boundary(self):
        from depth.shell.cuff import Termination,trim
        from depth.shell.surface import subdivide
        v,t=cube()
        for _ in range(3):v,t=subdivide(v,t)
        c=Termination(np.zeros(2),np.ones(2),np.ones(1),np.array([-.31,.02,-.20]),.8,1.)
        w,f,info=trim(v,t,c)
        ids=loop(f,len(w))
        self.assertEqual(len(ids),info['boundary'])
        np.testing.assert_allclose(w[ids,1],c.height(c.phase(w[ids][:,[0,2]])),atol=1.e-6)

    def test_depth_calibration_uses_no_candidate_surface(self):
        from depth.shell.optics import recover
        y,x=np.mgrid[-64:65,-64:65]/48.
        sq=x*x+y*y
        z=np.sqrt(np.maximum(0.,1.-sq))
        n=np.dstack((x,-y,z))
        plates=[]
        for i,degrees in enumerate((0.,48.,93.,-49.,-95.)):
            c=Camera(Rotation.from_euler('y',degrees,degrees=True).as_matrix(),48.,[64.,64.,0.])
            raw=z*.68+.041 if i==1 else z
            plates.append(Exposure(str(i),c,sq<1.,raw,n,sq<1.))
        fit=recover(plates,1.,lens=False,pose=False,schedule=((.029,2,7),),strength=.003)
        row=fit['paired']['1']
        self.assertGreater(fit['range']['1']['gain'],1.32)
        self.assertLess(row['adjusted']['depth'][0],row['previous']['depth'][0]*.15)
        self.assertEqual(fit['cameras']['0'],plates[0].camera.record())


    def test_ray_only_detail_cannot_slide_a_pixel_or_move_an_exact_plane(self):
        from depth.section import Portrait
        from depth.shell.slopes import fit
        y,x=np.mgrid[0:65,0:65]
        q=np.stack([x,y,.0*x],2).reshape(-1,3)
        idx=np.arange(len(q)).reshape(x.shape)
        a=idx[:-1,:-1].ravel()
        t=np.int32(np.vstack((np.c_[a,a+65,a+1],np.c_[a+1,a+65,a+66])))
        mask=(x>=2)&(x<=62)&(y>=2)&(y<=62)
        bump=np.exp(-((x-30.)**2+(y-33.)**2)/45.)
        gy,gx=np.gradient(bump)
        target=unit(np.dstack((-gx,gy,np.ones_like(x))))
        flat=target*0.+[0.,0.,1.]
        for k in (0.,.004):
            c=Portrait(np.eye(3),1.,[32.,32.,0.],[28.,29.],k)
            v=c.unproject(q)
            def same_axis(n):
                e=Exposure('a',c,mask,np.zeros_like(bump,'f'),np.float32(n),mask)
                return fit(v,t,[e],48.,np.ones(len(v)),pitch=.015,ray=1.,reach=.3)[0]
            stationary=same_axis(flat)
            np.testing.assert_allclose(stationary,0.,atol=.000001)
            shifted=same_axis(target)
            self.assertGreater(shifted[:,2].max(),.72)
            np.testing.assert_allclose(c.project(v+shifted)[:,:2],q[:,:2],atol=.00001)


class OccludingTest(unittest.TestCase):
    def test_move_internal_border_on_near_layer_without_changing_flat_surface(self):
        from depth.shell.occluding import edges,evidence
        yy,xx=np.mgrid[:80,:96]
        for unit_mm in (1.,13.):
            c=Camera(np.eye(3),2./unit_mm,np.array([48.,40.,0.]))
            def border(index):
                z=np.where(xx<index,12.,1.)*unit_mm
                return edges(z,np.ones_like(xx,bool),c.scale,2*unit_mm)
            left,right=border(37),border(43)
            row,stats=evidence(right,left,c,40*unit_mm)
            p,axis,change,w=row
            self.assertEqual(len(w),80)
            np.testing.assert_allclose(p[:,2],12.*unit_mm)
            np.testing.assert_allclose(axis[:,0],1.,atol=.00001)
            self.assertTrue(np.all(change < -2*unit_mm))
            self.assertGreater(w.mean(),0.)
            self.assertAlmostEqual(stats['render']['nearMm'][0],3*unit_mm,places=5)
            stationary,_=evidence(right,right,c,40*unit_mm)
            np.testing.assert_allclose(stationary[2],0.,atol=1.e-6)
            opposite=edges(np.where(xx<37,1.,12.)*unit_mm,np.ones_like(xx,bool),c.scale,2*unit_mm)
            other,_=evidence(right,opposite,c,40*unit_mm)
            self.assertEqual(float(np.sum(other[3])),0.)

    def test_hidden_foreground_cannot_overtake_a_fitted_visibility_boundary(self):
        from depth.shell.occluding import edges
        from depth.shell.clearance import constrain,respect
        y,x=np.mgrid[:80,:96]
        for factor in (1.,.1,10.):
            c=Camera(np.eye(3),2./factor,np.array([48.,40.,0.]))
            depth=np.where(x<49,15.,3.)*factor
            edge=edges(depth,np.ones_like(depth,bool),c.scale,2*factor)
            v=np.array([[.25,0.,15.],[-.25,0.,10.],[-.25,0.,3.],[.75,0.,12.]])*factor
            proposal=np.array([[1.,-1.,2.],[2.,-1.,2.],[3.,-1.,2.],[-.75,-1.,2.]])*factor
            row=constrain(v,c,edge,edge,40*factor)
            q=v+respect(v,None,proposal,[row],smooth=0)
            np.testing.assert_allclose(q[:2,0]/factor,.25,atol=.00001)
            np.testing.assert_allclose(q[:,1:],(v+proposal)[:,1:])
            np.testing.assert_allclose(q[2:],(v+proposal)[2:])
            fixed=respect(v,None,np.zeros_like(v),[row],smooth=0)
            np.testing.assert_allclose(fixed,0.)

    def test_contour_retention_has_memory_and_free_ray_axis(self):
        from depth.shell.anchors import accumulate
        v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],'f')
        t=np.array([[0,1,2],[0,2,3]])
        for length in (.2,1.,8.):
            p=v*length
            row=(p[:2],np.array([0,1.,0.]),np.zeros(2),np.full(2,length))
            anchor=accumulate(p,t,[row],length*.8,0.)
            forward=np.tile([0.,0.,1.],(4,1))
            away=p+np.float32([0,length*.13,0])
            k,f=anchor.project(away,forward,np.full(4,length**2),1.)
            np.testing.assert_allclose(k,0.)
            np.testing.assert_allclose(f,0.)
            k,f=anchor.project(away,forward[:,::-1][:,[1,0,2]],np.full(4,length**2),1.)
            self.assertTrue(np.all(k>0.))
            np.testing.assert_allclose(f/k,-length*.13,rtol=1.e-5)
            if length==.2:
                baseline=k
            else:
                np.testing.assert_allclose(k,baseline,rtol=1.e-5)

    def test_outline_observes_normal_motion_only_at_actual_layer(self):
        from depth.shell.occluding import outline,match_outline
        y,x=np.mgrid[:60,:72]
        for scale in (.2,2.,20.):
            c=Camera(np.eye(3),scale,np.array([36.,30.,0.]))
            def border(a):
                mask=(y-x)<a
                return outline(mask,np.where(mask,10./scale,-1.e4),scale,radius=2.)
            p,axis,d,w=match_outline(border(0),border(3),c,70./scale)
            keep=(w>.3/scale)&(abs(p[:,1]*scale)<14)
            self.assertTrue(keep.any())
            np.testing.assert_allclose(p[:,2]*scale,10.)
            np.testing.assert_allclose(axis[keep,0],axis[keep,1],atol=.001)
            self.assertGreater((d[keep]*scale).mean(),1.7)
            fixed=match_outline(border(1),border(1),c,70./scale)
            np.testing.assert_array_equal(fixed[2],0.)

    def test_holes_and_outside_do_not_create_occlusions(self):
        from depth.shell.occluding import edges
        yy,xx=np.mgrid[:40,:48]
        mask=(xx>8)&(xx<41)&(yy!=7)
        z=np.where(mask,.15*xx,-1.e4)
        line=edges(z,mask,2.,2.)
        self.assertEqual(len(line.xy),0)

class DetailTest(unittest.TestCase):
    def test_detect_erasure_and_false_relief_independently_of_coverage(self):
        from depth.shell.deviation import diagnose
        yy,xx=np.mgrid[:80,:96]
        one=np.ones_like(xx,'f')
        src=unit(np.stack((.4*np.sin(xx*.6),.2*np.sin(yy*.45),one),axis=-1)).astype('f')
        mask=one>0
        flat=np.zeros_like(src)
        flat[:,:,2]=1.
        def fit(a,b):
            return diagnose(one,one,a,b,mask,mask,mask,mask,40.,2.)
        same,regions=fit(src,src)
        self.assertAlmostEqual(same['detail']['gain'],1.)
        self.assertFalse(any(regions.values()))
        lost,regions=fit(src,flat)
        self.assertGreater(len(regions['soft']),0)
        self.assertFalse(regions['extra'])
        self.assertAlmostEqual(lost['detail']['gain'],0.,places=5)
        extra,regions=fit(flat,src)
        self.assertGreater(len(regions['extra']),0)
        self.assertFalse(regions['soft'])
        self.assertIsNone(extra['detail']['gain'])

    def test_same_energy_at_wrong_pixel_loses_signed_agreement(self):
        from depth.shell.deviation import detail
        yy,xx=np.mgrid[:80,:96]
        z=np.ones_like(xx,'f')
        u=np.sin(xx*np.pi/6)
        src=np.stack((u,z,z),axis=-1)
        shifted=np.roll(src,6,axis=1)
        region,_,_=detail(src,shifted,z>0,80.)
        data=region(slice(None),slice(None))
        self.assertAlmostEqual(data['gain'],-1.,places=4)
        self.assertAlmostEqual(data['amplitude'],1.,places=4)

class ConeTest(unittest.TestCase):
    def test_infeasible_silhouette_witness_in_mixed_cameras(self):
        from depth.shell.compatible import Cones,cone
        from depth.section import Sensor
        from types import SimpleNamespace
        def camera(yaw,k=0.):
            r=Rotation.from_euler("y",yaw,degrees=True).as_matrix()
            return Sensor(r,4.,np.array([60.,60.,0.]),np.array([60.,60.]),k,1.05)
        yy,xx=np.mgrid[:121,:121]
        source=(abs(xx-60)<=30)&(abs(yy-60)<=29)
        first=camera(0)
        second=camera(90,.004)
        peers=[SimpleNamespace(name=str(i),camera=c,domain=source)
               for i,c in enumerate([first,second])]
        bounds=Cones.collect(peers,padding=0.)
        screen=camera(-16,.003)
        inside=bounds.feasible(screen,source.shape)
        more=bounds.feasible(screen,source.shape,.8)
        self.assertTrue(inside[60,60])
        self.assertTrue((inside<=more).all())
        self.assertGreater(more.sum(),inside.sum())
        for x,y in [(60,60),(100,87),(95,31),(70,25),(79,74)]:
            row=bounds.witness(screen,[x,y])
            self.assertEqual(inside[y,x],row['requiredMm']<=1.e-7)
            self.assertEqual(more[y,x],row['requiredMm']<=.8000001)
        p=second.unproject(np.array([[90.,60.,-1.],[90.,60.,1.]]))
        val=cone(second,source,padding=0.)
        np.testing.assert_allclose((p@val[:,:3].T+val[:,3]).max(1),0.,atol=1.e-7)

    def test_missing_rows_cannot_reduce_the_denominator(self):
        from depth.shell.deviation import widths
        y,x=np.mgrid[:36,:43]
        ref=(x>10)&(x<30)
        sculpt=ref&(x<28)&(y<28)
        a=widths(ref,sculpt,2.)
        self.assertEqual(a['rows']['missing'],8)
        self.assertEqual(a['rows']['right']['offsetMm'],-1.)
        self.assertEqual(a['columns']['missing'],2)
        self.assertEqual(a['rows']['shared']+a['rows']['missing'],36)

class TangentsTest(unittest.TestCase):
    def test_tangency_of_a_single_solid_in_mixed_views(self):
        from depth.shell.tangency import Tangents
        from depth.section import Sensor
        from types import SimpleNamespace
        import cv2
        v,t=cube()
        v*=np.array([.78,1.1,.44])
        v+=np.array([.08,-.13,.3])
        fields=[]
        for i,k in enumerate([0.,.04,.07,.065]):
            r=Rotation.from_euler('xy',[(0,0),(2,72),(66,12),(-18,145)][i],degrees=True).as_matrix()
            c=Sensor(r,115.,np.array([207.,230.,.8]),np.array([220.,220.]),k,.92)
            m=np.zeros((441,441),'uint8')
            uv=np.rint(c.project(v)[:,:2]).astype('int32')
            cv2.fillConvexPoly(m,cv2.convexHull(uv),1)
            fields.append(SimpleNamespace(name=str(i),camera=c,domain=m>0))
        frame=Tangents(fields,2.,np.array([.21,-.19,.25]))
        par=np.zeros((4,7))
        self.assertLess(abs(frame.residual(par)).max(),.009)
        par[:,6]=1.
        self.assertLess(abs(frame.residual(par)).max(),.009)
        par[2,5]=.09
        self.assertGreater(abs(frame.residual(par)).max(),.06)

    def test_curvature_prior_respects_measured_structure_and_missing_support(self):
        from depth.shell.fairing import excess
        y,x=np.mgrid[:80,:96]
        surface=unit(np.dstack([.35*np.sin(x*.17),.15*np.cos(y*.11),np.ones_like(x)]))
        mask=(x>10)&(x<70)&(y>15)&(y<73)
        flat=np.zeros_like(surface)
        flat[:,:,2]=1.
        np.testing.assert_array_equal(excess(surface,surface,mask,6.),0.)
        np.testing.assert_array_equal(excess(flat,surface,mask,6.),0.)
        actual=excess(surface,flat,mask,6.)
        self.assertTrue((actual[mask]>.9).all())
        np.testing.assert_array_equal(actual[~mask],0.)

    def test_diffusion_uses_relative_support_and_rigid_shift_does_not_change_it(self):
        from depth.shell.fairing import remove
        v,t=cube()
        a,_=remove(v,t,[],1.,protect=0,radius=.4)
        b,_=remove(v*25.+19.,t,[],25.,protect=0,radius=.4)
        np.testing.assert_allclose(25.*a,b,atol=1.e-5)

class RecessTest(unittest.TestCase):
    def test_partial_visibility_still_requires_an_enclosed_basin(self):
        from depth.shell.recess import enclosure
        x,y=np.mgrid[-52:53,-52:53].astype('f')
        center=np.array([52.,52.])
        for scale in (.01,1.,10.):
            for region,enclosed in [(x*x+y*y<14.**2,1.),(np.abs(x)<14.,0.),
                          (x>0.,0.)]:
                z=scale*(1.-np.float32(region))
                self.assertEqual(enclosure(z,np.ones_like(region),center,14.*np.eye(2),scale),enclosed)
                self.assertEqual(enclosure(z,np.zeros_like(region),center,14.*np.eye(2),scale),0.)
        # A partial confirmation must not manufacture a duplicate cut.
        from dataclasses import replace
        from depth.shell.recess import Aperture,shared
        r=Rotation.from_euler('y',43,degrees=True).as_matrix()
        a=Aperture("a",np.zeros(3),np.eye(3)[2],np.eye(3)[:2],np.array([.03,.06]),.99,.1,.9,.03)
        b=replace(a,view="b",ray=r[2],axes=r[:2],radius=a.radius*.3)
        offered=list(shared([a,b],1.,common='partial'))
        self.assertEqual(len(offered),1)
        self.assertIs(offered[0][0],a)
        self.assertFalse(list(shared([a,replace(b,closed=0.)],1.,common='partial')))
        self.assertFalse(list(shared([replace(a,closed=0.),b],1.,common='partial')))

    def test_projected_radii_need_a_common_width_to_certify_a_cut(self):
        from dataclasses import replace
        from depth.shell.recess import Aperture,shared
        for span in (.1,1.,1000.):
            def observation(degrees,name):
                r=Rotation.from_euler('y',degrees,degrees=True).as_matrix()
                return Aperture(name,np.zeros(3),r[2],r[:2],
                                span*np.array([.025,.04]),.95,span*.1,.9,.0)
            a=observation(0.,'a')
            b=observation(45.,'b')
            self.assertEqual(a.common_width(b),1.)
            self.assertEqual(a.common_width(replace(b,x=b.ray*span)),1.)
            self.assertEqual(a.common_width(replace(b,x=a.ray*span)),1.)
            self.assertEqual(a.common_width(replace(b,x=np.array([0.,.11,0.])*span)),0.)
            self.assertEqual(a.common_width(replace(b,view='copy',ray=a.ray)),0.)
            # Two independent views see the same opening, including when
            # one of the other directions is very foreshortened.
            self.assertEqual(a.common_width(replace(b,radius=b.radius*[.25,1.])),1.)
            self.assertEqual(len(list(shared([a,b],span,common=True))),2)
            line=replace(b,radius=b.radius*[1.,3.])
            self.assertFalse(list(shared([a,line],span,common=True)))
            self.assertFalse(list(shared([a,replace(a,view="copy")],span,common=True)))

    def sensor(self, *, solid=False, plain=False):
        y,x=np.mgrid[-64:65,-64:65]/160.
        r=np.sqrt(x*x+y*y)
        q=np.stack([x,y,.0*x],2).reshape(-1,3)
        idx=np.arange(len(q)).reshape(x.shape)
        a=idx[:-1,:-1].ravel()
        t=np.int32(np.vstack((np.c_[a,a+129,a+1],np.c_[a+1,a+129,a+130])))
        mask=r<.378
        z=-.14*np.exp(-(r/.046)**4)
        if solid:z*=0
        gy,gx=np.gradient(z)
        n=unit(np.dstack((-160.*gx,160.*gy,np.ones_like(x))))
        tone=np.where((r<.057)&(not plain),22,154).astype('uint8')
        c=Camera(np.eye(3),160.,[64.,64.,0.])
        return Exposure('test',c,mask,z,n,mask,luminance=tone),q*[1,-1,1],t

    def test_pigment_and_unsupported_concavity_cannot_carve_a_flat_sheet(self):
        from depth.shell.recess import paired
        for kwargs in [dict(solid=True),dict(plain=True),dict()]:
            e,p,t=self.sensor(**kwargs)
            change,_=paired(p,t,[e],1.)
            np.testing.assert_array_equal(change,0.)
            if kwargs:
                change,_=paired(p,t,[e],1.,single=1.)
                np.testing.assert_array_equal(change,0.)

    def test_recover_a_missing_depression_but_not_twice(self):
        from depth.shell.recess import paired
        e,v,t=self.sensor()
        move,_=paired(v,t,[e],1.,single=1.)
        self.assertLess(float(move[:,2].min()),-.04)
        np.testing.assert_allclose(move[:,:2],0,atol=1.e-6)
        np.testing.assert_allclose(move[np.abs(v[:,0])>.15],0,atol=1.e-6)
        v[:,2]=e.z.ravel()
        move,_=paired(v,t,[e],1.,single=1.)
        np.testing.assert_allclose(move,0,atol=1.e-4)


    def test_pixel_residual_comes_from_visible_faces_only(self):
        from depth.shell.pixel_fit import accumulate
        from depth.shell.match import raster_normals
        from dataclasses import replace
        e,v,t=self.sensor()
        v[:,2]=e.z.ravel()
        n=normals(v,t)
        ref,seen,d=raster_normals(e.camera,e.z.shape[::-1],v,t,n,exterior_only=True)
        self.assertTrue(np.all(seen[e.domain]))
        correct=replace(e,normal=ref,z=d)
        points=np.float32(np.vstack((v,v-[0,0,.4])))
        both=np.int32(np.vstack((t,t+len(v))))
        surface=normals(points,both)
        def run(image,chunk=128000):
            return accumulate(points,both,image,surface,surface,1.,.005,.0,1.,chunk=chunk)
        ids,w,delta,move,valid=run(correct)
        self.assertGreater(valid,1000)
        self.assertTrue(np.all(ids<len(v)))
        self.assertGreater(len(w),1000)
        np.testing.assert_allclose(delta,0.,atol=2.e-6)
        np.testing.assert_allclose(move,0.,atol=2.e-6)
        other=replace(correct,z=d+.04,normal=unit(ref+[.15,0.,0.]))
        j,u,h,step,_=run(other,49)
        self.assertAlmostEqual(float(np.median(step)),.04,places=5)
        self.assertGreater(float(np.median(h[:,0])),.14)
        self.assertEqual(len(run(replace(correct,valid=e.valid&False))[0]),0)

    def test_carve_requires_matching_evidence_and_respects_intact_folds(self):
        from dataclasses import replace
        from depth.shell.recess import carve
        for kwargs in [dict(solid=True),dict(plain=True),dict()]:
            e,v,t=self.sensor(**kwargs)
            q,_=carve(v,t,[e],1.,increment=2)
            np.testing.assert_array_equal(q,0.)
            f=replace(e,name='second',camera=Camera(
                Rotation.from_euler('y',17,degrees=True).as_matrix(),160.,[64.,64.,0.]))
            q,_=carve(v,t,[e,f],1.,increment=2)
            if kwargs:
                np.testing.assert_array_equal(q,0.)
            else:
                self.assertLess(float(q[:,2].min()),-.025)
                np.testing.assert_allclose(q[np.abs(v[:,0])>.2],0,atol=1.e-6)
                f=replace(f,valid=f.valid&False)
                q,_=carve(v,t,[e,f],1.,increment=2)
                np.testing.assert_array_equal(q,0.)
                v[:,2]=e.z.ravel()
                q,_=carve(v,t,[e],1.,single=1.,increment=2)
                np.testing.assert_allclose(q,0,atol=1.e-4)

    def test_analytic_sensor_differential_includes_aspect_and_perspective(self):
        from depth.shell.screen import differential
        from depth.section import Sensor
        q=np.array([[51.,18.,4.],[26.,34.,-3.]])
        for c in [Camera(np.eye(3),4.,[50.,50.,0.]),
                  Sensor(Rotation.from_euler('xyz',[.23,.7,.5]).as_matrix(),4.,
                      [50.,50.,-5.],[44.,31.],.014,1.14)]:
            u,w,r=differential(c,q)
            p=c.unproject(q)
            for vec in np.eye(3):
                d=(c.project(p+vec*1.e-5)-c.project(p-vec*1.e-5))/2.e-5
                np.testing.assert_allclose(d[:,0],u@vec,atol=1.e-6)
                np.testing.assert_allclose(d[:,1],w@vec,atol=1.e-6)
            np.testing.assert_allclose(c.project(p+r),q+[0,0,1.],atol=1.e-6)

    def test_image_shift_and_range_are_independent_equations(self):
        from depth.shell.screen import fit
        from dataclasses import replace
        e,v,t=self.sensor(solid=True)
        v=np.float32(v)
        move,_=fit(v,t,[e],1.,pitch=.004,radius=.064,exterior=True)
        np.testing.assert_allclose(move,0,atol=1.e-6)
        step,_=fit(v,t,[replace(e,z=e.z+.018)],1.,pitch=.004,radius=.064,exterior=True)
        np.testing.assert_allclose(step[:,:2],0.,atol=1.e-6)
        self.assertGreater(float(step[len(v)//2,2]),.011)
        v[:,2]=-.08*np.exp(-np.sum(v[:,:2]**2,axis=1)/.008)
        from depth.shell.match import raster_normals
        ref,seen,d=raster_normals(e.camera,e.z.shape[::-1],v+[.025,0,0],t,normals(v,t),exterior_only=True)
        a,_=fit(v,t,[replace(e,normal=ref,z=d)],1.,pitch=.004,radius=.072,depth=0,
                sigma=.017,stride=.013,exterior=True)
        self.assertGreater(float(a[len(v)//2,0]),.015)
        np.testing.assert_allclose(a[:,2],0.,atol=1.e-6)


    def test_curvature_residual_and_detail_vanish_for_a_real_surface(self):
        from depth.shell.curvature import fit
        from depth.shell.match import raster_normals
        from depth.shell.pixel_fit import accumulate
        from dataclasses import replace
        e,v,t=self.sensor()
        v=np.float32(v)
        v[:,2]=e.z.ravel()
        n=normals(v,t)
        ref,seen,d=raster_normals(e.camera,e.z.shape[::-1],v,t,n,exterior_only=True)
        s=replace(e,normal=ref,z=d)
        shift,_=fit(v,t,[s],1.,pitch=.004,exterior=True,depth=.68)
        np.testing.assert_allclose(shift,0.,atol=3.e-7)
        ids,w,delta,move,count=accumulate(v,t,s,n,n,1.,.004,.0,1.,band=.07,tilt=.25)
        np.testing.assert_allclose(delta,0.,atol=3.e-6)
        np.testing.assert_allclose(move,0.,atol=1.e-6)


class ProfileTest(unittest.TestCase):
    def test_only_material_on_the_exposed_side_of_a_depth_step_moves(self):
        from depth.shell.free_space import conflict
        from depth.shell.outline import constraints
        y,x=np.mgrid[-50:51,-50:51]
        use=np.ones(x.shape,bool)
        n=np.zeros((*x.shape,3),'f')
        n[...,2]=1.
        for size in (.025,1.,100.):
            c=Camera(np.eye(3),100./size,[50.,50.,0.])
            z=np.where(x<0,.52,.0)*size
            e=Exposure('a',c,use,z,n,use)
            cam,*ref=constraints(e,.01*size)
            # Foreground, one exposed ray, its occluded continuation,
            # exact background and a point away from the contour.
            v=np.array([[-.05,0,.52],[.04,0.,.31],[.04,0.,.18],[.04,0,0],[.4,0,.31]])*size
            ids,axis,step,trust=conflict(v,cam,ref,size,jump=.1,reach=.145,slack=.04,clip=.05)
            np.testing.assert_array_equal(ids,[1,2])
            self.assertTrue(np.all(axis[:,0]<-.95))
            self.assertTrue(np.all((step>0)&(step<=.05*size)))
            self.assertTrue(np.all(trust>.1))
            self.assertIsNone(conflict(v[[0,3]],cam,ref,size,jump=.1,reach=.145,slack=.04,clip=.05))

    def test_error_in_flat_areas_and_lost_support_stay_separate(self):
        from depth.shell.quiet import bands
        y,x=np.mgrid[-40:41,-40:41]/80.
        flat=np.zeros((*x.shape,3),'f')
        flat[...,2]=1.
        use=np.ones(x.shape,bool)
        none,error=bands(flat,flat,use,use,60.)
        self.assertEqual(none['coverage'],1.)
        self.assertEqual(none['p95'],0.)
        noise=flat.copy()
        noise[...,0]+=.18*np.sin(35*x)
        noisy,_=bands(flat,unit(noise),use,use,60.)
        self.assertGreater(noisy['p95'],6.)
        off,_=bands(flat,unit(noise),use,y<0,60.)
        self.assertEqual(noisy['count'],off['count'])
        self.assertLess(off['coverage'],.55)
        from depth.shell.quiet import inspect
        shifted=flat.copy()
        shifted[:,:,0]+=.4*np.exp(-((x-.22)**2+(y+.27)**2)/.003)
        sharp,items=inspect(flat,unit(shifted),use,use,150.)
        self.assertGreater(sharp['peak'],4.)
        i,j,w,h=items[0]['box']
        self.assertTrue(i<=58<i+w and j<=18<j+h)
        missing,_=inspect(flat,unit(shifted),use,y<0,150.)
        self.assertLess(missing['coverage'],.5)
        self.assertEqual(missing['count'],sharp['count'])
        _,none=inspect(flat,flat,use,use,150.)
        self.assertFalse(none)

    def test_robust_attachment_preserves_a_tilt_and_rejects_spikes(self):
        from depth.shell.cuff import level_curve,modes
        a=np.linspace(0.,2*np.pi,320,endpoint=False)
        b=5.-.40*np.sin(a)+.21*np.cos(a)
        for size in (.018,1.,60.):
            for spike in (0.,6.):
                obs=b*size
                obs[:4]+=spike*size
                p=level_curve(a,obs,.05*size,4,.1)
                np.testing.assert_allclose(modes(a,4)@p/size,b,atol=.006)


class SkyTest(unittest.TestCase):
    def test_nearer_blocker_controls_a_ray_even_when_a_distant_plane_covers_it(self):
        from depth.shell.visibility import visible
        p=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],[0,0,0]],'f')
        t=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        self.assertAlmostEqual(visible(p,t,1.)[4],1.)
        distant=np.vstack([p,p+[0,0,1.]])
        self.assertAlmostEqual(visible(distant,np.vstack([t,t+5]),1.)[4],1.)
        data=np.vstack([distant,p+[0,0,.03]])
        tri=np.vstack([t,t+5,t+10])
        a=visible(data,tri,1.)
        cosine=(2.*np.arange(52,104)+1)/104.-1.
        distance=np.minimum(.03/(.48*cosine),1.)
        expected=np.average(distance**2*(3.-2.*distance),weights=cosine)
        self.assertAlmostEqual(a[4],expected,places=5)
        np.testing.assert_allclose(a,visible(data*101,tri,101.),atol=1.e-5)


class SupportTest(unittest.TestCase):
    def test_only_coincident_edges_are_supported(self):
        from depth.shell.consensus import support
        y,x=np.mgrid[:48,:128].astype("f")
        def edge(at):
            q=(x-at)/1.5
            return np.stack((.32*q*np.exp(-q*q/2),y*0,x*0+1),axis=2)
        observed=edge(30)
        predicted=edge(30)+edge(90)-[0.,0.,1.]
        use=(y>3)&(y<43)&(x>4)&(x<120)
        actual=support(predicted,observed,use,2.)
        self.assertGreater(actual[24,30],.999)
        self.assertLess(actual[24,90],.001)
        self.assertEqual(actual[~use].sum(),0.)
        # A camera tilt by itself must not count as a second edge.
        np.testing.assert_allclose(support(predicted,observed+[.05,0.,0.],use,2.)[24,30],1.,atol=.0001)
        # Keep a matching weak edge. Suppress only the exaggerated fraction.
        self.assertGreater(support(.7*observed,observed,use,2.)[24,30],.999)
        self.assertAlmostEqual(support(2.*observed,observed,use,2.)[24,30],.5,places=4)
        self.assertEqual(support(-observed,observed,use,2.)[24,30],0.)
        with self.assertRaises(ValueError):
            support(observed,observed,use,0.)


    def test_volume_clearance_is_one_sided_and_scale_independent(self):
        from depth.shell.hollow import carve
        # First hit at 0.4 on the left and -0.5 on the right. Every ray
        # has the same foreground color. Only measured depth can help.
        y,x=np.mgrid[:101,:101]
        z=np.float32(np.where(x<50,.4,-.5))
        n=np.dstack((0.*x,0.*x,0.*x+1.)).astype('f')
        mask=np.ones(z.shape,bool)
        t=np.array([[0,1,2],[0,2,3]],np.int32)
        v=np.array([[-.6,-.6,0.],[.6,-.6,0.],[.6,.6,0.],[-.6,.6,0.]])
        for scale in (.01,1.,1000.):
            c=Camera(np.eye(3),100./scale,[50.,50.,0.])
            plate=Exposure('a',c,mask,z*scale,n,mask)
            a=np.ones((61,5,121),'f')
            def result(images):
                return carve(a,np.array([-.3,-.02,-.6])*scale,.01*scale,v*scale,t,images,scale,fraction=1.)[0]
            cut=result([plate])
            self.assertLess(cut[35,2,60],.01)
            self.assertLess(cut[35,2,31],.01)
            self.assertEqual(cut[35,2,8],1.)    # hidden by the far side
            self.assertEqual(cut[25,2,60],1.)   # inside the foreground
            self.assertEqual(cut[57,2,60],1.)   # outside edge support
            np.testing.assert_array_equal(result([plate,plate]),cut)
            plane=Exposure('b',c,mask,0.*z,n,mask)
            np.testing.assert_array_equal(result([plane]),a)
            self.assertGreater(result([plate,plane])[35,2,60],.5)
            if scale==.01:
                base=cut
            else:
                np.testing.assert_allclose(base,cut,atol=.00002)


class BaseTest(unittest.TestCase):
    def test_inferred_disk_cannot_change_existing_triangles(self):
        from depth.shell.base_disk import seal,detach
        from depth.shell.clip import crop
        from clay.neutral_export import verify
        v,t=cube()
        v,t=crop(v,t,1,-.03)
        v[:,1]+=.14*v[:,2]+.07*v[:,0]
        for scale in [.1,1.,85.]:
            p,f,record=seal(v*scale,t,scale,pitch=.12)
            self.assertTrue(verify(p,f,attachment=False)['topology']['closed'])
            self.assertLess(record['normal'][1],-.9)
            x,a=detach(p,f,record)
            np.testing.assert_array_equal(x,v*scale)
            np.testing.assert_array_equal(a,t)
            self.assertEqual(verify(x,a,attachment=True)['attachmentEdges'],record['attachmentEdges'])
            with self.assertRaises(ValueError):
                detach(p,f,{**record,'triangles':len(t)+1})
        with self.assertRaises(ValueError):
            seal(*cube(),1.)


    def test_strip_carving_is_backtracked_if_it_makes_a_tunnel(self):
        from unittest.mock import patch
        v,t=cube()
        def drill(occ,origin,step,*args,**kwargs):
            q=np.indices(occ.shape[:2]).transpose(1,2,0)*step+origin[:2]
            out=occ.copy()
            out[np.sum(q*q,axis=2)<.27**2]=0.
            return out,dict(volumeMm3=float((occ-out).sum()*step**3))
        with patch("depth.shell.hollow.carve",side_effect=drill):
            x,f,data=remesh(v,t,1.,pitch=.06,sigma=.044,genus=0,carving={})
        self.assertEqual(data["euler"],2)
        self.assertGreater(len(data["carving"]["rejected"]),0)
        self.assertLess(data["carving"]["acceptedFraction"],1.)
        self.assertTrue(data["closed"])

class EvidenceTest(unittest.TestCase):
    def test_vote_on_measured_rays_including_coverage(self):
        from depth.shell.evidence import loss
        y,x=np.mgrid[:23,:42]
        a=np.stack([x*.0,y*.0,x*.0+1],axis=2)
        b=unit(a+[.1,0.,0.])
        m=x>1
        z=.01*x
        p=m.copy()
        p[:,1]=True
        p[:,4]=False
        q=p.copy()
        q[:,1]=False
        q[:,4]=True
        q[:,6]=False
        q[:,0]=True
        def compare(before,after,source,source_z):
            return loss(before,after,source,source_z,m,m,sigma=1.5,detail=2.,
                        depth=.1,band=.1,outline=2.)
        start=a,z,p
        end=b,z+.1,q
        gain=compare(start,end,b,z+.1)
        np.testing.assert_allclose(gain[:,:,0][q&m],gain[:,:,1][q&m])
        self.assertTrue(np.all(gain[:,0]==[0.,2.]))  # spill
        self.assertTrue(np.all(gain[:,1]==[2.,2.]))  # removed spill
        self.assertTrue(np.all(gain[:,4]==[2.,2.]))  # gained ray
        self.assertTrue(np.all(gain[:,6]==[0.,2.]))  # lost ray
        reject=compare(start,end,a,z)
        self.assertTrue(np.all(reject[p&q,0]==0.))
        part=compare(start,end,a+.34*(b-a),z+.034)
        np.testing.assert_allclose(part[p&q,0]/part[p&q,1],.34,atol=1.e-6)
        np.testing.assert_array_equal(compare(start,start,b,z+.1),0.)

    def test_false_feature_is_rejected_at_all_scales(self):
        from depth.shell.evidence import check
        from dataclasses import replace
        from clay.sculpt import reconstruct
        e,v,t=RecessTest().sensor(solid=True)
        for span in (.1,1.,1000.):
            a=v*span
            b=a.copy()
            b[:,2]+=span*.04*np.exp(-np.sum(v[:,:2]**2,1)/.004)
            c=Camera(e.camera.R,e.camera.scale/span,e.camera.offset)
            plate=replace(e,camera=c)
            correction,out=check(a,b,t,[plate],span)
            np.testing.assert_allclose(b+correction,a,atol=.0001*span)
            self.assertGreater(out['views']['test']['worse'],500)
            change,_=check(b,a,t,[plate],span)
            np.testing.assert_allclose(change,0.,atol=.0001*span)
            change,_=check(a,a,t,[plate],span)
            np.testing.assert_array_equal(change,0.)
        with self.assertRaises(ValueError):
            reconstruct(a,t,len(v),[plate],span,[('compare',{})])
        with self.assertRaises(ValueError):
            reconstruct(a,t,len(v),[plate],span,[('snapshot',{}),('split',{})])
        with self.assertRaises(ValueError):
            reconstruct(a,t,len(v),[plate],span,[('snapshot',{})])

    def test_confirmed_pixel_mass_does_not_depend_on_units(self):
        from depth.shell.evidence import check
        from dataclasses import replace
        e,v,t=RecessTest().sensor(solid=True)
        a=v.copy()
        a[:,2]+=.04*np.exp(-np.sum(v[:,:2]**2,1)/.004)
        for span in (1.,.1,1000.):
            c=Camera(e.camera.R,e.camera.scale/span,e.camera.offset)
            plate=replace(e,camera=c)
            correction,out=check(v*span,a*span,t,[plate],span,confirm=True)
            np.testing.assert_allclose(a+correction/span,v,atol=.0001)
            change,_=check(a*span,v*span,t,[plate],span,confirm=True)
            np.testing.assert_allclose(change,0.,atol=.0001*span)

    def test_unsupported_crest_can_relax_without_moving_an_exact_plane(self):
        from depth.shell.unsupported import fit
        e,v,t=RecessTest().sensor(solid=True)
        change,out=fit(v,t,[e],1.)
        np.testing.assert_array_equal(change,0.)
        x=v.copy()
        x[:,2]+=.045*np.exp(-np.sum(v[:,:2]**2,1)/.0012)
        shift,report=fit(x,t,[e],1.,radius=.015)
        self.assertGreater(report["active"],0)
        self.assertLess(float(shift[:,2].min()),-.001)
        np.testing.assert_allclose(shift[np.abs(v[:,0])>.2],0.,atol=1.e-6)
        np.testing.assert_allclose(fit(x,t,[e,e],1.,radius=.015)[0],shift)
        with self.assertRaises(ValueError):
            fit(v,t,[e],1.,radius=0.)



class ClearanceRoundingTest(unittest.TestCase):
    def test_move_stays_clear_after_single_precision_round_trip(self):
        from depth.shell.safety import safe,storage_clearance
        from swept import contacts
        for scale in (.01,1.,2000.):
            a=scale*np.array([[1.,0.,1.],[2.,0.,1.],[1.,1.,1.]])
            v=np.vstack((a,a+[0.,0.,.1*scale]))
            faces=np.array([[0,1,2],[5,4,3]],np.int32)
            delta=np.zeros_like(v)
            delta[3:,2]=(-.1+1.e-9)*scale
            self.assertFalse(contacts([v+delta],faces,[[0,0]]).any())
            self.assertTrue(contacts([np.float32(v+delta)],faces,[[0,0]]).any())
            q,info=safe(v,faces,delta)
            self.assertEqual(info['initialContacts'],2)
            self.assertGreater(q[3,2]-q[0,2],storage_clearance(v))
            self.assertLess(q[3,2],v[3,2])
            self.assertFalse(contacts([np.float32(q)],faces,[[0,0]]).any())
            same,info=safe(v,faces,np.zeros_like(v))
            np.testing.assert_array_equal(same,v)



class CoherentMotionTest(unittest.TestCase):
    def test_broad_relaxation_does_not_double_back_on_small_ripples(self):
        from depth.shell.fairing import supported
        from depth.shell.safety import folded,safe
        e,v,t=RecessTest().sensor(solid=True)
        args=dict(radius=.11,lower=.22,cap=.034,influence=2.,repeats=3)
        x,y,_=v.T
        # A broad bulge with small variations in the direction of its normal.
        # The target plane contains no such feature.
        raised=v.copy()
        raised[:,2]=(.052*np.exp(-(x*x+y*y)/(2*.032**2))
                    +.006*np.sin(x/.005)*np.exp(-(x*x+y*y)/.009))
        def proposal(a,coherent):
            shift,_=supported(a,t,[e],1.,coherent=coherent,**args)
            return a+shift
        np.testing.assert_array_equal(proposal(v,True),v)
        early=proposal(raised,False)
        corrected=proposal(raised,True)
        self.assertTrue(folded(raised,early,t).any())
        self.assertFalse(folded(raised,corrected,t).any())
        self.assertLess(np.linalg.norm(corrected[:,2]),np.linalg.norm(raised[:,2]))
        checked,_=safe(raised,t,corrected-raised)
        np.testing.assert_allclose(checked,corrected,atol=1.e-7)



class VisibilityBoundsTest(unittest.TestCase):
    def test_motion_near_a_depth_step_depends_on_both_layers(self):
        from depth.shell.unsupported import ambiguous
        y,x=np.mgrid[:101,:101]
        z=np.where(x<50,.32,-.32)
        normal=np.dstack((0.*x,0.*x,0.*x+1.)).astype('f')
        mask=np.ones(z.shape,bool)
        t=np.array([[0,1,2]],np.int32)
        for scale in (.01,1.,1000.):
            c=Camera(np.eye(3),100./scale,[50.,50.,0.])
            plate=Exposure('a',c,mask,z*scale,normal,mask)
            v=np.array([[0.,0.,0.],[0.,0.,.31],[0.,0.,-.31],[.28,0.,0.],
                        [0.,0.,.5],[0.,0.,-.7]])*scale
            def weight(images):
                return ambiguous(v,t,images,scale,pitch=.01,jump=.16,reach=.08)
            np.testing.assert_allclose(weight([plate]),[1,1,1,0,0,0],atol=1.e-5)
            np.testing.assert_array_equal(weight([plate,plate]),weight([plate]))
            plain=Exposure('b',c,mask,z*0.,normal,mask)
            np.testing.assert_array_equal(weight([plain]),0.)

    def test_opposing_cuts_are_one_sided_and_ignore_clipped_ends(self):
        from depth.shell.cuff import Termination,projected_curve
        y,x=np.mgrid[:101,:101]
        a=np.linspace(0.,2*np.pi,160,endpoint=False)
        z=np.zeros_like(x,'f')
        n=np.dstack((z,z,z+1))
        for scale in (.01,1.,1000.):
            c=Camera(np.eye(3),100./scale,[50.,50.,0.])
            cuff=Termination(np.zeros(2),np.ones(2)*.34*scale,np.ones(1),
                             np.array([-.31*scale,0.,0.]),0.,scale)
            def result(limit):
                m=y<=limit
                e=Exposure('cut',c,m,z,n,m)
                return projected_curve(cuff,[e],a,np.full(len(a),-.31*scale),
                                       .025*scale,.05,1.)/scale
            np.testing.assert_allclose(result(100),[-.31,0.,0.],atol=1.e-8)
            np.testing.assert_allclose(result(93),[-.31,0.,0.],atol=1.e-8)
            self.assertTrue(-.31<result(68)[0]<-.18)



class LayerSupportTest(unittest.TestCase):
    def test_move_the_contour_before_transferring_its_slope(self):
        from depth.shell.layer_support import consistency
        y,x=np.mgrid[:71,:111]
        ok=np.ones_like(x,bool)
        ok[:6,:]=False
        for span in (.1,1.,1000.):
            a=span*np.where(x<50,.21,-.19)
            b=span*np.where(x<58,.2,-.25)
            a[~ok]=np.nan
            def trust(other):
                return consistency(a,other,ok,span,160./span)
            np.testing.assert_array_equal(trust(4.5*a-33*span),ok)
            f=trust(b)
            self.assertLess(float(f[30,54]),.25)
            self.assertLess(float(f[30,50]),.25)
            self.assertEqual(float(f[30,15]),1.)
            self.assertEqual(float(f[29,90]),1.)
            self.assertEqual(float(f[1,52]),0.)
            self.assertEqual(float(trust(-a)[30,50]),0.)
            self.assertEqual(float(trust(a)[30,50]),1.)
        with self.assertRaises(ValueError):
            consistency(a,b[:-2],ok,1.,20.)

    def test_matching_measurements_stay_fixed_in_both_paths(self):
        from depth.shell.strain_fit import recover
        e,v,t=RecessTest().sensor(solid=True)
        for pixels in (True,False):
            delta,_=recover(v,t,[e],1.,pixels=pixels,pitch=.019,layers={})
            np.testing.assert_allclose(delta,0.,atol=1.e-6)



class NormalContinuityTest(unittest.TestCase):
    def test_limit_rejects_a_new_fold_but_permits_its_removal(self):
        from depth.shell.turns import limit,resolve,bends
        _,v,t=RecessTest().sensor(solid=True)
        for factor in (.01,1.,1000.):
            a=v*factor
            delta=np.zeros_like(a)
            delta[len(a)//2,2]=.12*factor
            limited,count=limit(a,t,delta,angle=72.)
            self.assertGreater(count,0)
            self.assertLess(np.linalg.norm(limited),np.linalg.norm(delta))
            self.assertGreater(bends(a+limited,t).min(),bends(a+delta,t).min())
            recovered,count=limit(a+delta,t,-delta,angle=72.)
            self.assertEqual(count,0)
            np.testing.assert_array_equal(recovered,-delta)
            noop,stats=resolve(a,t)
            self.assertEqual(stats["affected"],0)
            np.testing.assert_array_equal(noop,0.)
            # A second surface, close in space but separate in topology,
            # must never acquire a projected change from the first.
            raw=np.vstack([a+delta,a-[0.,0.,.002*factor]])
            faces=np.vstack([t,t+len(a)])
            change,stats=resolve(raw,faces,angle=72.)
            self.assertGreater(stats["affected"],0)
            self.assertGreater(bends(raw+change,faces).min(),bends(raw,faces).min())
            np.testing.assert_array_equal(change[len(a):],0.)

    def test_well_resolved_rotation_preserves_motion_and_planar_relaxation(self):
        from depth.shell.turns import limit
        from depth.shell.surface import redistribute
        _,v,t=RecessTest().sensor(solid=True)
        delta=v@Rotation.from_euler('x',36.,degrees=True).as_matrix()-v
        reduced,count=limit(v,t,delta)
        self.assertEqual(count,0)
        np.testing.assert_array_equal(reduced,delta)
        distorted=v.copy()
        center=len(v)//2
        distorted[center,0]+=.005
        out=redistribute(distorted,t,passes=4)
        self.assertLess(abs(out[center,0]),.0015)
        np.testing.assert_allclose(out[:,2],0.)

