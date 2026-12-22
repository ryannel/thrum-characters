"""Keep front facial relief, taper its change over the measured cheek.

The central z update still comes from the head FEM. Low-confidence lateral
and grazing areas use a screened surface average of that update. The
diffusion is on the displacement field, so it leaves the original ears,
profile and skull alone when there is no nearby change.
"""
from dataclasses import replace
import numpy as np
from h3_closure import (HOME,HERE,read_build,read_mesh,digest,normal_fit,surface)
from h3_palm import Sensor,ease,patch
from h3_face_fit import window
from h3_clearance import clear
from h3_patch import publish


def screen(v,t,values,length):
    from scipy.sparse.linalg import splu
    if not .001<=length<.020:
        raise ValueError('Check blending length')
    n=surface.normals(v,t)
    a,_,mass=normal_fit.elements(v,t,n,n,length)
    lu=splu(a.astype(float).tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,
            options={'SymmetricMode':True,'Equil':False})
    return lu.solve(mass*lu.solve(mass*values))


def taper(xyz,tri,uv,sensor,fade,move,*,length=.005,centre=.60):
    if not .3<=centre<=.85:
        raise ValueError('Check central facial extent')
    eyes=sensor.mm(sensor.xy[1:3])
    width=np.linalg.norm(eyes[0]-eyes[1])
    axis=(eyes[0]-eyes[1])/width
    offset=(sensor.mm(uv)-eyes.mean(0))/width
    x=np.abs(offset@axis)
    y=offset@np.array([-axis[1],axis[0]])
    # Keep eyelids, lips and nasal relief. Fade on the sides *before*
    # the visibility boundary, which is uneven on a grazing contour.
    core=ease((centre+.23-x)/.23)*ease((1.27-y)/.32)*ease((y+.91)/.39)
    core*=ease(fade/.94)
    upper=ease((xyz[:,1]-.48)/.048)
    ids,t=patch(tri,upper)
    soft=np.zeros(len(xyz))
    soft[ids]=screen(xyz[ids],t,move[ids],length)
    soft[np.abs(soft)<1e-8]=0.
    proposed=upper*(move*core+(1.-core)*soft)
    return proposed,core


def blend(source,record,previous,**options):
    if (not np.array_equal(source.faces,previous.faces)
            or not np.array_equal(source.xyz[:,:2],previous.xyz[:,:2])):
        raise ValueError('Expected the same u and v after front detail')
    frame=record['frames'][0]
    sensor=Sensor(frame)
    uv,fade=window(sensor,source,frame)
    xyz=source.xyz
    dz=previous.xyz[:,2]-xyz[:,2]
    if np.any(dz[fade==0]):
        raise ValueError('Unrelated change in front refinement')
    step,core=taper(xyz,source.faces,uv,sensor,fade,dz,**options)
    delta=np.zeros_like(xyz)
    delta[:,2]=step
    moved=normal_fit.guarded_update(xyz,source.faces,delta)
    log={}
    v=clear(xyz,source.faces,moved,tag='cheek',log=log).astype(float)
    if not np.array_equal(v[:,:2],xyz[:,:2]):
        raise ValueError('Unexpected front-plane movement')
    log.update(kept=int(np.sum((core==1)&(dz!=0))),
               centralMaxMm=float(1e3*np.abs(v[core==1,2]-previous.xyz[core==1,2]).max()),
               lateralMaxMm=float(1e3*np.abs(v[:,2]-previous.xyz[:,2]).max()))
    return replace(source,xyz=v),log


def build(hand,head,**options):
    prior=read_build(HOME,head)
    if prior['frames']!=read_build(HOME,hand)['frames']:
        raise ValueError('Different calibration between head and hand')
    config=dict(head=head,params=options,
                code={n:digest(HERE/('h3_'+n+'.py')) for n in ('patch','cheek','face_fit','palm')})
    return publish(hand,'cheek','Head taper',
        'The central front relief tapers along the cheek, including geometry outside the front contour.',
        config,lambda m,row:blend(m,row,read_mesh(HOME,prior),**options))
