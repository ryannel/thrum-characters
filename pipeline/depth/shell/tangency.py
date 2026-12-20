"""Silhouette tangents shared by calibrated perspective and parallel cameras.

For a pair of views consider all planes through their pinholes (parallel
to their optical axes for a parallel camera). Projecting the same object
in both views must produce the same two extremal planes. This observation
constrains pose and image size without presuming the generated depth scale.
"""
from dataclasses import replace
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from base import unit
from ..visual_hull import vertices
from .calibrate import camera_at, Plate, paired_report


class Tangents:
    def __init__(self,images,span,pivot):
        self.items=images
        self.span=span
        self.pivot=pivot
        self.scale=np.array([e.camera.scale for e in images])
        self.zoom=np.array([getattr(e.camera,"inverse_distance",0.) for e in images])
        self.ratio=np.array([getattr(e.camera,"aspect",1.) for e in images])
        self.R=np.stack([e.camera.R for e in images])
        uv=[(vertices(e.domain)-e.camera.project(pivot)[:2])/e.camera.scale for e in images]
        uv=[x*[1.,-1./aspect] for x,aspect in zip(uv,self.ratio)]
        width=max(map(len,uv))
        self.uv=np.stack([np.pad(p,[(0,width-len(p)),(0,0)],mode='edge') for p in uv])
        self.lateral=np.stack([(e.camera.project(pivot)[:2]-getattr(e.camera,"center",np.zeros(2)))
                         *[1.,-1./aspect]/e.camera.scale for e,aspect in zip(images,self.ratio)])
        rays=self.rays(np.zeros((len(images),7)))[1]
        a,b=np.triu_indices(len(images),1)
        keep=np.abs(np.sum(unit(rays[a])*unit(rays[b]),axis=1))<.945
        self.a,self.b=a[keep],b[keep]
        if len(self.a)==0:
            raise ValueError('No independent rays')

    def rays(self,params):
        rot=Rotation.from_rotvec(params[:,:3]).as_matrix()@self.R
        zoom=self.zoom
        k=1.-zoom*(rot[:,2]@self.pivot)
        f=np.exp(-params[:,3])
        shift=self.span*params[:,4:6]*[1.,-1.]/np.column_stack([np.ones(len(rot)),self.ratio])
        # Every ray is represented by its intersection with the plane at
        # the pivot depth. h is the reciprocal pivot-to-pinhole distance
        # in units of camera Z, zero for parallel views.
        xy=(self.uv-shift[:,None,:])*(k*f)[:,None,None]
        pts=xy@rot[:,:2]
        pin=(self.lateral+shift)*(zoom*f)[:,None]
        axis=rot[:,2]-np.einsum('ij,ijk->ik',pin,rot[:,:2])
        return pts,axis,zoom/k

    def residual(self,params):
        pts,axis,h=self.rays(params)
        a,b=self.a,self.b
        x,y=axis[a],axis[b]
        main=unit(np.cross(x,y))
        aa,ab,bb=[np.sum(i*j,axis=1) for i,j in ((x,x),(x,y),(y,y))]
        # Plane through both optical centres:
        # (main + t*tilt) . (p - pivot) = t.
        factor=np.maximum(aa*bb-ab*ab,1.e-10)
        tilt=((h[a]*bb-h[b]*ab)[:,None]*x+(h[b]*aa-h[a]*ab)[:,None]*y)/factor[:,None]
        def extent(ids):
            top=np.einsum('ijk,ik->ij',pts[ids],main)
            bot=1.-np.einsum('ijk,ik->ij',pts[ids],tilt)
            t=top/np.maximum(bot,.1)
            return np.column_stack([t.min(1),t.max(1)])
        return (extent(a)-extent(b))/self.span


def adjust(images,span,*,scale=.036,regularity=1.,verify=True,
           limits=(.032,.039,.028,.023,.032,.029)):
    pivot=np.median(np.vstack([e.cloud(max(1,round(e.camera.scale*span*.1))) for e in images]),0)
    frame=Tangents(images,span,pivot)
    def params(u):
        data=np.zeros((len(images),7))
        data[1:,:6]=u.reshape(-1,6)*limits
        return data
    def objective(u):
        diff=frame.residual(params(u)).ravel()/scale
        return np.r_[diff*np.sqrt(2./(1.+np.sqrt(1.+diff*diff))),regularity*u]
    x0=np.zeros(6*(len(images)-1))
    first=frame.residual(params(x0))*span
    fit=least_squares(objective,x0,bounds=(-2.,2.),max_nfev=32,ftol=1.e-7)
    values=params(fit.x)
    after=frame.residual(values)*span
    changed=[e if k==0 else replace(e,camera=camera_at(e.camera,values[k],pivot,span))
             for k,e in enumerate(images)]
    data=dict(pivot=pivot.tolist(),changes=values.tolist(),before=first.tolist(),after=after.tolist(),
              pairs=[[images[i].name,images[j].name] for i,j in zip(frame.a,frame.b)],
              cameras={e.name:e.camera.record() for e in changed})
    if verify:
        held=[Plate(e,span,.017*span,3,True) for e in images]
        data['paired']=paired_report(held,[e.camera for e in changed])
    return changed,data


def penalty(lines,values,tolerance):
    """IRLS linearization in the same seven parameters as ray registration."""
    r=lines.residual(values).ravel()/tolerance
    w=(1.+r*r)**(-.25)
    jac=np.zeros((len(r),values.size))
    for k in range(7,values.size):
        if k%7==6:
            continue
        moved=values.copy()
        moved.flat[k]+=1.e-5
        jac[:,k]=(lines.residual(moved).ravel()/tolerance-r)*1.e5*w
    return jac.T@jac,jac.T@(r*w),float(np.sum((w*r)**2))
