"""Cross-camera widths independent of depth, landmarks and proposed shape.

Every pair of nonparallel orthographic sensors sees the same one-dimensional
support on the line perpendicular to both optical axes. Endpoints acquired
at a crop can disagree, so bound their influence. An inconsistent cut must
remain visible to the scorer.
"""
from dataclasses import replace
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .calibrate import camera_at,Plate,paired_report
from ..visual_hull import vertices


class CommonLines:
    def __init__(self,exposures,span,pivot):
        self.items=exposures
        if not len(exposures)>=3:
            raise ValueError('At least three sensors needed')
        if any(getattr(e.camera,'inverse_distance',0.) for e in exposures):
            raise ValueError('Supports require parallel rays')
        self.pivot=pivot
        self.span=span
        self.rotation=np.stack([e.camera.R for e in exposures])
        points=[(vertices(e.domain)-e.camera.project(pivot)[:2])/
                (e.camera.scale*span) for e in exposures]
        longest=max(map(len,points))
        self.uv=np.stack([np.pad(p,((0,longest-len(p)),(0,0)),mode='edge') for p in points])
        i,j=np.triu_indices(len(points),1)
        n=self.rotation[:,2,:]
        use=np.abs(np.sum(n[i]*n[j],1))<.935
        self.i,self.j=i[use],j[use]
        if len(self.i)<2:
            raise ValueError('Not enough independent axes')

    def residual(self,params):
        rot=Rotation.from_rotvec(params[:,:3]).as_matrix()@self.rotation
        n=rot[:,2,:]
        i,j=self.i,self.j
        line=np.cross(n[i],n[j])
        line/=np.maximum(1.e-6,np.linalg.norm(line,axis=1,keepdims=True))
        def support(k):
            # Express every projected point relative to the common pivot.
            axis=np.einsum('ijk,ik->ij',rot[k,:2,:],line)
            axis*=np.array([1.,-1.])/np.exp(params[k,3:4])
            v=np.einsum('ijk,ik->ij',self.uv[k]-params[k,None,4:6],axis)
            return np.column_stack([v.min(1),v.max(1)])
        return support(i)-support(j)


def adjust(images,span,*,scale=.036,regularity=1.,verify=True):
    pivot=np.median(np.vstack([e.cloud(max(1,round(e.camera.scale*span*.1))) for e in images]),0)
    lines=CommonLines(images,span,pivot)
    widths=np.array([.055,.052,.04,.031,.047,.05])
    def params(u):
        data=np.zeros((len(images),7))
        data[1:,:6]=u.reshape(-1,6)*widths
        return data
    def objective(u):
        diff=lines.residual(params(u)).ravel()/scale
        # Square-root pseudo-Huber. Keep the prior quadratic.
        v=diff*np.sqrt(2./(1.+np.sqrt(1.+diff*diff)))
        return np.r_[v,regularity*u]
    x0=np.zeros(6*(len(images)-1))
    first=lines.residual(params(x0))*span
    fit=least_squares(objective,x0,bounds=(-2.,2.),max_nfev=32,ftol=1.e-7)
    values=params(fit.x)
    after=lines.residual(values)*span
    changed=[e if k==0 else replace(e,camera=camera_at(e.camera,values[k],pivot,span))
             for k,e in enumerate(images)]
    data=dict(pivot=pivot.tolist(),changes=values.tolist(),before=first.tolist(),after=after.tolist(),
              pairs=[[images[i].name,images[j].name] for i,j in zip(lines.i,lines.j)],
              cameras={e.name:e.camera.record() for e in changed})
    if verify:
        held=[Plate(e,span,.017*span,3,True) for e in images]
        data['paired']=paired_report(held,[e.camera for e in changed])
    return changed,data
