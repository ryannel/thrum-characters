"""Audit one global range scale and one lens per image, from source data only.

No candidate mesh enters calibration. Source and target hold-out blocks
are frozen before fitting and compared at exactly the same source pixels.
"""
import numpy as np
from copy import copy
from dataclasses import replace
from scipy.spatial.transform import Rotation
from .calibrate import Plate,link,paired_report
from ..section import Sensor
from ..camera import Camera


def model(base,par,pivot,span,center):
    """Camera setup about a fixed world point. No spatially varying warp."""
    r=Rotation.from_rotvec(par[:3]).as_matrix()@base.R
    q=r@pivot
    k=par[8]/span
    aspect=np.exp(par[9])
    scale=base.scale*np.exp(par[3])*(1.-k*q[2])
    desired=base.project(pivot)+span*par[4:7]*[base.scale,base.scale,1.]
    offset=(center+(desired[:2]-center)*(1.-k*q[2])-scale*q[:2]*[1.,-aspect])
    off=np.r_[offset,desired[2]-q[2]]
    if k==0. and aspect==1.:
        return Camera(r,scale,off)
    return Sensor(r,scale,off,center,k,aspect)


class SensorSamples(Plate):
    def __init__(self,e,span,pitch,stride,holdout,origin):
        super().__init__(e,span,pitch,stride,holdout)
        self.center=(np.array(e.domain.shape[::-1])-1.)*.5
        self.raw=self.grid[:,:,0].copy()
        self.range_origin=origin

    def track(self,par,pivot,span):
        params=par+np.vstack((np.zeros((1,len(par))),np.eye(len(par))*1.e-5))
        self.cams=[model(self.e.camera,p,pivot,span,self.center) for p in params]
        mean=self.range_origin
        self.grid[:,:,0]=mean+(self.raw-mean)*np.exp(par[7])
        rays=np.broadcast_to(self.xyz,(len(params),*self.xyz.shape)).copy()
        rays[:,:,2]=mean+(self.xyz[None,:,2]-mean)*np.exp(params[:,7:8])
        self.world=np.stack([c.unproject(x) for c,x in zip(self.cams,rays)])
        self.normal=np.stack([self.local@c.R for c in self.cams])

    def adjusted(self,par):
        plate=copy(self)
        plate.xyz=self.xyz.copy()
        plate.grid=self.grid.copy()
        scale=np.exp(par[7])
        for z in (plate.xyz[:,2],plate.grid[:,:,0]):
            z[:]=self.range_origin+(z-self.range_origin)*scale
        return plate


def recover(exposures,span,*,lens=True,aspect=False,pose=True,depth=True,front=False,
            schedule=((.035,3,6),(.017,4,6)),strength=.020,outline=1.,detail=.82,contact=0.,debug=False):
    """Block Gauss-Newton on global 3D ray and normal agreement.

    The first camera fixes pose, pixel scale and axial translation. For
    an orthographic experiment it cannot change the measured front width.
    """
    if any(getattr(e.camera,'inverse_distance',0.) or getattr(e.camera,'aspect',1.)!=1. for e in exposures):
        raise ValueError('Start from the frozen weak-perspective calibration')
    pivot=np.median(np.vstack([e.cloud(max(1,round(e.camera.scale*span*.1))) for e in exposures]),0)
    count=len(exposures)
    par=np.zeros((count,10))
    allowed=np.zeros_like(par,dtype=bool)
    allowed[1:,:7]=pose
    allowed[1:,6]=True
    allowed[:,7]=depth
    allowed[int(not front):,8]=lens
    allowed[1:,9]=aspect
    ids=np.flatnonzero(allowed.ravel())
    widths=np.array([.073,.092,.057,.044,.070,.062,.15,.25,.043,.033])
    low=-2.7*widths
    low[8]=0.
    high=2.7*widths
    origins=[float(np.median(e.z[::8,::8][e.valid[::8,::8]])) for e in exposures]
    def make(pitch,stride,holdout):
        return [SensorSamples(e,span,pitch*span,stride,holdout,o) for e,o in zip(exposures,origins)]
    test=make(.017,3,True)
    history=[]
    for pitch,stride,iters in schedule:
        plate=make(pitch,stride,False)
        for it in range(iters):
            for i,a in enumerate(plate):
                a.track(par[i],pivot,span)
            h=np.zeros((10*count,10*count))
            g=np.zeros(10*count)
            loss=0.
            for i,a in enumerate(plate):
                for j,b in enumerate(plate):
                    if i==j:continue
                    pair=link(a,b,span,outline=outline,detail=detail,contact=contact)
                    if pair is None:continue
                    index=np.r_[10*i:10*i+10,10*j:10*j+10]
                    h[np.ix_(index,index)]+=pair[0]
                    g[index]+=pair[1]
                    loss+=pair[2]
            prior=strength*np.concatenate([len(e.xyz)/(widths**2) for e in plate])
            reg=h+np.diag(prior+.035*np.diag(h))
            grad=g+prior*par.ravel()
            move=np.zeros_like(par)
            move.ravel()[ids]=np.linalg.solve(reg[np.ix_(ids,ids)],-grad[ids])
            par+=np.clip(.85*move,-.55*widths,.55*widths)
            par=np.clip(par,low,high)
            history.append((pitch,it,loss,float(np.max(abs(move)))))
            if debug:
                print('Source adjustment',pitch,it,round(loss,1),round(history[-1][-1],4),flush=True)
    records=[model(a.e.camera,p,pivot,span,a.center) if np.any(np.delete(p,7)) else a.e.camera
             for a,p in zip(test,par)]
    verify=paired_report(test,records,adjusted_ranges=[a.adjusted(p) for a,p in zip(test,par)])
    return dict(pivot=pivot.tolist(),changes=par.tolist(),objectives=history,paired=verify,
                range={e.name:dict(center=o,gain=float(np.exp(p[7]))) for e,o,p in zip(exposures,origins,par)},
                cameras={e.name:c.record() for e,c in zip(exposures,records)})

