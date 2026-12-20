"""Sample calibrated ray feasibility without a fitted mesh.

This diagnostic reports a scale for the conflict, not a certificate. An
exact silhouette-only interval witness is available in ray_witness.py.
The only perturbation offered is one rigid rotation of an entire camera
around a fixed world point. The comparison and cameras stay on disk.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from depth.shell.outline import constraints
from local_review import windows


def measure(ref, blockers, q, *, angles, pivot, span, travel, step, limit, axis):
    """Minimum common slack on the measured ray for silhouettes and ranges."""
    c=ref[0]
    offset=np.arange(-travel,travel+.5*step,step).astype('f')*span
    displacement=offset[None,:]
    first=c.unproject(q)
    ray=c.unproject(q+[0.,0.,1.])-first
    out=[]
    for angle in angles:
        rot=Rotation.from_rotvec(axis*np.radians(angle)).as_matrix()
        p0=(first-pivot)@rot+pivot
        dp=ray@rot
        parts=[]
        for start in range(0,len(q),640):
            u=slice(start,start+640)
            pts=(p0[u,None]+dp[u,None]*displacement[:,:,None]).reshape(-1,3)
            need=np.zeros(len(pts),'f')
            for other,mask,sdf,z,n,valid,ratio in blockers:
                p=other.project(pts)
                x,y=np.rint(p[:,:2]).astype(int).T
                inside=(x>=0)&(y>=0)&(x<mask.shape[1])&(y<mask.shape[0])
                # Unmeasured rays inside a crop do not constrain depth.
                x=np.clip(x,0,mask.shape[1]-1)
                y=np.clip(y,0,mask.shape[0]-1)
                border=-sdf[y,x]/other.scale
                depth=np.where((valid[y,x]>.60)&mask[y,x],p[:,2]-z[y,x],0.)
                need=np.maximum(need,np.where(inside,np.maximum(border,depth),0.))
            slack=need.reshape(-1,len(offset))
            combined=np.minimum.reduce(np.maximum(slack,abs(displacement)),axis=1)
            parts.append(np.stack([combined,np.min(slack,axis=1),slack[:,len(offset)//2]],axis=1))
        a=np.row_stack(parts)
        out.append(dict(rotation=float(angle),counts=len(q),common=int(np.sum(a[:,0]>limit)),
                        anyRange=int(np.sum(a[:,1]>limit)),
                        fixed=int(np.sum(a[:,2]>limit)),
                        commonMm=np.percentile(a[:,0],[50,90,95,100]).tolist()))
    return out


def sweep(images,span,*,key='left45',others=('front','left'),angles=(-4,0,4),
          pitch=.006,travel=.88,step=.008,spacing=.026,limit=2.896):
    eyes={e.name:e for e in images}
    ref=constraints(eyes[key],span*pitch)
    blockers=[constraints(eyes[k],span*pitch) for k in others]
    c,m,sdf,z,n,valid,_=ref
    front=images[0].camera
    boxes=windows(c,m.shape,front,span)
    axis=front.R[1]*np.sign(c.R[2]@front.R[0])
    y,x=np.indices(m.shape)
    stride=max(1,int(round(c.scale*spacing*span)))
    sample=m&(valid>.60)&(x%stride==0)&(y%stride==0)
    q=np.stack([x,y,z],axis=-1)
    # Anchor the centre of the primary eye line near the front surface.
    pivot=span*np.array([0.,0.,-.35])
    results={}
    for k,(u,v,w,h) in boxes.items():
        if not k.endswith('whole'):continue
        region=(x>=u)&(x<u+w)&(y>=v)&(y<v+h)
        for label,select in [(k,region),(k+'-edge',region&(sdf<c.scale*span*.105)),
                             ('rest',~region)]:
            use=select&sample
            if label=='rest':use&=(x%(3*stride)==0)&(y%(3*stride)==0)
            if np.any(use):
                results[label]=measure(ref,blockers,q[use],angles=angles,pivot=pivot,span=span,
                   travel=travel,step=step,limit=limit,axis=axis)
    return dict(sensor=key,others=others,scale=span,spacing=spacing,depthStep=step,
                travel=travel,limit=limit,pivot=pivot.tolist(),results=results)

