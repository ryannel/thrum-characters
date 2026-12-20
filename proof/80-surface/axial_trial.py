"""Change first-camera depth only when a transverse silhouette constrains it."""
import cv2
import numpy as np
from base import unit,ramp
from depth.section import raster_camera
from depth.shell.envelope import row_ends,interpolate
from depth.shell.outline import constraints


def rays(c,x):
    if not getattr(c,"inverse_distance",0.):
        return np.broadcast_to(c.R[2],x.shape)
    return unit(c.unproject(c.project(x)+[0.,0.,1.])-x)


def refine(v,t,images,span,*,pitch=.0058,radius=.395,limit=.095,power=13.,penalty=.19,
           huber=.062,vertical=0.,exterior=True,visible=True,margin=.21):
    """Use one smooth scalar in object space per family of reference rays."""
    ref=images[0].camera
    if visible:
        from raster import sample
        from base import ramp
        eye,mask,*rest=constraints(images[0],pitch*span)
        first,_,depth=raster_camera(eye,np.float32(eye.project(v)),t,*mask.shape[::-1],exterior_only=exterior)
    evidence=[]
    summary={}
    for e in images[1:]:
        r=e.camera.R
        influence=(np.abs(r[:2]@ref.R[2])**power)*[1.,vertical]
        if max(influence)<1.e-5:continue
        cam,domain,*_ = constraints(e,pitch*span)
        hit,bc,d=raster_camera(cam,np.float32(cam.project(v)),t,*domain.shape[::-1],exterior_only=exterior)
        seen=hit>=0
        for axis,weight in enumerate(influence):
            if weight<1.e-5:continue
            s,m=(seen.T,domain.T) if axis else (seen,domain)
            idx=np.flatnonzero(s.any(1)&m.any(1))
            if not len(idx):continue
            k=np.repeat(idx,2)
            here=row_ends(s[idx]).ravel()
            target=row_ends(m[idx]).ravel()
            x,y=(k,here) if axis else (here,k)
            p=cam.unproject(np.column_stack([x,y,d[y,x]]))
            change=rays(ref,p)
            # Derivative in the true camera, including magnification.
            deriv=(cam.project(p+.001*span*change)[:,axis]-here)/(.001*span)
            reliable=np.abs(deriv)>.18*cam.scale
            p=p[reliable]
            raw=(target[reliable]-here[reliable])/deriv[reliable]
            w=e.gain*weight/(cam.scale*np.sqrt(1.+(raw/(span*huber))**2))
            if visible:
                # The transverse contours constrain the primary side only
                # where a primary camera ray can reach the same patch.
                f=eye.project(p)
                uv=np.float32(f[:,:2])
                seen=sample(np.float32(first>=0),uv)
                delta=sample(np.where(first>=0,depth,0.),uv)/np.maximum(seen,.001)-f[:,2]
                w*=ramp(.3,.98,seen)*ramp(margin,.04,np.abs(delta)/span)
            amount=span*limit*np.tanh(raw/(span*limit))
            evidence.append((p,np.array([1.,0.,0.]),amount,w))
            summary[e.name]=[float(weight),np.percentile(raw,[5,50,95]).tolist()]
    if not evidence:return np.zeros_like(v),summary
    field=interpolate(v,evidence,span*radius,penalty,samples=3.5)[:,0]
    return np.float32(field[:,None]*rays(ref,v)),summary

