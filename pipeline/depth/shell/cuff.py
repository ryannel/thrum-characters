"""An open body attachment from consistent terminal contour observations.

Infer one smooth 3D loop, independently of any candidate. The same loop is
used for support extrapolation and trimming after volume reconstruction.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from .clip import crop
from .boundary import loop
from .surface import topology


def samples(e,span,start):
    """Use last foreground pixels with interior range for the depth axis."""
    c=e.camera
    stride=max(1,int(round(c.scale*span*.012)))
    support=e.domain
    x=np.arange(0,support.shape[1],stride)
    x=x[support[:,x].any(0)]
    y=support.shape[0]-1-np.argmax(support[::-1,x],axis=0)
    inset=np.maximum(1,np.rint(c.scale*span*np.linspace(.015,.05,7)).astype(int))
    rows=np.maximum(0,y[:,None]-inset)
    z=np.median(e.z[rows,x[:,None]],axis=1)
    p=c.unproject(np.column_stack((x,y,z)))
    stable=support[rows,x[:,None]].all(1)&np.isfinite(p).all(1)
    return p[stable&(p[:,1]<start)]


def modes(angle,count):
    fields=[np.ones_like(angle)]
    for i in range(1,count+1):
        fields.extend((np.cos(angle*i),np.sin(angle*i)))
    return np.stack(fields,axis=-1)


@dataclass
class Termination:
    center: np.ndarray
    radii: np.ndarray
    radial: np.ndarray
    level: np.ndarray
    top: float
    span: float

    def phase(self,xz):
        q=(xz-self.center)/self.radii
        return np.arctan2(q[...,1],q[...,0])

    def height(self,angle):
        y=modes(angle,(len(self.level)-1)//2)@self.level
        return np.minimum(y,self.top-.045*self.span)

    def coordinates(self,circle):
        angle=np.arctan2(circle[:,1],circle[:,0])
        modulation=modes(angle,(len(self.radial)-1)//2)@self.radial
        xz=self.center+circle*(self.radii*modulation[:,None])
        return xz,self.height(angle)


def fourier(angle,value,scale,harmonics,regularization):
    P=modes(angle,harmonics)
    reg=regularization*np.repeat(np.arange(harmonics+1)**2,2)[1:]
    def residual(x):
        return np.r_[P@x-value,np.sqrt(len(value))*reg*x]/scale
    x0=np.zeros(P.shape[1])
    x0[0]=np.median(value)
    return least_squares(residual,x0,loss='soft_l1').x


def level_curve(angle,value,scale,harmonics,regularization):
    """Robust attachment heights with a quadratic bending cost.

    A slanted cut of a cylinder is a first harmonic. Charge only higher
    frequencies, with the squared curvature of departure from that plane.
    The input may contain a cropped tile or an abrupt change of framing.
    Dampen those measurements without robustifying the physical stiffness.
    """
    if scale<=0 or regularization<=0 or harmonics<1:
        raise ValueError('Invalid terminal contour scale')
    a=modes(angle,harmonics)
    k=np.repeat(np.arange(harmonics+1),2)[1:]
    prior=np.diag(len(value)*(regularization*np.maximum(0,k*k-1))**2)
    x=np.zeros(a.shape[1])
    x[0]=np.median(value)
    for _ in range(24):
        r=(a@x-value)/scale
        at=a.T/np.sqrt(1.+r*r)
        x=np.linalg.solve(at@a+prior,at@value)
    return x


def projected_curve(cuff,images,angle,value,scale,bend,weight):
    """Bound a terminal cut by the foreground of opposing cameras.

    Fitting only the NEAR end of each observed ray can put the far side
    well outside the silhouette of the same view. A solid attachment has
    to clear both. Limit the effect of cropped and missing observations.
    """
    if scale<=0 or bend<=0 or weight<=0:
        raise ValueError('Invalid projection restraint')
    count=(len(cuff.level)-1)//2
    P=modes(angle,count)
    k=np.repeat(np.arange(count+1),2)[1:]
    prior=np.diag(len(value)*(bend*k*k)**2)
    theta=np.arange(360)*np.pi/180.
    A=modes(theta,count)
    xz,_=cuff.coordinates(np.column_stack([np.cos(theta),np.sin(theta)]))
    x=cuff.level.copy()
    sensors=[]
    for e in images:
        c=e.camera
        if abs(c.R[2,1])>.5 or c.R[1,1]<.5:
            continue
        h,w=e.domain.shape
        y=h-1-np.argmax(e.domain[::-1],axis=0)
        use=e.domain.any(0)&(y<h-1)
        sensors.append((c,y,use))
    for _ in range(14):
        levels=A@x
        points=np.column_stack([xz[:,0],levels,xz[:,1]])
        # IRLS on the observed side and a one-sided silhouette constraint
        # on every side. The exponent on the latter is subquadratic so an
        # isolated high cut does not dominate several consistent views.
        at=P.T/np.sqrt(1.+((P@x-value)/scale)**2)
        mat=at@P+prior
        rhs=at@value
        for c,rim,use in sensors:
            q=c.project(points)
            u=q[:,0]
            idx=np.clip(u.astype(int),0,len(use)-2)
            inside=(u>=0.)&(u<=len(use)-1)&use[idx]&use[idx+1]
            obs=rim[idx]+(rim[idx+1]-rim[idx])*(u-idx)
            gap=(q[:,1]-obs)/(c.scale*c.R[1,1])
            bound=levels+gap
            # At the side of a bust, the last measured pixel can
            # belong to a different object contour entirely.
            hit=inside&(gap>0)&(bound<cuff.top)
            strength=weight*len(value)/max(1,len(theta)*len(sensors))
            w=strength*hit/(1.+(gap/scale)**2)**.33
            mat+=(A.T*w)@A
            rhs+=(A.T*w)@bound
        update=np.linalg.solve(mat,rhs)
        x=.4*x+.6*update
    return x


def estimate(images,span,start,*,bend=0.,hull=0.,fit_contour=False):
    points={}
    for e in images:
        if abs(e.camera.R[2,1])>.5:continue
        obs=samples(e,span,start)
        if len(obs)>=10:
            points[e.name]=obs
    if len(points)<3:
        raise ValueError('Insufficient independent contours for attachment')
    p=np.vstack(list(points.values()))
    q=p[:,[0,2]]
    lo,hi=np.percentile(q,[3,97],axis=0)
    ref=(hi-lo)*.5
    if min(ref)<.08*span:raise ValueError('Degenerate terminal contour')
    def residual(x):
        return np.linalg.norm((q-x[:2])/x[2:],axis=1)-1.
    result=least_squares(residual,np.r_[(lo+hi)*.5,ref],loss='soft_l1',f_scale=.075,
                         bounds=(np.r_[lo,ref*.66],np.r_[hi,ref*1.45])).x
    center,radii=result[:2],result[2:]
    theta=np.arctan2(*((q-center)/radii).T[::-1])
    radius=1.+residual(result)
    keep=np.abs(radius-1.)<.30
    if keep.sum()<12:raise ValueError('Unreliable terminal contour')
    radial=fourier(theta[keep],radius[keep],.075,3,.038)
    if bend:
        level=level_curve(theta[keep],p[keep,1],span*.05,4,bend)
    else:
        level=fourier(theta[keep],p[keep,1],span*.05,4,.028)
    cuff=Termination(center,radii,radial,level,start,span)
    if hull:
        cuff.level=level=projected_curve(cuff,images,theta[keep],p[keep,1],span*.05,bend,hull)
    if fit_contour:
        from .terminal import fit_contours
        cuff=fit_contours(cuff,images)
        level,radial=cuff.level,cuff.radial
    info=dict(center=center.tolist(),radii=radii.tolist(),levels=level.tolist(),radial=radial.tolist(),
              counts={key:len(x) for key,x in points.items()},used=int(keep.sum()),
              heightErrorMm=np.percentile(abs(cuff.height(theta)-p[:,1]),[50,95]).tolist())
    if fit_contour:
        info['fitContour']=True
    return cuff,info


def trim(v,t,cuff):
    shifted=np.array(v,dtype=float)
    shifted[:,1]-=cuff.height(cuff.phase(shifted[:,[0,2]]))
    # Snap a near-coincident vertex instead of manufacturing a zero-length edge.
    shifted[np.abs(shifted[:,1])<.00014*cuff.span,1]=0.
    p,faces=crop(shifted,t,1,0.)
    rim=loop(faces,len(p))
    p[:,1]+=cuff.height(cuff.phase(p[:,[0,2]]))
    data=topology(p,faces)
    if data['badEdges']!=len(rim) or data['components']!=1:
        raise ValueError('Bad attachment '+str(data))
    return p,faces,dict(boundary=len(rim),topology=data)



def support(v,t,images,span,*,start,step=.022,padding=.21,bend=0.,hull=0.,fit_contour=False):
    """Continue the last measured cross-section past the attachment.

    A sacrificial extension keeps the volume kernel away from the free
    edge. Its cap is removed before the final surface is inspected.
    """
    from .boundary import track
    from .surface import normals
    from base import ramp
    cuff,info=estimate(images,span,start,bend=bend,hull=hull,fit_contour=fit_contour)
    from .clip import attachment_crop
    body,tri,ids,cut=attachment_crop(v,t,1,start)
    info['cut']=cut
    edge=body[ids][:,[0,2]]
    center=(edge.max(0)+edge.min(0))/2.
    size=np.ptp(edge,axis=0)/2.
    if min(size)<step*span:
        raise ValueError('Insufficient loop radius')
    circle=track(edge,center,size)
    goal,end=cuff.coordinates(circle)
    arc=np.linalg.norm(np.roll(edge,-1,0)-edge,axis=1)
    weights=.5*(arc+np.roll(arc,1))
    space=np.sum((edge[:,None]-edge[None,:])**2,axis=2)
    kernel=np.exp(-.5*space/(.065*span)**2)*weights
    n=kernel@normals(body,tri)[ids]
    n/=np.maximum(1.e-10,np.linalg.norm(n,axis=1,keepdims=True))
    slope=n[:,[0,2]]*n[:,1:2]/np.maximum(.15,1.-n[:,1:2]**2)
    verts=[body]
    faces=[tri]
    count=len(body)
    def ring(xz,y):
        nonlocal ids,count
        a,b=ids,np.roll(ids,-1)
        ids=np.arange(len(a),dtype='i')+count
        count+=len(a)
        faces.extend([np.c_[b,a,ids],np.c_[b,ids,np.roll(ids,-1)]])
        verts.append(np.c_[xz[:,0],y,xz[:,1]])
    extent=(start-end)[:,None]
    layers=max(3,int(np.ceil(extent.max()/(step*span))))
    for fraction in np.linspace(0.,1.,layers+1)[1:]:
        d=extent*fraction
        tangent=edge+slope*d/(1.+d/(span*.34))
        curve=tangent+ramp(0.,1.,fraction)*(goal-tangent)
        ring(curve,start-d[:,0])
    # End the skirt on a plane below all observations. The bevel and the
    # cap are outside the kernel support for every visible contour point.
    lower=end.min()-padding*span
    layers=max(2,int(np.ceil((end.max()-lower)/(step*span))))
    for fraction in np.linspace(0.,1.,layers+1)[1:]:
        ring(goal,end+(lower-end)*fraction)
    faces.append(np.c_[np.roll(ids,-1),ids,np.full(len(ids),count,'i')])
    verts.append(np.array([[cuff.center[0],lower,cuff.center[1]]]))
    info.update(start=start,limit=float(lower),seamVertices=len(ids))
    return np.vstack(verts),np.vstack(faces).astype('i'),info
