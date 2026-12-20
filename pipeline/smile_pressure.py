"""Transfer the observed cheek fold to inferred smiles on a compact rig.

A similar amount of cheek travel need not put a narrow groove in the
same place. Integrate the measured pressure across the disputed spacing
in the moving skin chart. Keep the original data on measured actions.
Use colour ratios only where both shoulders agree with the photograph.
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d

from base import ramp
from commissure import distance
from raster import interp,read,raster,sample


# The full capture uses the start of the atlas for an oblique observation.
# Compact builds have only a front photograph. Store signed coefficients
# there, with the same neutral code and gutter as the oblique chart.
TONE=dict(rect=[.26,.55,.48,.2375],width=768,height=224,row=0,
          neutral=128,scale=127,source='stretch')
LUMA=np.array([.2126,.7152,.0722])


def normal(arc):
    x,y=arc.T[:2]
    return gaussian_filter1d(np.gradient(x,y),2.)


def shoulders(photo,pigment,u):
    """Estimate the extra wavelength dependence at the centre of a fold.

    Compare log ratios to either side independently. An exposed tooth,
    unilateral cast shadow, dark hair or a valley already in the albedo
    cannot establish an extra warm shadow. Never invert attenuation.
    """
    def contrast(rgb):
        values=np.log(np.asarray(rgb,float).clip(0,255)+12.)
        low=np.median(values[:,abs(u)<.44],axis=1)
        def wing(s):
            return np.median(values[:,(u*s>1.82)&(u*s<3.27)],axis=1)-low
        return wing(1),wing(-1)
    seen=contrast(photo)
    old=contrast(pigment)
    def relative(pair):
        left,right=pair
        dark=np.minimum(left,right)
        weight=dark@LUMA
        # Both shoulders should be darker in the short wavelengths.
        # Estimate support relative to disagreement between shoulders.
        colour=np.minimum(left[:,1]-left[:,0],right[:,1]-right[:,0])
        noise=np.abs((left-right)@LUMA)
        trust=ramp(0.,noise+.05,weight)*ramp(0.,.05,colour)
        return trust[:,None]*(np.maximum(dark,0.)-weight[:,None])/np.maximum(.05,weight[:,None])
    observed=relative(seen)
    residual=relative([a-b for a,b in zip(seen,old)])
    # Keep only the common, signed portion. Remove no more of the
    # pressure than the measured shadow in that channel.
    extent=np.minimum(abs(observed),1.)
    return np.sign(observed)*np.clip(np.sign(observed)*residual,0.,extent)


def spectrum(fit,uv,t,position,arcs,albedo):
    """Look up the existing material on the visible surface in the same camera."""
    capture=fit.studies['stretch']
    M=np.asarray(capture.get('mouthMatrix',capture['matrix']))
    inv=np.linalg.inv(M[:2])
    def screen(p):return (p[...,:2]-M[2])@inv
    photo=read(fit.d/capture['source'])
    h,w=photo.shape[:2]
    hit,bar,_=raster(np.c_[screen(position),position[:,2]],t,w,h)
    u=np.linspace(-3.4,3.4,69)
    result={}
    for side,arc in arcs.items():
        x,y=arc.T[:2]
        slope=normal(arc)
        step=side*u[None,:]/np.hypot(1.,slope[:,None])
        xy=screen(np.stack([x[:,None]+step,y[:,None]-step*slope[:,None]],axis=2))
        a,b=np.rint(xy).astype(int).transpose(2,0,1)
        used=(a>=0)&(a<w)&(b>=0)&(b<h)
        a,b=np.clip(a,0,w-1),np.clip(b,0,h-1)
        ok=(used&(hit[b,a]>=0)).all(1)
        coeff=np.zeros((len(arc),3))
        if ok.any():
            i,j=a[ok].ravel(),b[ok].ravel()
            loc=interp(uv,t,hit[j,i],bar[j,i]).reshape(-1,len(u),2)
            painted=sample(albedo,loc*albedo.shape[1::-1]-.5)
            coeff[ok]=shoulders(sample(photo,xy[ok]),painted,u)
        result[side]=gaussian_filter1d(coeff,5.5,axis=0)*ok[:,None]
    return result


def disputed(field,pixels,weight,path):
    """Average only supported samples along each uncertain cross-section.

    The centre sample is always included. Reversed movements and mirror
    images use the same symmetric interval. An agreed pose stays exact.
    """
    y,x=pixels
    support=np.zeros_like(field,dtype='f')
    support[y,x]=weight
    weighted=support*field
    at=np.c_[x,y]
    total=np.zeros(len(y))
    blurred=np.zeros(len(y))
    nodes,masses=np.polynomial.legendre.leggauss(7)
    for u,w in zip(nodes,masses):
        loc=at+u*path
        total+=w*sample(support,loc)
        blurred+=w*sample(weighted,loc)
    old=field[y,x]
    mean=np.divide(blurred,total,out=old.astype(float),where=total>0.)
    return np.where(np.any(path,axis=1),old+weight*(mean-old),old)


def transfer(fit,uv,t,poses,atlas,record,albedo):
    """Adjust inferred pressure and optionally pack the front colour response."""
    from strain import RECT,SIZE,ACTIONS,coverage
    from commissure import solve
    arcs=solve(fit,'stretch')
    if not arcs:return
    q=poses['stretch']
    pixels=(uv-RECT[:2])*SIZE/RECT[2:]-.5
    i,b,_=raster(np.c_[pixels,np.ones(len(pixels))],t,SIZE)
    ok=i>=0
    hit,bar=i[ok],b[ok]
    p=interp(q,t,hit,bar)
    signed,trace,_,_=distance(arcs,p,details=True)
    weight=trace*np.exp(-(signed/6.92)**2)*coverage(p,fit.studies['stretch']['mouth'])
    weight*=ramp(13.,24.,abs(p[:,0]))*ramp(-12.,-28.,p[:,1])*ramp(-30.,-17.,p[:,2])
    active=weight>0.
    if not active.any():return
    y,x=(row[active] for row in np.where(ok))
    p,hit,bar,weight=p[active],hit[active],bar[active],weight[active]
    axis=np.zeros((len(p),2))
    for sign,arc in arcs.items():
        use=p[:,0]*sign>0.
        axis[use,0]=sign
        axis[use,1]=-sign*np.interp(p[use,1],arc[:,1],normal(arc))
    axis/=np.maximum(1.,np.linalg.norm(axis,axis=1)[:,None])
    # Local differential from projected model millimetres to texels.
    # Fade grazing or degenerate triangles before a sample can streak.
    a,c,d=t.T
    dv=np.stack([(q[c]-q[a])[:,:2],(q[d]-q[a])[:,:2]],1)
    dp=np.stack([pixels[c]-pixels[a],pixels[d]-pixels[a]],1)
    forward=np.linalg.det(dv)
    J=np.linalg.pinv(dv)@dp
    step=np.einsum('ij,ijk->ik',axis,J[hit])
    mag=np.linalg.norm(step,axis=1)
    typical=np.median(mag)
    if typical<=0.:return
    weight*=ramp(2.*typical,typical,mag)*(forward[hit]>0.)
    working=weight>0.
    if not working.any():return
    source=atlas[:,:,ACTIONS.index('stretch')].astype('f')-128.
    for key,projection in record['projected']['smile'].items():
        if key in fit.studies or projection['source']!='stretch':continue
        point=interp(poses[key],t,hit,bar)
        # Uniform uncertainty between the two positions, bounded by the
        # broadest local band used for the pressure measurement.
        delta=np.sum(axis*(point[:,:2]-p[:,:2]),axis=1)
        radius=np.clip(abs(delta)*.5,0.,2.52)
        change=disputed(source,(y,x),weight,step*radius[:,None])
        target=atlas[:,:,ACTIONS.index(key)]
        target[y,x]=np.rint(128+projection['weight']*change).clip(1,254).astype('B')
        projection['crossSectionMm']=round(float(np.median(2.*radius[working])),4)
    h,w=TONE['height'],TONE['width']
    if np.any(atlas[:h+18]!=128):return
    slopes=spectrum(fit,uv,t,q,arcs,albedo)
    # First rasterise the gate in the material chart, then reduce it.
    # Fit the low frequency colour of the fold separately from its relief.
    tone=np.zeros((SIZE,SIZE,3),'f')
    for sign,arc in arcs.items():
        use=p[:,0]*sign>0.
        for channel in range(3):
            tone[y[use],x[use],channel]=weight[use]*np.interp(
                p[use,1],arc[:,1],slopes[sign][:,channel],left=0.,right=0.)
    rect=TONE['rect']
    top=round((rect[1]-RECT[1])*SIZE/RECT[3])
    bottom=top+round(rect[3]*SIZE/RECT[3])
    reduced=cv2.resize(tone[top:bottom],(w,h),interpolation=cv2.INTER_AREA)
    packed=np.rint(128+127.*cv2.GaussianBlur(reduced,(0,0),1.25)).clip(1,255).astype('B')
    if np.any(packed!=128):
        atlas[:h,:w,:3]=packed
        record['cheekColour']=TONE.copy()
