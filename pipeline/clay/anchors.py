"""Frontal anatomy, using HM08 correspondence sites and observed eye and lip contours."""
import numpy as np
from scipy.interpolate import RBFInterpolator
from base import ramp
from conform import LID, UPPER, LOWER, mirror, islands, neighbor
from orbital import RINGS


def coordinates(points,ipd):
    center=points[[468,473]].mean(0)
    px=(points[473,0]-points[468,0])/ipd
    if not px>0:
        raise ValueError('Bad frontal eye span')
    return (points-center)/[px,-px],center,px


def frontal(body,p,top,span):
    """Diffeomorphic-scale guided displacements. Keep detail out of the global warp."""
    ids=[]
    targets=[]
    smooth=[]
    def anchor(i,goal,weight):
        ids.append(i)
        targets.append(goal)
        smooth.append(weight)
    for i,l in ((133,168),(135,6),(294,4),(317,2),(455,0),(496,17),(747,152)):
        anchor(i,p[l],32 if i!=747 else 65)
    anchor(881,[0,top],120)
    for sign in (-1,1):
        a,b,c=RINGS[int(sign>0)]
        def flip(idx):
            return idx if sign==1 else mirror()[idx]
        for j in [0,2,7,15,19,22,25]:
            ring=flip(LID)
            xx=sign*body[ring,0]
            frac=(xx[j]-xx.min())/np.ptp(xx)
            line=p[a if j<=7 or j>=22 else b]
            x=line[0,0]*(1-frac)+line[-1,0]*frac
            y=np.interp(sign*x,sign*line[:,0],line[:,1])
            anchor(ring[j],[x,y],13)
        for i,k in ((7086,327 if sign>0 else 98),(7191,291 if sign>0 else 61)):
            anchor(flip(i),p[k],18)
        # Outline landmarks are allowed to slide along the face. The final
        # silhouette, including the actual jaw boundary, constrains its width.
        for i,k,l in ((11904,397,172),(11901,378,149),(7449,377,148),(11800,356,127),(11788,323,93)):
            pt=body[flip(i),:2]
            aim=p[k if sign>0 else l]
            anchor(flip(i),pt+np.clip(aim-pt,-span*.1,span*.1)*[.72,.35],130)
    anchor(474,p[13]+[0,.52],12)
    anchor(493,p[14]-[0,.52],12)
    base=body[ids]
    moves=targets-base[:,:2]
    warp=RBFInterpolator(base,moves,smoothing=np.asarray(smooth))
    out=body.copy()
    mask=(body[:,1]>-2.6*span)&(body[:,2]>-2.3*span)
    x,y,z=body[mask].T
    fade=ramp(-2.6,-1.7,y/span)*ramp(-2.3,-.48,z/span)*ramp(1.34,.88,abs(x)/span)
    out[mask,:2]+=warp(body[mask])*fade[:,None]
    return out


def ellipsoids(body,p):
    # The clay inserts support the visible aperture. A wider horizontal axis
    # accommodates the tear ducts without intersecting the outer rim.
    eyes=[]
    for sign in (-1,1):
        ring=LID if sign>0 else mirror()[LID]
        a,b,c=RINGS[int(sign>0)]
        width=abs(p[a[-1],0]-p[a[0],0])
        xy=(p[a[0]]+p[a[-1]])*.5
        xy[1]=p[c,1]
        radius=np.array([width*.645,width*.51,width*.48])
        radius=np.clip(radius,[14,12,11],[19,15,14])
        high=body[ring[[0,15]],2].mean()
        center=np.r_[xy,high-radius[2]-.25]
        eyes.append((center,radius,ring))
    return eyes


def relax_margins(body,p):
    f,_,_=islands()
    W=neighbor(len(body),f)
    move=np.zeros_like(body)
    fixed=np.zeros(len(body),bool)
    eyes=ellipsoids(body,p)
    for j,(center,radii,ring) in enumerate(eyes):
        sign=(-1,1)[j]
        a,b,c=RINGS[j]
        xx=sign*body[ring,0]
        u=(xx-xx.min())/np.ptp(xx)
        # Reconstruct the two individual arcs. Use the template order at the
        # canthi where the measured gap approaches zero.
        top=(np.arange(len(ring))<=7)|(np.arange(len(ring))>=22)
        x=p[a[0],0]*(1-u)+p[a[-1],0]*u
        y=np.where(top,np.interp(sign*x,sign*p[a,0],p[a,1]),np.interp(sign*x,sign*p[b,0],p[b,1]))
        xy=np.c_[x,y]
        z=center[2]+radii[2]*np.sqrt(np.clip(1-(((xy-center[:2])/radii[:2])**2).sum(1),0,1))
        measured=np.c_[xy,z+.82]
        amount=.82*ramp(.0,.11,np.minimum(u,1-u))+.10
        move[ring]=(measured-body[ring])*amount[:,None]
        fixed[ring]=True
    # Fit the deepest opposing wet margins together, then carry the
    # adjustment outward. Moving just the visible red edge can drive the
    # two inner strips through one another.
    from lip_rings import BOOTH
    for side,arc in zip(BOOTH,([13,82,81,80,191,78,61],[13,312,311,310,415,308,291])):
        curve=p[arc].copy()
        curve[0]=(p[13]+p[14])*.5
        for j in (0,1,2,3,4):
            for upper in (True,False):
                ids=side[j,:12] if upper else side[j,19:12:-1]
                width=abs(curve[-1,0])
                u=np.clip(abs(body[ids,0])/width,0,1)
                centerline=np.interp(u,abs(curve[:,0])/width,curve[:,1])
                gap=(1.15,.22,.52,1.27,2.1)[j]*ramp(1.05,.72,u)
                target=centerline+gap*(1 if upper else -1)
                strength=(.50,1.,.78,.41,.16)[j]
                move[ids,1]=strength*(target-body[ids,1])
                fixed[ids]=True
    for _ in range(24):
        move=np.where(fixed[:,None],move,.87*(W@move))
    return body+move,eyes
