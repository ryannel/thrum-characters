"""Characterise a coherent model response along an observed colour contour.

Operate on direction measurements, never on a photograph. A low-order fit
around the contour estimates only the signal repeated along the marked edge.
Keep the measured directions and return the proposed change on its own.
"""
import numpy as np
from scipy import ndimage

from .mosaic import smoothstep, unit


def basis(phi,order):
    t = phi[...,None]*np.arange(1,order+1)
    return np.concatenate([np.ones_like(t[...,:1]),np.sin(t),np.cos(t)],axis=-1)


def rays(mark,centre,count=720,*,diagnostic=False):
    """Trace the last exit. Re-entrant rays are for a negative control only."""
    if mark.ndim!=2 or mark.dtype!=bool or not mark.any():
        raise ValueError("Check detached mark")
    y,x = np.nonzero(mark)
    a,b = centre
    r = np.hypot(y-b,x-a)
    t = np.arange(0.,r.max()+4.,.25)
    phi = (np.arange(count)*2*np.pi)/count
    u = a+np.outer(np.cos(phi),t)
    v = b+np.outer(np.sin(phi),t)
    seen = ndimage.map_coordinates(mark.astype("f"),(v,u),order=1)>.5
    radii = t[(seen.shape[1]-1)-np.argmax(seen[:,::-1],axis=1)]+.125
    if not diagnostic and np.any(seen[:,1:]&~seen[:,:-1]):
        raise ValueError("An occluded boundary cannot supply a radial estimate")
    if not seen[:,0].all() or np.min(radii)<.72*np.max(radii):
        raise ValueError("Require one roughly round isolated mark")
    return radii


def estimate(field,centre,radii,*,order=8,scale=.13,limit=9.,guard=.8,narrow=True):
    """Fit the repeatable residual between inner and outer flank measurements.

    Regress each vector component on a quadratic in radial position using
    flanks only. Fit the lowest angular harmonics of the residual through
    the boundary. Strong bends and unsupported spokes cannot set the trend.
    Angles are in degrees. The returned vector delta is an inference.
    """
    if (field.ndim!=3 or field.shape[2]!=3 or radii.ndim!=1 or not 1<=order<len(radii)//4
            or not np.isfinite(radii).all() or np.min(radii)<=0 or not np.isfinite(field).all()
            or scale<=0 or guard<0 or limit<=0):
        raise ValueError("Supply a direction field and an ordered contour")
    count = len(radii)
    radius = np.median(radii)
    width = max(radius*scale,3.)
    a,b = centre
    phi = np.arange(count)*(2*np.pi/count)
    t = np.linspace(-1.6,1.6,65)
    rho = radii[:,None]+width*t
    u = a+rho*np.cos(phi)[:,None]
    v = b+rho*np.sin(phi)[:,None]
    vec = np.stack([ndimage.map_coordinates(layer,(v,u),order=1) for layer in field.transpose(2,0,1)],axis=-1)
    live = (np.linalg.norm(vec,axis=-1)>.95).all(axis=1)
    vec = unit(vec).astype(float)
    stable = np.min(vec[:,:,2],axis=1)>.05
    edge = (abs(t)>=1.-1.e-6)
    design = np.vander(t,N=3)
    predicted = np.einsum("ab,ibc->iac",design@np.linalg.pinv(design[edge]),vec[:,edge])
    target = vec-unit(predicted)
    fit = np.percentile(np.linalg.norm(target[:,edge],axis=2),90,axis=1)
    quality = live*stable/(1+(fit/np.radians(1.5))**2)
    if quality.sum()<.45*count or np.count_nonzero(quality>.5)<.2*count:
        raise ValueError("Not enough reliable flanks")
    modes = basis(phi,order)
    gram = modes.T@(quality[:,None]*modes)
    reg = np.diag(np.r_[0.,np.tile((np.arange(1,order+1)/order)**4,2)])*.05
    solution = np.linalg.solve(gram+quality.sum()*reg,modes.T*quality)
    common = np.einsum("ij,jkl->ikl",modes@solution,target)
    # Estimate the tilt change across the mark separately from the local
    # ring sharpness. Compare symmetric flanks on each ray. Only a
    # coherent departure from the outer orientation is considered.
    radial = np.column_stack((np.cos(phi),-np.sin(phi),0*phi))
    z = np.arctan2((vec*radial[:,None,:]).sum(2),vec[:,:,2])
    inner,outer = np.median(z[:,(t<-.5)&(t>-1.2)],axis=1),np.median(z[:,(t>.5)&(t<1.2)],axis=1)
    derivative = np.median(np.diff(z,axis=1)[quality>.5],axis=0)
    flank = np.median(np.r_[derivative[:14],derivative[-14:]])
    bias = np.median((inner-outer)[quality>.5])+34*flank
    jump = np.clip(bias,-np.radians(4.),np.radians(4.))
    # Infer a bias in the direction facing the colour boundary, preserve
    # tangent and local variations.
    support = smoothstep((1.28-abs(t))/.68)
    d = (vec*radial[:,None,:]).sum(2)
    jacobian = radial[:,None,:]*vec[:,:,2:3]
    jacobian[:,:,2] -= d
    response = (.75-.25*t)[None,:,None]*jump*jacobian
    common = common*support[None,:,None]
    strength = np.degrees(np.percentile(np.linalg.norm(common,axis=2).max(1)[live&stable],50))
    gain = smoothstep((strength-guard)/1.5)
    common = (common+(response*support[None,:,None] if narrow else 0.))*gain
    common *= np.minimum(1.,np.radians(limit)/np.maximum(1.e-8,np.linalg.norm(common,axis=2)))[...,None]
    # The per-pixel decision also needs supported flanks. Avoid extrapolating
    # a fitted trend across the silhouette or onto another surface.
    neighbours = max(1,int(round(count*.02)))
    allowed = ndimage.minimum_filter1d((stable&live).astype("f"),2*neighbours+1,mode="wrap")
    # Compact ramp entirely inside supported arcs.
    arcs = ndimage.distance_transform_edt(np.tile(allowed,3))[count:2*count]
    visible = smoothstep(arcs/neighbours)
    y,x = np.indices(field.shape[:2])
    ix = np.arctan2(y-b,x-a)*(count/(2*np.pi))%count
    d = ndimage.map_coordinates(radii,[ix],order=1,mode="grid-wrap")
    cross = (np.hypot(y-b,x-a)-d)/width
    keep = abs(cross)<1.3
    angle = ix[keep]
    j = (cross[keep]-t[0])/(t[1]-t[0])
    offset = np.stack([ndimage.map_coordinates(ch,(angle,j),order=1,mode="grid-wrap")
                       for ch in common.transpose(2,0,1)],axis=-1)
    offset *= ndimage.map_coordinates(visible,[angle],order=1,mode="grid-wrap")[:,None]
    delta = np.zeros_like(field,dtype="f")
    ids = np.nonzero(keep)
    move = (np.linalg.norm(offset,axis=1)>1.e-7)&(np.linalg.norm(field[keep],axis=1)>.99)
    delta[tuple(i[move] for i in ids)] = (unit(field[keep][move]-offset[move])-field[keep][move]).astype("f")
    return delta,dict(radius=round(float(radius),3),halfWidth=round(float(width),3),
                      usable=int((live&stable).sum()),arcs=count,gain=round(float(gain),6),
                      measured=round(float(strength),6),biasDeg=round(float(np.degrees(jump)),6),changed=int(move.sum()))


def broad(field,centre,radii,*,guard=1.,reach=.57,gain=1.1):
    """Test a broader response instead of returning to zero at both shoulders."""
    detail,stats = estimate(field,centre,radii,guard=guard,narrow=False)
    if stats["gain"]==0:
        return detail,stats
    a,b = centre
    y,x = np.indices(field.shape[:2])
    rho = np.hypot(y-b,x-a)
    radius = np.median(radii)
    angle = np.arctan2(y-b,x-a)*len(radii)/(2*np.pi)%len(radii)
    d = ndimage.map_coordinates(radii,[angle],order=1,mode="grid-wrap")
    cross = (rho-d)/radius
    boost = np.minimum(rho/radius*1.35,1.)*smoothstep((reach-cross)/(2.*reach))
    axis = np.stack((x-a,b-y,np.zeros_like(x)),axis=-1)/np.maximum(.001,rho)[:,:,None]
    theta = -boost*np.radians(stats["biasDeg"])*stats["gain"]*gain
    p = unit(field+detail)
    dot = (p*axis).sum(2)
    q = p+(p[...,2]*np.sin(theta)+dot*(np.cos(theta)-1.))[:,:,None]*axis
    q[:,:,2] = p[:,:,2]*np.cos(theta)-dot*np.sin(theta)
    out = (q-field).astype("f")
    out[(rho<.001)|(cross>=reach)|(np.linalg.norm(field,axis=2)<.95)] = 0.
    stats.update(changed=int(np.count_nonzero(np.any(out,axis=2))),reach=reach)
    return out,stats
