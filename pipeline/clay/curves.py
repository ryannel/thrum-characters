"""Small residual corrections from matched profile contours and visible eyelids."""
import cv2
import numpy as np
from scipy import sparse
from scipy.interpolate import RBFInterpolator
from scipy.sparse.linalg import spsolve
from orbital import RINGS
from base import ramp
from raster import raster


def smooth_curve(values,weight,scale):
    n=len(values)
    L=sparse.diags([1.,-2.,1.],np.arange(3),shape=(n-2,n))
    return spsolve((sparse.diags(weight+.02)+(scale**4)*(L.T@L)).tocsc(),weight*values)


def consensus(offsets,span):
    """IRLS on a shared displacement with a curvature penalty. Large
    disagreements, especially at occlusions, should have little influence."""
    target=np.mean(offsets,axis=0)
    disagreement=np.ptp(offsets,axis=0)
    trust=1/(1+(disagreement/(span*.032))**2)
    trust*=1/(1+(target/(span*.07))**4)
    movement=np.zeros_like(target)
    for _ in range(4):
        robust=1/np.sqrt(1+((target-movement)/(span*.028))**2)
        movement=smooth_curve(target,trust*robust,span*.048)
    return movement


def offsets_at(v,t,panels,span):
    # For each horizontal scanline find the visible front envelope. Measure
    # both sides at equal world heights. Do not equate silhouette vertices.
    grid=np.arange(-1.61*span,1.14*span,1.)
    offsets=[]
    for name in ('left','right'):
        o=panels[name]
        cam=o.cam
        sign=int(np.sign(cam.yaw))
        hit=raster(cam.project(v),t,o.w,o.h)[0]>=0
        actual=o.w-1-hit[:,::-1].argmax(1) if sign>0 else hit.argmax(1)
        target=o.hi if sign>0 else o.lo
        change=np.interp(cam.y-grid*cam.scale,np.arange(o.h),(target-actual)*sign/cam.scale)
        offsets.append(change)
    return grid,np.asarray(offsets)


def profile_error(v,t,panels,span):
    grid,errors=offsets_at(v,t,panels,span)
    # A model should not improve its score by fitting the outline of a beard.
    conf=1-(1-panels['front'].confidence)*ramp(-.67,-1.03,grid/span)
    return float(np.average(np.abs(errors).mean(0),weights=conf))


def profile(v,t,panels,span):
    grid,offsets=offsets_at(v,t,panels,span)
    correction=consensus(offsets,span)
    # Limit the support to anatomy in front of the sockets, with the same
    # smooth shift throughout the thickness of the lips and the backing.
    x,y,z=v.T/span
    # Keep lids and their matching inserts together. The sagittal
    # envelope constrains the nose bridge much better than the orbits.
    spread=.18+.24*ramp(-.17,-.76,y)+.6*ramp(.13,.75,y)
    weight=np.exp(-.5*(x/spread)**2)*ramp(-.85,-.16,z)
    weight*=ramp(-1.87,-1.50,y)*ramp(1.40,.75,y)
    weight*=1-(1-panels['front'].confidence)*ramp(-.67,-1.03,y)
    delta=np.zeros_like(v)
    delta[:,2]=weight*np.interp(v[:,1],grid,correction)
    return delta,dict(peakMm=float(abs(delta).max()),
                      disagreementMm=float(np.median(np.ptp(offsets,axis=0))))


def seat(skin,t,eyes,front,points,span):
    """Seat the blank sclerae behind the actual subdivided temporal pads.

    An ellipsoid sized from the projected width may poke through the outer
    cheek. Evaluate the analytic front hemisphere against the skin z buffer
    and the measured aperture before moving a single eyelid. Keep the centre
    as close as possible to the original and retain both pointed canthi.
    """
    scale=front.cam.scale
    supersample=3
    output=[]
    diagnostics=[]
    for (center,radii,ring),(top,bottom,iris) in zip(eyes,RINGS,strict=True):
        poly=points[top+bottom[-2:0:-1]]
        origin=front.cam.project(center)[:2]
        width=round(.42*span*scale*supersample)
        px=scale*supersample
        outline=np.rint((poly-origin)*supersample+width).astype('int32')
        ideal=cv2.fillPoly(np.zeros((2*width,2*width),'uint8'),[outline],1)>0
        view=(front.cam.project(skin)-np.r_[origin,0])*[supersample,supersample,1]+[width,width,0]
        surface=raster(view,t,2*width)[2]
        yy,xx=np.mgrid[-width:width,-width:width]/px
        low=max(.5*np.ptp(poly[:,0])/scale, radii[2])
        initial=None
        best=None
        for radius in np.linspace(radii[0],min(low,radii[0]),9):
            height=1-(xx/radius)**2-(yy/radii[1])**2
            z=front.cam.project(center)[2]+radii[2]*np.sqrt(np.maximum(0,height))
            for shift in np.linspace(0,-.04*span,17):
                visible=(height>0)&(z+shift>surface)
                missed=np.sum(ideal&~visible)/px**2
                spill=np.sum(visible&~ideal)/px**2
                # Extra support well beyond the margin is more objectionable
                # than under-covering a tear duct. Prefer less motion on ties.
                loss=missed+2*spill+shift**2+.25*(radii[0]-radius)**2
                entry=dict(radiusX=float(radius),shiftZ=float(shift),missed=float(missed),spill=float(spill))
                if initial is None:
                    initial=entry
                if best is None or loss<best[0]:
                    best=loss,entry
        choice=best[1]
        output.append((center+[0.,0.,choice['shiftZ']],np.r_[choice['radiusX'],radii[1:]],ring))
        diagnostics.append(dict(before=initial,after=choice))
    return output,diagnostics


def apertures(v,t,eyes,front,points):
    """Observe the actual edge in a supersampled crop and solve for a smooth
    vertical correction supported by each section of the open lid."""
    delta=np.zeros_like(v)
    residuals=[]
    xyz=front.cam.project(v)
    orb=front.cam.project(eyes.v)
    for top,bottom,iris in RINGS:
        poly=points[top+bottom[-2:0:-1]]
        origin=poly.min(0)-7
        factor=3.
        w,h=np.ceil((poly.max(0)+7-origin)*factor).astype(int)
        def local(p):
            return (p-np.r_[origin,0])*[factor,factor,1]
        plane=local(xyz)
        skin=raster(plane,t,w,h)[2]
        shown=raster(local(orb),eyes.t,w,h)[2]>skin
        target=cv2.fillPoly(np.zeros_like(shown,'uint8'),[np.rint((poly-origin)*factor).astype('int32')],1)>0
        valid=shown.any(0)&target.any(0)
        if valid.sum()<w/3:
            continue
        def lines(mask):
            return np.array([mask.argmax(0),h-1-mask[::-1].argmax(0)])
        goal=lines(target)
        current=lines(shown)
        pitch=front.cam.scale*factor
        gap=current[1]-current[0]
        # A column-by-column shift is discontinuous at the tear ducts.
        # Fit one regularised, smooth displacement across both arcs and
        # their lining, vanishing away from actual observations.
        x=np.flatnonzero(valid)[::max(1,round(.5*pitch))]
        sites=np.c_[np.tile(x,2),current[:,x].ravel()]/pitch
        err=(current-goal)[:,x]/pitch
        weight=ramp(0,2.4,gap[x]/pitch)
        field=RBFInterpolator(sites,(np.clip(err,-1.2,1.2)*weight).ravel(),
                              kernel='gaussian',epsilon=1/3.5,smoothing=.32,degree=-1)
        xy=plane[:,:2]/pitch
        gate=ramp(-32,-12,v[:,2])
        ids=np.flatnonzero((gate>0)&((xy>sites.min(0)-14)&(xy<sites.max(0)+14)).all(1))
        delta[ids,1]+=gate[ids]*field(xy[ids])
        residuals.append(float(abs(goal-current)[:,valid].mean()/pitch))
    return delta,dict(lidErrorMm=residuals,peakMm=float(abs(delta).max()))
