"""Measure the free rim from the two opposing silhouettes before local relief."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares
from scipy.sparse.csgraph import dijkstra
from scipy import sparse
from conform import EAR_EDGE, mirror
from raster import raster
from base import ramp, unit, normals
from .volume import visible_side, gradient_normals
from .strain import limit


def graph_for(surface,body):
    q=surface.quad
    edges=np.sort(np.stack([q,np.roll(q,-1,1)],-1).reshape(-1,2),1)
    i,j=np.unique(edges,axis=0).T
    pts=body[surface.ids]
    lengths=np.linalg.norm(pts[i]-pts[j],axis=1)
    return sparse.csr_matrix((lengths,(i,j)),shape=(len(pts),len(pts)))


def ear_view(o,center,points,t,span):
    """Measure tangent-plane error at the pinna with a fixed camera crop."""
    hit,bar,_=raster(o.cam.project(points),t,o.w,o.h)
    n=normals(points,t)@o.cam.R.T
    image=gradient_normals(o,(hit,bar),t,n)
    target=unit(o.normal*np.array(o.signs))
    origin=o.cam.project(center)[:2]
    size=o.cam.scale*span
    y,x=np.mgrid[0:o.h,0:o.w]
    ok=(((x-origin[0])/(.40*size))**2+((y-origin[1])/(.57*size))**2)<1
    return target,image,origin,ok&(o.sdf>2)&(hit>=0)


def register(target,source,origin,mask,scale):
    """Estimate translation, scale and shear in a profile. Support is
    measured in model space. With uniform normals the optimum is identity."""
    y,x=np.where(mask)
    if len(x)<100:
        return None
    sample=np.c_[x,y][::max(1,round(len(x)/2300))]
    points=(sample-origin)/scale
    # Penalise shear more than independent height and width.
    prior=np.array([.095,.095,.15,.07,.07,.15])
    start=np.zeros(6)
    def warp(params):
        return sample+(params[:2]+points@params[2:].reshape(2,2).T)*scale
    for radius in (.052,.026):
        current=cv2.GaussianBlur(source,(0,0),radius*scale)
        desired=cv2.GaussianBlur(target,(0,0),radius*scale)
        values=current[sample[:,1],sample[:,0]].astype(float)
        def distance(params):
            xy=warp(params).T[::-1]
            got=np.array([map_coordinates(c,xy,order=1,mode='nearest')
                          for c in desired.transpose(2,0,1)]).T
            return (got-values).ravel()
        def objective(params):
            return np.r_[distance(params),np.tile(.15*params/prior,max(1,len(sample)//70))]
        solved=least_squares(objective,start,loss='soft_l1',f_scale=.18,
                             bounds=(-prior*2,prior*2),max_nfev=18)
        start=solved.x
    before=float(np.mean(abs(distance(np.zeros(6)))))
    after=float(np.mean(abs(distance(start))))
    return dict(params=start.tolist(),before=before,after=after)


def ear_crops(body,panels,span):
    out={}
    for name in ('left','right'):
        o=panels[name]
        if o.normal is None or not hasattr(o,'signs'):
            continue
        edge=EAR_EDGE if visible_side(o.cam) else mirror()[EAR_EDGE]
        center=body[edge].mean(0)+[0,.045*span,.125*span]
        out[name]=(center,edge)
    return out


def field_error(body,surface,panels,span,crops):
    vals=[]
    v=surface.smooth(body)
    for name,(center,_) in crops.items():
        target,image,_,mask=ear_view(panels[name],center,v,surface.tri,span)
        if mask.any():
            vals.append(np.linalg.norm(target[mask]-image[mask],axis=1).mean())
    report={'earNormal':float(np.mean(vals))} if vals else {}
    # Compare the front and back rim independently of the cartilage. Sample
    # the full band including the branches above the helix and below the lobe.
    errors=[]
    grid=np.arange(-.85*span,.35*span,.25)
    for name in ('front','rear'):
        o=panels[name]
        hit=raster(o.cam.project(v),surface.tri,o.w,o.h)[0]>=0
        for side in (-1,1):
            errors.append(abs(section(hit,o.cam,side,grid)-section(o.mask,o.cam,side,grid)))
    report['rimMm']=float(np.mean(errors))
    return report


def align(body,surface,panels,span,crops):
    """Transfer local registration in the image plane through the pinna.
    The auricle can move relative to the skull, but not across the air gap."""
    from base import triangles
    graph=graph_for(surface,body)
    pts=body[surface.ids]
    proposal=np.zeros_like(pts)
    v=surface.smooth(body)
    stats={}
    for name,(center,edge) in crops.items():
        o=panels[name]
        target,image,origin,mask=ear_view(o,center,v,surface.tri,span)
        fit=register(target,image,origin,mask,o.cam.scale*span)
        if not fit:
            continue
        stats[name]=fit
        params=np.array(fit['params'])
        xy=(o.cam.project(pts)[:,:2]-origin)/(span*o.cam.scale)
        move=(params[:2]+xy@params[2:].reshape(2,2).T)*span
        dist=dijkstra(graph,directed=False,indices=surface.local[edge],min_only=True)
        confidence=ramp(.0,.12,1-fit['after']/max(fit['before'],1.e-6))
        weight=ramp(.72,.18,dist/span)*confidence
        proposal+=(move*[1,-1]@o.cam.R[:2])*weight[:,None]
    if stats:
        for _ in range(3):
            proposal=.5*proposal+.5*(surface.W@proposal)
        proposal,stats['strain']=limit(pts,triangles(surface.quad),proposal)
    result=body.copy()
    result[surface.ids]+=proposal
    return result,stats


def section(mask,cam,side,grid):
    line=np.c_[np.zeros(len(grid)),grid,np.full(len(grid),-90.)]
    x,y=cam.project(line)[:,:2].T
    rows=np.rint(y).astype(int).clip(0,len(mask)-1)
    right=side*cam.R[0,0]>0
    edge=mask.shape[1]-1-mask[rows,::-1].argmax(1) if right else mask[rows].argmax(1)
    return gaussian_filter1d(abs(edge-x)/cam.scale,2)


def ends(grid,edge,tips,span):
    """Both the jump above the helix and the one below the lobe must exist."""
    grad=gaussian_filter1d(edge,.025*span/(grid[1]-grid[0]),order=1)/(grid[1]-grid[0])
    positions=[]
    confidence=[]
    for y,sign in zip(tips,[1,-1]):
        strength=grad*sign
        region=abs(grid-y)<.28*span
        idx=np.argmax(np.where(region,strength,-np.inf))
        positions.append(grid[idx])
        confidence.append(ramp(.55,1.5,strength[idx])*ramp(.28,.2,abs(grid[idx]-y)/span))
    return np.array(positions),np.array(confidence)


def fit_ears(body,surface,panels,span):
    graph=graph_for(surface,body)
    pts=body[surface.ids]
    report={}
    mask={}
    for name in ('front','rear'):
        o=panels[name]
        mask[name]=raster(o.cam.project(surface.smooth(body)),surface.tri,o.w,o.h)[0]>=0
    for side in (-1,1):
        ids=np.asarray(EAR_EDGE if side>0 else mirror()[EAR_EDGE])
        tips=body[ids[[8,0]],1]+np.array([-.05,.1])*span
        grid=np.arange(tips[0]-.36*span,tips[1]+.36*span,.25)
        bindings=[]
        for name in ('front','rear'):
            o=panels[name]
            actual=section(mask[name],o.cam,side,grid)
            guide=section(o.mask,o.cam,side,grid)
            src,qa=ends(grid,actual,tips,span)
            aim,qb=ends(grid,guide,tips,span)
            if min(qa*qb)<=0 or (aim[1]-aim[0])<span*.42:
                continue
            # A different angle can look wider; use only the residual relative
            # to the matching skull in that camera.
            shift=(aim-src)*qa*qb
            target=np.interp(grid+np.interp(grid,src,shift),grid,guide)
            residual=gaussian_filter1d(target-actual,span*.055/.25)
            interior=np.clip(grid,src[0]+span*.06,src[1]-span*.06)
            dx=np.interp(interior,grid,residual)
            bindings.append((shift,src,dx))
        if not bindings:
            report[str(side)]=dict(observations=0)
            continue
        shift,src,dx=[np.mean(a,axis=0) for a in zip(*bindings)]
        if len(bindings)>1:
            shift*=ramp(.24,.08,abs(bindings[0][0]-bindings[1][0])/span)
            dx*=ramp(.2,.07,abs(bindings[0][2]-bindings[1][2])/span)
        # Diffuse on the surface, never across the air gap behind the ear.
        dist=dijkstra(graph,directed=False,indices=surface.local[ids],min_only=True)
        mask_x=ramp(.62,.10,dist/span)
        mask_y=ramp(.73,.18,dist/span)
        y=pts[:,1]
        delta=np.c_[side*mask_x*np.interp(y,grid,dx),mask_y*np.interp(y,src,shift),np.zeros(len(y))]
        for _ in range(4):
            delta=.55*delta+.45*surface.W@delta
        body[surface.ids]+=np.clip(delta,-span*.1,span*.1)
        report[str(side)]=dict(observations=len(bindings),shift=shift.tolist(),peak=float(abs(delta).max()))
    return report
