"""Apply a measured turn to the actual edge midpoints on one subdivided hollow."""
from dataclasses import replace

import numpy as np
from PIL import Image

import h3_balance_detail as prior
from h3_front_margin import grid_owners, tessellate, new_contour, taper
from h3_front_transfer import sample, unit, fuse, turn_support
from depth.integration import screened, turns
from sculpt.sequence import complete


def window(view, z, normal, dense, part, field, grid, owner, *, adaptive, length):
    """Use the earlier sensor weights as a control with identical vertex placement."""
    local,rotation,(a,b,c,d) = field
    x0,x1,y0,y1 = grid
    iy,ix = np.mgrid[y0:y1+1,x0:x1+1]
    y,x = iy.astype("f")*.5,ix.astype("f")*.5
    h,w = z.shape
    u = ((x+.5)*(prior.base.SIZE[0]/w)-a)*(768/(c-a))-.5
    j = ((y+.5)*(prior.base.SIZE[1]/h)-b)*(1024/(d-b))-.5
    distance = np.minimum.reduce((u,j,767-u,1023-j))
    domain = sample(owner,x,y)>.999
    measured = domain&(sample(view.valid,x,y)>.999)
    before = turns.midpoint_grid(z,ix,iy)
    original = unit(sample(normal,x,y))
    fine = unit(sample(local,u,j))
    full = unit(sample(dense,(x+.5)*(dense.shape[1]/w)-.5,
                             (y+.5)*(dense.shape[0]/h)-.5))
    fade = domain*np.clip(distance/(768*.14),0.,1.)
    target = fuse(original,fine,fade)
    if part=="head":
        low = fuse(original,full,fade)
        target = unit(low+turn_support(full)[...,None]*(target-low))
    if part.startswith("foot"):
        target = unit(.25*original+.75*target)

    reach = np.full(before.shape,length)
    confirmed = np.zeros_like(domain)
    if adaptive:
        # A camera tilt can change absolute direction. Measure the signed
        # change across a feature at two resolutions before trusting a turn
        # that was too steep for the original absolute-angle gate.
        weight = turns.supported(full,fine,measured)
        confirmed = weight>.5
        use = .85*weight*fade*(fine[...,2]>.055)
        target = unit(target+use[...,None]*(fine-target))
        target = unit(original+(.6+.4*weight)[...,None]*(target-original))
        reach = .002+.0025*weight
    confidence = np.where(measured,1.,.2)*(length/reach)**2
    after = screened.integrate(before,target,domain,view.camera.scale*2,length,step=.060,
                               confidence=confidence)
    edge = taper((distance-6)/(768*.12))*domain
    delta = edge*.003*np.tanh((after-before)/.003)
    discrepancy = np.abs(before-sample(z,x,y))[measured]
    return before,delta,domain,dict(grid=grid,valid=int(measured.sum()),rotation=rotation,
        unsupported=int((domain & ~measured).sum()),confirmed=int(confirmed.sum()),
        medianReachMm=round(1000*float(np.median(reach[measured])),5),
        diagonalUm=np.percentile(discrepancy*1.e6,[95,99,100]).round(4).tolist(),
        shiftMm=np.percentile(np.abs(delta[measured])*1000,[50,95,100]).round(5).tolist())


def refine(solver, photo, initial, fields, *, length, adaptive):
    v = photo.view
    mesh,support,z,details = prior.base.source.stamp(photo,initial,{})
    limits,owner = grid_owners(v.foreground,{k:row[2] for k,row in fields.items()})
    xyz,faces,(x,y) = tessellate(v,mesh,owner,limits)
    used = np.zeros(len(x),bool)
    _,normal = complete(v)
    for i,(part,grid) in enumerate(limits.items(),start=1):
        a,b,c,d = grid
        before,delta,domain,details[part] = window(v,z,normal,solver.data["normal1536"],part,
            fields[part],grid,owner==i,adaptive=adaptive,length=length)
        idx = np.flatnonzero((x>=a)&(x<=b)&(y>=c)&(y<=d))
        use = idx[domain[y[idx]-c,x[idx]-a]]
        at = y[use]-c,x[use]-a
        if used[use].any() or np.max(np.abs(xyz[use,2]-before[at]))>1.e-7:
            raise ValueError("Check diagonal, chart and window ownership")
        xyz[use,2] += delta[at]
        used[use] = True
    result = replace(mesh,xyz=xyz.astype("f").astype(float),faces=faces,prior=np.zeros(len(xyz),"f"))
    target = initial.copy()
    target[v.foreground] = result.xyz[:int(v.foreground.sum()),2]
    with Image.open(solver.folder/"image.png") as original:
        colour = np.asarray(original.convert("RGB"))
    result,edge = new_contour(v,result,target,colour)
    return result,np.pad(support,(0,len(xyz)-len(support))),target,dict(windows=details,edge=edge)
