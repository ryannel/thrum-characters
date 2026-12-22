"""One subdivided sheet. Recover detail in five registered parts of the same photo."""
from dataclasses import replace

import numpy as np
from PIL import Image

import h3_capture_fit as base
from h3_front_margin import grid_owners, tessellate, new_contour, taper
from h3_front_transfer import sample, unit, fuse, turn_support
from depth.integration.screened import integrate
from sculpt.sequence import complete


def training(solver, plan):
    """Add only the two tight foot observations. Never supply the wider controls."""
    data,window = solver.data.copy(),solver.window.copy()
    with np.load(solver.folder/"samples/samples.npz",allow_pickle=False) as archive:
        for part in ("foot0","foot1"):
            suffix = base.REGIONS[part][0]
            for key in ("normal"+suffix,"pointmap"+suffix):
                data[key] = archive[key]
                window[key] = plan["jobs"][key]
    if set(data)!=set(window) or any(k.startswith("held") for k in data):
        raise ValueError("Keep the wider controls closed")
    return data,window


def directions(solver, plan):
    data,window = training(solver,plan)
    result = {}
    for part,(suffix,_) in base.REGIONS.items():
        if part in base.transfer.PARTS:
            result[part] = solver.turn(part)
        else:
            box,whole,local,mask,*_ = base.crop_pair(solver.folder,data,window,suffix)
            matrix,stats = base.calibrate(whole[0],local[0],mask)
            result[part] = ((local[0]@matrix.T).astype("f"),stats["rotvecDeg"],box)
    return result


def detail(view, base_z, normal, dense, part, field, grid, owner, *, length, cap):
    """Integrate a short-range correction with the measured slopes at the edge.

    A tight prediction can contribute direction, never its range origin.
    Preserve the coarse shape through the screen and fade only at sensor
    boundaries. Do not ring the fingertip with a zero-displacement border.
    """
    local,rotation,(a,b,c,d) = field
    x0,x1,y0,y1 = grid
    y,x = np.mgrid[y0:y1+1,x0:x1+1].astype("f")*.5
    h,w = view.z.shape
    u = ((x+.5)*(base.SIZE[0]/w)-a)*(768/(c-a))-.5
    j = ((y+.5)*(base.SIZE[1]/h)-b)*(1024/(d-b))-.5
    distance = np.minimum.reduce((u,j,767-u,1023-j))
    domain = sample(owner,x,y)>.999
    measured = domain&(sample(view.valid,x,y)>.999)
    before = sample(base_z,x,y)
    original = unit(sample(normal,x,y))
    fine = unit(sample(local,u,j))
    fade = domain*np.clip(distance/(768*.14),0.,1.)
    target = fuse(original,fine,fade)
    if part=="head":
        full = unit(sample(dense,(x+.5)*(dense.shape[1]/w)-.5,
                                 (y+.5)*(dense.shape[0]/h)-.5))
        low = fuse(original,full,fade)
        use = turn_support(full)
        target = unit(low+use[:,:,None]*(target-low))
    if part.startswith("foot"):
        target = unit(.25*original+.75*target)
    after = integrate(before,target,domain,view.camera.scale*2,length,step=.060,
                      confidence=np.where(measured,1.,.2))
    edge = taper((distance-6)/(768*.12))*domain
    delta = edge*cap*np.tanh((after-before)/cap)
    record = dict(grid=list(grid),valid=int(measured.sum()),rotation=rotation,
                  unsupported=int((domain & ~measured).sum()),length=length,cap=cap,
                  shiftMm=np.percentile(np.abs(delta[measured])*1000,[50,95,100]).round(5).tolist())
    return delta,domain,record


def refine(solver, photo, initial, fields, *, length=.003, cap=.003):
    v = photo.view
    mesh,support,z,details = base.source.stamp(photo,initial,{})
    limits,owner = grid_owners(v.foreground,{k:row[2] for k,row in fields.items()})
    xyz,faces,(x,y) = tessellate(v,mesh,owner,limits)
    used = np.zeros(len(x),bool)
    _,normal = complete(v)
    dense = solver.data["normal1536"]
    for i,(part,grid) in enumerate(limits.items(),start=1):
        a,b,c,d = grid
        delta,domain,details[part] = detail(v,z,normal,dense,part,fields[part],grid,owner==i,
                                           length=length,cap=cap)
        idx = np.flatnonzero((x>=a)&(x<=b)&(y>=c)&(y<=d))
        at = (y[idx]-c,x[idx]-a)
        accepted = domain[at]
        use = idx[accepted]
        if used[use].any():
            raise ValueError("Overlapping observation windows")
        xyz[use,2] += delta[at][accepted]
        used[use] = True
    result = replace(mesh,xyz=xyz.astype("f").astype(float),faces=faces,prior=np.zeros(len(xyz),"f"))
    target = initial.copy()
    target[v.foreground] = result.xyz[:int(v.foreground.sum()),2]
    with Image.open(solver.folder/"image.png") as original:
        colour = np.asarray(original.convert("RGB"))
    result,edge = new_contour(v,result,target,colour)
    return result,np.pad(support,(0,len(xyz)-len(support))),target,dict(windows=details,edge=edge)
