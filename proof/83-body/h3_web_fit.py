"""Fit registered changes of direction along the two sides of each finger contact."""
from dataclasses import replace

import numpy as np

from h3_edge_detail import read, unit
from depth.rays import face_geometry
from depth.section import outward, raster_camera
from depth.integration import pinned, projective, sampled, tangents, traces, turns

# Influence of absolute local directions, along-trace changes and original corners.
METHODS = {"anchored":(.1,6.,.6), "excess":(.15,4.,.75), "force":(.6,30.,4.), "web":(.1,6.,.6)}


def distance(lines,xy):
    return np.minimum.reduce([line.distance(*xy.T) for line in lines])


def parallel(line,scale,offsets,step,margin):
    """Integer pixel centres along one family of lines. Never sample the cut."""
    if (offsets.ndim!=1 or not np.isfinite(offsets).all() or not len(offsets) or
            min(abs(offsets))<.2 or step<1 or scale<8 or margin<1 or
            line.end-line.start<=2*margin):
        raise ValueError("Check finger offsets and trace length")
    y = np.arange((line.start+margin)*scale,(line.end-margin)*scale,step)
    v = (y+.5)/scale-.5
    center = -line.signed(np.zeros(len(y)),v)
    x = np.rint((center[None,:]+.5+offsets[:,None])*scale-.5).astype(int)
    pixels = np.stack(np.broadcast_arrays((x+.5)/scale-.5,v),axis=-1)
    if np.any(line.signed(*pixels.transpose(2,0,1))*np.sign(offsets[:,None])<.125):
        raise ValueError("A trace switched banks")
    return x,y,pixels


def raster(camera,xyz,faces,scale,x,y):
    left,top = int(x.min()//scale)-2,int(y.min()//scale)-2
    right,bottom = int(x.max()//scale)+3,int(y.max()//scale)+3
    c = camera.resample(scale,(left*scale,top*scale))
    i,j = x-left*scale,y-top*scale
    hit,bc,_ = raster_camera(c,c.project(xyz),faces,(right-left)*scale,(bottom-top)*scale)
    return hit[j,i],bc[j,i]


def strips(v,lines,field,box,xyz,faces):
    """Integrate over a band on either side. Use the tight prediction only."""
    scale = 8
    groups = []
    for line in lines:
        x,y,xy = parallel(line,scale,np.r_[-22:-1,2:23]/scale,1,1)
        n = unit(read(field,xy.reshape(-1,2),v.z.shape,box)).reshape(*x.shape,3)
        hit,_ = raster(v.camera,xyz,faces,scale,x,y)
        groups.append(traces.chords(hit,n,3))
    pairs,directions = (np.vstack(items) for items in zip(*groups,strict=True))
    return pairs,directions,scale**-2


def weights(previous,observed,method):
    """Do not straighten a change already explained by the field."""
    if (method not in METHODS or observed.ndim!=3 or observed.shape[1:]!=(2,3) or
            observed.shape!=previous.shape or not np.isfinite(observed).all() or
            not np.isfinite(previous).all()):
        raise ValueError("Check the two directions of each chord")
    if method=="force":
        return np.ones(len(previous))
    a,b = (v[:,0]-v[:,1] for v in (previous,observed))
    if method=="excess":
        mismatch = np.linalg.norm(a,axis=1)-np.linalg.norm(b,axis=1)
    else:
        mismatch = np.linalg.norm(a-b,axis=1)
    return turns.ramp(mismatch,np.deg2rad(2.),np.deg2rad(6.))


def solve(study,mesh,marks,method):
    amount,gain,tilt = METHODS[method]
    v,mask = study.trial.view,study.contact
    cam = v.camera
    count = int(mask.sum())
    chart = cam.project(mesh.xyz)
    rim = pinned.boundary(mesh.faces,len(chart))
    xyz = mesh.xyz.copy()
    record = {}
    for name in ("hand0","hand1"):
        lines = [line for line,note in study.paths if note["part"]==name]
        if not lines:
            raise ValueError("Missing supported contact")
        field,_,box = study.fields[name]
        d = distance(lines,chart[:,:2])
        free = d<5.
        free[rim] = False
        ids,inv = np.unique(mesh.faces[free[mesh.faces].any(axis=1)],return_inverse=True)
        tri = inv.reshape(-1,3)
        p,z = chart[ids,:2],chart[ids,2]
        points = mesh.xyz[ids]
        pr = face_geometry(points,tri)[0]@cam.R.T
        target = unit(read(field,p[tri].mean(axis=1),v.z.shape,box))
        empty = np.linalg.norm(target,axis=1)<.75
        target[empty] = pr[empty]
        area = projective.coefficients(p,tri,cam)[1]
        gate = 1.-turns.ramp(d[ids],2.5,5.)
        weight = gate[tri].mean(axis=1)
        x,y = np.rint(p).astype(int).T
        measured = (ids<count)&v.valid[y,x]
        support = pinned.area_weighted(tri,area,len(ids))+25.*(1.-gate)**4+24.*measured
        desired = tangents.transfer(pr,target,amount*weight,linear=True)
        job = projective.objective(p,tri,cam,z,z,z,support,desired,length=.003,gain=0.)
        guard = sampled.constrain(job,v.normal[y,x],measured,gain=tilt,weight=weight)
        pair,delta,cell = strips(v,lines,field,box,points,tri)
        wt = weights(pr[pair],delta,method)*gain*cell
        along = traces.constrain(guard,pair,delta,wt)
        move = free[ids]
        if method=="anchored":
            move &= ids>=count
        out,costs = pinned.solve(along,move,passes=4)
        chosen = ids[move]
        if not np.array_equal(xyz[chosen],points[move]):
            raise ValueError("Hand patches overlap")
        xyz[chosen] = cam.unproject(np.column_stack((p[move],out[move]))).astype("f")
        shift = abs(xyz[ids,2]-points[:,2])*1000.
        record[name] = dict(traces=len(lines),pairs=len(pair),used=int((wt>0.).sum()),
                            movementMm=np.percentile(shift[move],[50,95,100]).round(6).tolist(),
                            measuredMm=np.percentile(shift[measured],[50,95,100]).round(6).tolist(),
                            costs=costs)
    if not np.array_equal(xyz[rim],mesh.xyz[rim]) or not outward(cam.project(xyz),mesh.faces).all():
        raise ValueError("The fixed edges or projected triangles changed")
    intended = np.zeros_like(v.z)
    intended[mask] = xyz[:count,2]
    edited = int(np.any(xyz!=mesh.xyz,axis=1).sum())
    return replace(mesh,xyz=xyz),marks,intended,dict(method=method,hands=record,edited=edited)
