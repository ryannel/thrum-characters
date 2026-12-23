"""Use a second sampling grid to diagnose apparent gains on the face.

These are isolated experiments on a temporary excerpt. None replaces the
selected surface or supplies colour or geometry to a later stage.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from h3_front_limits import current, HERE, read, front, atomic, encode, SIZE, Surface
from h3_edge_detail import region, read as sample, split, unit
from h3_front_observe import angle
from h3_tangent_audit import (prepare, crop_camera, raster_camera, changes, excess,
                              face_geometry)
from h3_web_audit import wider
from depth.integration import pinned, lines, projective, dihedral, ray_height, tangents

FILE = "front-sampling.json"


def patch(study):
    """Retain a collar so none of the tested chords reaches a cut."""
    frame = study.view
    mesh = study.mesh
    body = frame.camera
    ref = dict(shape=frame.z.shape,camera=body.record())
    tight,_,box = study.fields["head"]
    camera = crop_camera(ref,SIZE,box,tight.shape[:2])
    h,w = tight.shape[:2]
    xy = camera.project(mesh.xyz)[:,:2]
    inside = ((xy[:,0]>-20)&(xy[:,0]<w+20)&(xy[:,1]>-20)&(xy[:,1]<h+20))
    ids,inv = np.unique(mesh.faces[inside[mesh.faces].any(axis=1)],return_inverse=True)
    excerpt = Surface(mesh.xyz[ids],inv.reshape(-1,3),mesh.prior[ids])
    primary = ids<int(study.mask.sum())
    points = study.chart[ids,:2]
    x,y = np.rint(points).astype(int).T
    rim = pinned.boundary(mesh.faces,len(mesh.xyz))
    distance = cKDTree(study.chart[rim,:2]).query(points)[0]
    portion = region("head",box,frame.z.shape,points,distance)
    gate = lines.confidence(tight,np.linalg.norm(tight,axis=2)>.8)
    def mix(q):
        a = unit(sample(tight,q,frame.z.shape,box))
        b = unit(sample(study.solver.data["normal1536"],q,frame.z.shape))
        return unit(.8*a+.2*b)
    return SimpleNamespace(mesh=excerpt,chart=study.chart[ids],body=body,camera=camera,box=box,
                           support=study.support[ids],primary=primary,measured=primary&frame.valid[y,x],
                           tight=tight,gate=gate,mix=mix,distance=distance,portion=portion,
                           confidence=sample(gate,points,frame.z.shape,box),row=xy[ids,1])


def pairs(hit,moving,step):
    """Pairs at a fixed projected spacing with at least one moving face."""
    if (hit.ndim!=2 or hit.dtype.kind!="i" or np.any(hit < -1) or np.any(hit>=len(moving))
            or moving.dtype!=bool or moving.ndim!=1 or not 1<=step<min(hit.shape)):
        raise ValueError("Check visible triangle indices and spacing")
    rows = []
    for field in (hit,hit.T):
        a,b = field[:-step],field[step:]
        inside = (a>=0)&(b>=0)&(a!=b)
        a,b = a[inside],b[inside]
        keep = moving[a]|moving[b]
        rows.append(np.column_stack((a[keep],b[keep])))
    return np.vstack(rows)


def between(p,scale):
    """Fit signed normal differences across two native pitches."""
    free = (p.portion>.99)&(p.confidence>.01)&(p.row<.645*len(p.tight))&~p.primary
    camera = p.camera if scale==1 else p.camera.resample(scale)
    mesh = p.mesh
    hit = raster_camera(camera,camera.project(mesh.xyz),mesh.faces,
                        *(scale*k for k in p.tight.shape[1::-1]))[0]
    use = free[mesh.faces].any(axis=1)
    links = pairs(hit,use,scale*2)
    use[links] = True
    links = np.searchsorted(np.flatnonzero(use),links)
    ids,inv = np.unique(mesh.faces[use],return_inverse=True)
    tri = inv.reshape(-1,3)
    xy,z = p.chart[ids,:2],p.chart[ids,2]
    target = p.mix(xy[tri].mean(axis=1))
    planes = face_geometry(mesh.xyz[ids],tri)[0]@p.body.R.T
    weights = np.sqrt(p.portion[ids]*p.confidence[ids])[tri].mean(axis=1)
    weights *= np.clip((40.-angle(planes,target))/20.,0.,1.)
    # Keep the direction prior at the incoming surface. Only the difference
    # term can introduce a new turn.
    prior = tangents.transfer(planes,target,np.zeros(len(weights)),linear=True)
    area = projective.coefficients(xy,tri,p.body)[1]
    strength = pinned.area_weighted(tri,area,len(ids))
    job = projective.objective(xy,tri,p.body,z,z,z,strength,prior,length=.00075,gain=0.)
    job.motion *= .01
    objective = SimpleNamespace(camera=p.body,start=job.start,evaluate=job.evaluate,
                                faces=tri,matrix=job.matrix,target=target)
    gain = weights[links].min(axis=1)
    mismatch = np.linalg.norm(np.diff((planes-target)[links],axis=1)[:,0],axis=1)
    gain *= np.minimum(1.,np.deg2rad(4.)/np.maximum(mismatch,1.e-6))
    # A two-times grid has four times the samples per unit area.
    task = dihedral.Changes(objective,links,.6*gain/scale**2)
    active = free[ids]
    out,_ = pinned.solve(task,active,passes=2)
    xyz = mesh.xyz.copy()
    xyz[ids[active]] = p.body.unproject(np.column_stack((xy[active],out[active]))).astype("f")
    return replace(mesh,xyz=xyz)


def more_vertices(p):
    """Use one connectivity for flat, geometric and measured midpoint tests."""
    chart = p.chart.copy()
    xy = chart[:,:2]
    tri = p.mesh.faces
    target = p.mix(xy)
    clay = p.mesh.axes()@p.body.R.T
    free = ((p.portion>.99)&(p.confidence>.9)&(p.row<640)&(p.distance>5.)
            &~p.measured&(angle(target,clay)<28.))
    jump = np.linalg.norm(np.diff(target[tri[:,[0,1,2,0]]],axis=1),axis=2)
    steep = np.zeros_like(free)
    steep[tri[np.degrees(jump.max(axis=1))>2.]] = True
    free &= steep
    chart[:,2] = projective.coordinates(p.body,chart[:,2])
    expanded,faces = split(chart,tri,free)
    n = len(chart)
    a,b = tri.ravel(),np.roll(tri,-1,axis=1).ravel()
    take = free[a]|free[b]
    keys = np.unique(np.minimum(a,b)[take]*n+np.maximum(a,b)[take])
    lo,hi = keys//n,keys%n
    mid = expanded[n:]
    if not np.array_equal(mid,.5*(chart[lo]+chart[hi])):
        raise ValueError("A new sample was attributed to the wrong edge")
    mid[:,2] /= p.body.scale+p.body.inverse_distance*mid[:,2]
    for label,field in (("flat",None),("interpolated",clay),("directions",target)):
        points = mid.copy()
        if field is not None:
            c = (xy-p.body.center)*p.body.inverse_distance/p.body.scale
            den = field[:,2]+np.einsum("ni,ni->n",field[:,:2]*[-1.,1.],c)
            slopes = field[:,:2]*[-1.,1.]/np.maximum(.05,den[:,None])
            # Halfway along a cubic Hermite segment, the tangent contribution
            # is one eighth of the difference of the endpoint derivatives.
            shift = np.einsum("ni,ni->n",slopes[lo]-slopes[hi],xy[hi]-xy[lo])*.125/p.body.scale
            shift = .7*12.e-6*np.tanh(shift/12.e-6)
            shift[np.minimum(den[lo],den[hi])<.28] = 0.
            points[:,2] = ray_height.decode(p.body,ray_height.encode(p.body,points[:,2])+shift)
        xyz = np.vstack((p.mesh.xyz,p.body.unproject(points).astype("f")))
        yield label,Surface(xyz,faces,np.r_[p.mesh.prior,np.zeros(len(mid))])

def audit(study):
    p = patch(study)
    # The validation arrays live on this side of the interface. Neither
    # adjustment function receives a wider prediction.
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        test = prepare(study.solver.folder,data,study.plan,"head")
        verify = wider(SimpleNamespace(trial=SimpleNamespace(view=study.view),plan=study.plan,
                                      fields=study.fields),"head",data,test)
    edge = test.inner&(p.gate>.001)&(p.gate<.999)
    nose = np.zeros_like(edge)
    nose[540:581,323:464] = True
    n = len(p.mesh.xyz)
    def candidates():
        yield "before",p.mesh
        yield "centres",between(p,1)
        yield "denser",between(p,2)
        yield from more_vertices(p)
    result = {}
    with tempfile.TemporaryDirectory(dir=front.DEST) as directory:
        path = Path(directory)/"patch.glb"
        for name,candidate in candidates():
            candidate.export(path,np.r_[p.support,np.zeros(len(candidate.xyz)-n)])
            mesh,flags = Surface.reload(path)
            if (not np.array_equal(flags[:n],p.support) or flags[n:].any() or
                    not np.array_equal(p.mesh.xyz[p.primary],mesh.xyz[:n][p.primary])):
                raise ValueError("A primary vertex or support mark changed")
            hit = raster_camera(p.camera,p.camera.project(mesh.xyz),mesh.faces,*test.mask.shape[::-1])[0]
            normals = face_geometry(mesh.xyz,mesh.faces)[0]@p.body.R.T
            pred = np.where((hit>=0)[...,None],normals[hit],0.)
            close = changes(p.tight,test.adjusted,pred,test.inner)
            record = dict(close=close,second=verify(mesh),added=len(mesh.xyz)-n,
                          edited=int(np.any(mesh.xyz[:n]!=p.mesh.xyz,axis=1).sum()),
                          transition=excess(p.tight,test.adjusted,pred,edge),
                          nose=excess(p.tight,test.adjusted,pred,nose))
            if name=="before":
                # Check that extracting the local geometry did not affect
                # any point or chord used on the two sampling grids.
                hit = raster_camera(p.camera,p.camera.project(study.mesh.xyz),study.mesh.faces,
                                    *test.mask.shape[::-1])[0]
                actual = face_geometry(study.mesh.xyz,study.mesh.faces)[0]@p.body.R.T
                control = np.where((hit>=0)[...,None],actual[hit],0.)
                if (close!=changes(p.tight,test.adjusted,control,test.inner) or
                        record["second"]!=verify(study.mesh)):
                    raise ValueError("The excerpt changed an audit ray")
            result[name] = record
            print(name,close["repeated"]["within2"],record["second"]["repeated"]["within2"],
                  record["added"],flush=True)
    return dict(study.receipt,methods=result,box=list(p.box),grid=list(p.tight.shape[:2]))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = audit(current("scalp"))
    if args.check:
        if measured!=read(HERE/FILE):
            raise ValueError("Different subdivision controls")
    else:
        atomic(front.DEST/FILE,encode(measured))
