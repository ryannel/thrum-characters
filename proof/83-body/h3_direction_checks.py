"""Cross-check the normal actually hit at each measured ray against two crop scales."""
from dataclasses import dataclass

import numpy as np

from h3_edge_detail import read, unit
from h3_edge_audit import prepare, SIZE, face_geometry, raster_camera
from h3_fan_audit import angular_bins, bands


def angles(a,b):
    if (a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or
            not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Check direction samples")
    return np.degrees(np.arccos(np.einsum("ij,ij->i",a,b).clip(-1.,1.)))


def pack(grid, valid, tight, aligned, raw, held):
    """4 means visible but untested. Otherwise pack three angles and a split bit."""
    if (valid.dtype!=bool or grid.shape!=valid.shape or grid.dtype!=np.uint8 or
            (grid>4).any() or (grid[valid]!=4).any() or held.dtype!=bool or
            held.shape!=(int(valid.sum()),) or
            any(t.shape!=held.shape or t.dtype!=np.uint8 or (t>3).any() for t in (tight,aligned,raw))):
        raise ValueError("Check direction comparison domains")
    result = grid.copy()
    result[valid] = 5+tight+4*aligned+16*raw+64*held.astype(np.uint8)
    return result


@dataclass
class Crops:
    code: np.ndarray
    measured: np.ndarray
    regions: dict
    held: np.ndarray
    tight: np.ndarray
    wider: np.ndarray
    raw: np.ndarray
    full: np.ndarray
    severe: np.ndarray

    def inspect(self, actual):
        values = [np.einsum("ij,ij->i",actual,n) for n in (self.tight,self.wider,self.raw,self.full)]
        tight,wide,raw,first = [angular_bins(c) for c in values]
        encoded = pack(self.code,self.measured,tight,wide,raw,self.held)
        angular = np.degrees(np.arccos(np.array(values).clip(-1.,1.)))
        baseline = np.array([angles(self.full,q) for q in (self.wider,self.raw)])
        def record(group):
            sel = group&self.held
            def median(changes):
                return np.round(np.median(changes[:,sel],axis=1),4).tolist() if sel.any() else []
            return dict(count=int(group.sum()),held=int(sel.sum()),median=median(angular),
                        fullMedian=median(baseline),
                        closer=[int(np.sum(sel&(a<b))) for a,b in zip(angular[1:3],baseline)])
        confirmed = np.maximum(tight,wide)
        counts = [int(((first>k)&(confirmed<=k)).sum()) for k in range(3)]
        reports = {k:record(self.severe&group) for k,group in self.regions.items()}
        reports["mouthBox"] = record(self.regions["mouth"])
        return encoded,dict(available=len(first),held=int(self.held.sum()),resolved=counts,
                            confirmed=bands(confirmed),severe=reports)


def samples(study, mesh):
    """Interpolate directions to the original chart. Never shift hit locations.

    Regions are frozen on Variable depth for every method, including the two
    body-only controls. Held requires all non-zero interpolation weights to
    be in the reserved subset of the wider crop's registration.
    """
    v = study.trial.view
    hit,_,_ = v.render(mesh.xyz,mesh.faces)
    seen = (hit>=0)&v.valid
    code = np.zeros_like(v.z,dtype=np.uint8)
    code[(hit>=0)&~v.foreground] = 1
    code[(hit<0)&v.foreground] = 2
    code[(hit>=0)&v.foreground&~v.valid] = 3
    code[seen] = 4
    tags = np.zeros_like(code)
    held = np.zeros_like(seen)
    maps = np.zeros((3,*v.normal.shape),dtype=np.float32)
    y,x = np.nonzero(seen)
    u,w = (x+.5)*SIZE[0]/v.z.shape[1],(y+.5)*SIZE[1]/v.z.shape[0]
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        for i,name in enumerate(study.fields,1):
            t = prepare(study.solver.folder,data,study.plan,name)
            a,b,c,d = t.box
            inside = (u>a)&(u<c)&(w>b)&(w<d)
            p = np.column_stack([x[inside],y[inside]])
            def sample(field, points):
                return read(field,points,v.z.shape,t.box)
            p = p[sample(t.mask.astype("f"),p)>.99999]
            xx,yy = p.T
            if not len(p) or tags[yy,xx].any():
                raise ValueError("Missing or overlapping crop measurements")
            tags[yy,xx] = i
            held[yy,xx] = sample(t.core.astype("f"),p)>.99999
            for dest,n in zip(maps,(study.fields[name][0],t.adjusted,t.wide)):
                dest[yy,xx] = unit(sample(n,p))
    valid = tags>0
    y,x = np.nonzero(valid)
    regions = {name:tags[valid]==i for i,name in enumerate(study.fields,1)}
    regions["mouth"] = regions["head"]&(x>=651)&(x<720)&(y>=287)&(y<297)
    regions["eyes"] = regions["head"]&(y>204)&(y<226)
    f = face_geometry(mesh.xyz,mesh.faces)[0] @ v.camera.R.T
    severe = angles(f[hit[valid]],v.normal[valid])>25.
    if not np.all(np.abs(np.linalg.norm(maps[:,valid],axis=2)-1.)<1.e-4):
        raise ValueError("Unobserved directions in the test")
    return Crops(code,valid,regions,held[valid],*maps[:,valid],v.normal[valid],severe)


def dense(view, cells, field):
    """Check interior planes away from the original sample ties on a second grid."""
    h,w = field.shape[:2]
    H,W = view.z.shape
    if w*H!=h*W:
        raise ValueError("Check validation grid proportions")
    camera = view.camera.resample(w/W)
    yy,xx = np.ogrid[:h,:w]
    ix,iy = [np.floor((a+.5)*W/w-.5).astype(int) for a in (xx,yy)]
    if ix.min()<0 or iy.min()<0 or ix.max()>=W-1 or iy.max()>=H-1:
        raise ValueError("Check validation ray centres")
    mask = np.zeros_like(view.valid)
    mask[cells.y,cells.x] = True
    # Avoid ties on all four sides and on either candidate diagonal.
    a,b = (xx+.5)*W/w-.5-ix,(yy+.5)*W/w-.5-iy
    use = mask[iy,ix]&(a>1/32)&(a<31/32)&(b>1/32)&(b<31/32)
    use &= (np.abs(a-b)>1/32)&(np.abs(a+b-1.)>1/32)
    direction = unit(field[use])
    if not use.any() or (np.linalg.norm(direction,axis=1)<.999).any():
        raise ValueError("Missing dense-grid controls")
    def check(mesh,normals):
        hit,_,_ = raster_camera(camera,camera.project(mesh.xyz),mesh.faces,w,h)
        if (hit[use]<0).any():
            raise ValueError("Missing interior plane")
        err = angles(normals[hit[use]],direction)
        return dict(count=len(err),within=[int((err<=k).sum()) for k in (5,10,25)],
                    mean=round(float(err.mean()),5),median=round(float(np.median(err)),5))
    return check
