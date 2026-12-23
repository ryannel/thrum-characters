"""Fit visible slopes by the existing finger cuts. Never use a wider comparison."""
from dataclasses import replace
import numpy as np
from scipy.spatial import cKDTree

from h3_bends_fit import SIZE, capture, registered, bends, pinned, outward, crop_camera
from depth.rays import face_geometry
from depth.integration import separation

HANDS = ("hand0","hand1")
MAIN = "sides"
METHODS = {
    "looseseams": separation.Options(),
    "seams": separation.Options(screen=.35,direction=25.,steps=3),
    "longsides": separation.Options(screen=.35,direction=25.,steps=3),
    MAIN: separation.Options(inner=4.,reach=6.,screen=.35,direction=25.,steps=3),
}
WINDOW = max(opt.reach for opt in METHODS.values())


def part(view,mesh,chart,rim,field,box,reach):
    """The two sides of each visible finger overlap and one fixed collar."""
    frame = dict(shape=view.z.shape,camera=view.camera.record())
    sensor = crop_camera(frame,SIZE,box,field.shape[:2])
    ids = np.flatnonzero(rim)
    uv = sensor.project(mesh.xyz[ids])[:,:2]
    near = ((uv>=0)&(uv<field.shape[:2][::-1])).all(1)
    selected = ids[near]
    pairs = selected[separation.twins(chart[selected],np.ones(len(selected),bool))]
    tree = cKDTree(chart[pairs,:2].mean(axis=1))
    a,b = tree.mins-reach-3.,tree.maxes+reach+3.
    band = ((chart[:,:2]>=a)&(chart[:,:2]<=b)).all(axis=1)
    local = np.flatnonzero(band)
    band[local] = tree.query(chart[local,:2])[0]<reach+1.
    slots,inv = np.unique(mesh.faces[band[mesh.faces].any(axis=1)],return_inverse=True)
    in_crop = sensor.project(mesh.xyz[slots])[:,:2]
    return slots,inv.reshape(-1,3),in_crop,pairs


def targets(chart,xyz,cam,field,inside,ids,f,xy,pairs,method):
    centres = xy[f].mean(axis=1)
    target = bends.relief.unit(bends.sample(field,centres).astype(float))
    support = inside[:,:,None].astype(float)
    eligible = bends.sample(support,centres)[:,0]>.5
    used = np.zeros(len(f),bool)
    query = centres.copy()
    if method in (MAIN,"longsides"):
        base = chart[ids,:2][f].mean(axis=1)
        mid = chart[pairs,:2].mean(axis=1)
        pos,group = separation.one_side(base,mid)
        # Aligned sensor windows have one isotropic scale and a constant offset.
        pitch = np.ptp(xy,axis=0)/np.ptp(chart[ids,:2],axis=0)
        if not np.allclose(pitch,pitch[0],rtol=1.e-5):
            raise ValueError("Check registered crop")
        probe = centres+(pos-base)*pitch
        used = group&eligible&(bends.sample(support,probe)[:,0]>.5)
        query[used] = probe[used]
        target[used] = bends.relief.unit(bends.sample(field,query[used]).astype(float))
    if not eligible.all():
        target[~eligible] = face_geometry(xyz,f[~eligible])[0]@cam.R.T
    return target,centres,query,eligible,used


def solve(study,mesh,marks,method=MAIN):
    options = METHODS[method]
    v,mask = study.trial.view,study.contact
    cam = v.camera
    chart = registered(cam,mesh.xyz,mask)
    count = int(mask.sum())
    xyz = mesh.xyz.copy()
    rim = np.zeros(len(xyz),bool)
    rim[pinned.boundary(mesh.faces,len(xyz))] = True
    allowed = ~rim
    touched = np.zeros(len(xyz),bool)
    report = {}
    for name in HANDS:
        field,_,box = study.fields[name]
        suffix = capture.REGIONS[name][0]
        d = study.solver
        sensor,*_,inside = capture.crop_pair(d.folder,d.data,d.window,suffix)
        if tuple(sensor)!=tuple(box):
            raise ValueError("Different colour sensor windows")
        ids,f,xy,pairs = part(v,mesh,chart,rim,field,box,WINDOW)
        if touched[ids].any():
            raise ValueError("Overlapping contact regions")
        touched[ids] = True
        local = chart[ids]
        x,y = np.rint(local[:,:2]).astype(int).T
        measured = (ids<count)&v.valid[y,x]
        target,*_,used = targets(chart,mesh.xyz[ids],cam,field,inside,ids,f,xy,pairs,method)
        active,z = separation.fit(cam,local,f,target,rim[ids],measured,options)
        moved = ids[active]
        allowed[pairs] = True
        xyz[moved] = cam.unproject(np.column_stack([chart[moved,:2],z])).astype("f")
        gap = np.diff(xyz[pairs,2],axis=1).ravel()*1000.
        if not (gap>0.).all():
            raise ValueError("Order reversal after float32 export")
        change = abs(xyz[moved,2]-mesh.xyz[moved,2])*1000.
        report[name] = dict(pairs=len(pairs),oneSided=int(used.sum()),gapMm=np.percentile(gap,[0,50,100]).round(6).tolist(),
                            movementMm=np.percentile(change,[50,95,100]).round(6).tolist(),
                            measuredMm=np.percentile(change[measured[active]],[50,95,100]).round(6).tolist())
    moved = np.any(xyz!=mesh.xyz,axis=1)
    if (not moved.any() or (moved&~allowed).any() or not np.isfinite(xyz).all() or
            not outward(cam.project(xyz).astype("f"),mesh.faces).all()):
        raise ValueError("Unexpected change at an outline or a fixed point")
    heights = np.zeros_like(v.z)
    heights[mask] = xyz[:count,2]
    return (replace(mesh,xyz=xyz),marks,heights,
            dict(method=method,moved=int(moved.sum()),regions=report))
