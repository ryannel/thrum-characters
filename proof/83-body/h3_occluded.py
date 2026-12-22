"""Refine only the back of a closed prefix using one new exposure.

Use the head ray rasterizer and indexing throughout. Geometric verification
is stricter than a silhouette score. Both empty pixels and the exact first
triangle and depth on every occupied ray are conserved on both grids.
"""
from dataclasses import replace
import numpy as np
from h3_closure import Surface, on_grid, surface, normal_fit, Camera
from h3_intersections import detect
from depth.rays import digest as grid_digest


def witness(model,sensors):
    visible=np.zeros(len(model.xyz),bool)
    report={}
    for name,cam,shape in sensors:
        for scale in (1,2):
            k=f'{name}@{scale}'
            if k in report:
                raise ValueError("Duplicate sensor")
            hit,z=on_grid(cam,model,shape,scale)
            seen=hit>=0
            indices=hit[seen]
            if not len(indices) or not np.isfinite(z[seen]).all():
                raise ValueError("No visible geometry")
            visible[model.faces[np.unique(indices)].ravel()]=1
            report[k]=dict(count=len(indices),empty=int(np.sum(~seen)),
                           first=grid_digest(hit),depth=grid_digest(z[seen]))
    return report,visible


def coasts(model,proposed,sensors,visible,*,passes=12):
    """Reduce only the update where it becomes newly visible. Never erase rays."""
    if not np.array_equal(model.xyz[visible],proposed[visible]):
        raise ValueError('Moved a previously visible vertex')
    if not sensors:
        raise ValueError('Need a lock')
    v,t=model.xyz,model.faces
    if not np.any(~visible) or not np.isfinite(proposed).all():
        raise ValueError("No editable surface")
    coords=proposed.copy()
    log=[]
    # Rasterize the entire model because another body part can occlude
    # the proposed change. Back off locally first.
    graph=None
    for i in range(passes+1):
        affected=np.zeros(len(v),bool)
        changed={}
        for name,cam,shape in sensors:
            for scale in (1,2):
                a,az=on_grid(cam,model,shape,scale)
                b,bz=on_grid(cam,replace(model,xyz=coords),shape,scale)
                bad=(a!=b)|((a>=0)&(az!=bz))
                if not bad.any():
                    continue
                if np.any(b[bad]<0):
                    raise ValueError("A protected ray was removed")
                changed[f'{name}@{scale}']=int(bad.sum())
                affected[t[b[bad]].ravel()]=1
        log.append(changed)
        if not changed:
            if detect(coords,t)[0]:
                raise ValueError("Crossing in the locked change")
            return replace(model,xyz=coords),log
        if graph is None:
            graph=surface.average(t,len(v))
        retreat=affected.astype('f')
        for _ in range(8):
            retreat=np.maximum(retreat,graph@retreat)
        gain=(1.-np.sqrt(retreat))
        if i>=6:
            gain*=.5
        coords=(v+(coords-v)*gain[:,None]).astype('f').astype(float)
    raise ValueError("Cannot preserve all previous views "+str(log[-1]))
