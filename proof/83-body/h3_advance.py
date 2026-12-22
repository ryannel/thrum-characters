"""Move the unrevealed part of a solid while retaining an exact hollow."""
from dataclasses import replace
import numpy as np
from h3_closure import on_grid, surface
from h3_transverse import detect


def free_patch(faces,fixed):
    t=faces[~fixed[faces].all(axis=1)]
    ids,remap=np.unique(t,return_inverse=True)
    return ids,remap.reshape(t.shape).astype('i')


def feather(mesh,shift,bad,scale):
    """Reduce neighbouring shifts over physical distance on the moving sheet."""
    from scipy.sparse.csgraph import dijkstra
    active=np.any(shift!=0.,axis=1)
    if not (active&bad).any():
        raise ValueError('Contact without a moving surface')
    local,t=free_patch(mesh.faces,~active)
    graph=surface.graph(t,len(local)).astype(float).tocsr()
    p=mesh.xyz[local]
    i,j=graph.nonzero()
    graph.data[:]=np.linalg.norm(p[i]-p[j],axis=1)
    start=np.flatnonzero((bad&active)[local])
    d=dijkstra(graph,directed=False,indices=start,min_only=True,limit=scale)
    f=np.minimum(d/scale,1.)
    result=np.ones(len(active))
    result[local]=f*f*(3.-2.*f)
    return result


def retreat(mesh,proposed,sensors,visible,*,passes=14,scale=0.):
    """Test crossings and protected rays on the *same* rounded update.

    Backing away from an intersection may enter an earlier camera. Reducing
    the update to preserve a camera may make two surfaces intersect again.
    """
    if not sensors or np.any(mesh.xyz[visible]!=proposed[visible]):
        raise ValueError('Require a fixed patch and at least one earlier camera')
    proof=[]
    for name,camera,shape in sensors:
        for k in (1,2):
            proof.append((name,camera,shape,k,*on_grid(camera,mesh,shape,k)))
    g=None if scale else surface.average(mesh.faces,len(mesh.xyz))
    log=[]
    gain=np.ones(len(mesh.xyz))
    shift=proposed-mesh.xyz
    for iteration in range(passes):
        trial=replace(mesh,xyz=(mesh.xyz+gain[:,None]*shift).astype('f').astype(float))
        bad=np.zeros(len(mesh.xyz),bool)
        flags={}
        for name,camera,shape,k,base,depth in proof:
            hit,z=on_grid(camera,trial,shape,k)
            changed=(hit!=base)|((hit>=0)&(z!=depth))
            if not changed.any():continue
            if np.any(hit[changed]<0):
                raise ValueError('A protected ray was removed')
            flags[f'{name}@{k}']=int(changed.sum())
            bad[mesh.faces[hit[changed]].ravel()]=1
        count,marked=detect(trial.xyz,trial.faces)
        if count:
            flags['crossing']=count
            bad[mesh.faces[marked].ravel()]=1
        log.append(flags)
        if not flags:
            return trial,log
        if scale:
            gain=np.minimum(gain,feather(mesh,shift,bad,scale))
        else:
            near=bad.astype('f')
            for _ in range(10):
                near=np.maximum(near,g@near)
            gain*=1.-np.sqrt(near)
        if iteration>7:
            gain*=.5
    raise ValueError('Unresolved intersections or changed rays '+str(log))
