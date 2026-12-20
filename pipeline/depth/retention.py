"""Preserve native first-hit coverage without suppressing nearby shape detail.

The required hit triangles come from the stored input surface. Restore
their coordinates exactly, then solve for a smooth *correction to the
proposal*. No smoothing operator is applied to the surface or the depth
observations themselves. World units are arbitrary but must be consistent.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from raster import raster


def operator(points,faces,length):
    """Screened biharmonic energy (M + s² L)ᵀ M⁻¹ (M + s² L).

    M is the lumped area, L is cotangent stiffness. Exclude isolated rows
    from the solve. The energy only couples vertices along mesh edges.
    """
    if not np.isfinite(length) or length<=0:
        raise ValueError('Expected positive propagation length')
    n = len(points)
    a,b,c = np.asarray(points,dtype=float)[faces].transpose(1,0,2)
    area2 = np.linalg.norm(np.cross(b-a,c-a),axis=1)
    if not len(area2) or not np.isfinite(area2).all() or (area2<=0).any():
        raise ValueError('Invalid triangle area')
    mass = np.bincount(faces.ravel(),weights=(area2/6.).repeat(3),minlength=n)
    weights = np.stack([np.einsum('ij,ij->i',u-p,v-p)/(2.*area2)
                        for p,u,v in ((a,b,c),(b,c,a),(c,a,b))],axis=1)
    i,j = faces[:,[1,2,0]].ravel(),faces[:,[2,0,1]].ravel()
    e = sparse.csr_matrix((weights.ravel(),(i,j)),shape=(n,n))
    e = e+e.T
    stiffness = sparse.diags(np.asarray(e.sum(axis=1)).ravel())-e
    A = sparse.diags(mass)+length**2*stiffness
    inverse = np.divide(1.,mass,out=np.zeros(n),where=mass>0)
    return (A.T@sparse.diags(inverse)@A).tocsr(),mass>0


def extend(original,proposal,energy,free):
    """Minimise displacement of the proposal subject to exact support locks."""
    result = original.copy()
    if free.any():
        K = energy[free]
        rhs = K[:,~free]@(proposal-original)[~free]
        if not rhs.any():
            result[free] = proposal[free]
            return result
        # The free block is positive definite. Symmetric elimination keeps
        # fill small even for irregular, highly subdivided triangles.
        solve = splu(K[:,free].tocsc(),permc_spec='MMD_AT_PLUS_A',
                     diag_pivot_thresh=0.,options={'SymmetricMode':True})
        correction = solve.solve(rhs)
        if not np.isfinite(correction).all():
            raise ValueError('Invalid solution for boundary constraints')
        result[free] = proposal[free]+correction
    return result


def retain(original,proposal,triangles,views,length,*,store=np.asarray):
    """Require every previous valid hit in every camera after storage.

    The callable views streams a fresh sequence of measurements. Neither
    confidence weights nor depth values change the covered set. The caller
    still checks strain, contacts, inserts and the final delivered asset.
    """
    if (original.shape!=proposal.shape or original.ndim!=2 or original.shape[1]!=3
            or not np.isfinite(original).all() or not np.isfinite(proposal).all()
            or not np.isfinite(length) or length<=0 or not np.array_equal(store(original),original)):
        raise ValueError('Expected stored finite surface and compatible proposal')
    # Preserve exact zero displacements, including attachment to the rest mesh.
    proposed = np.asarray(proposal,float)
    start = np.asarray(original,float)
    output = store(proposed)
    unlocked = np.any(output!=start,axis=1)
    current = {}
    for view in views():
        if view.name in current:
            raise ValueError('Duplicate camera')
        h,_,_ = view.render(start,triangles)
        h[~view.valid] = -1
        current[view.name] = view.camera,h
    if not current:
        raise ValueError('Expected at least one camera')
    history = []
    energy = None
    while True:
        before = unlocked.sum()
        dropped = {}
        for name,(camera,hit) in current.items():
            first = raster(camera.project(output),triangles,*hit.shape[::-1])[0]
            lost = (first<0)&(hit>=0)
            dropped[name] = int(lost.sum())
            if dropped[name]:
                unlocked[triangles[hit[lost]].ravel()] = False
        held = int(before-unlocked.sum())
        history.append(dict(lost=dropped,additionalLocks=held))
        if not any(dropped.values()):
            return output,history
        # A previously covered pixel has its entire supporting triangle
        # restored. Each nonterminal pass must lock at least one new site.
        if held<=0:
            raise ValueError('Storage or camera changed while restoring coverage')
        if energy is None:
            energy,active = operator(start,triangles,length)
            unlocked &= active
        value = extend(start,proposed,energy,unlocked)
        value[~active] = proposed[~active]
        output = store(value)


def interior_target(error,limit,clearance):
    """Minimum shift for an earlier inlier to leave room for small relief.

    Return zero outside the original interval. The ordinary range and relief
    equations still constrain those samples. This is a soft prior on movement,
    never a change to the observation or the comparison tolerance.
    """
    if not np.isfinite((limit,clearance)).all() or not 0<clearance<limit:
        raise ValueError('Expected positive clearance smaller than the depth limit')
    safe = limit-clearance
    return np.where(abs(error)<=limit,np.clip(error,-safe,safe)-error,0.)


def reserve(view,original,vertices,faces,planes,normals,precision,*,occluder=None):
    """Linearised restraint with one fine-relief allowance inside the range band."""
    def rays(v):
        h,b,z = view.render(v,faces)
        if occluder is not None:
            e,_,d = view.render(*occluder)
            h = np.where((e>=0)&(d>z),-1,h)
        return h,b,z

    h0,_,z0 = rays(original)
    h,b,z = rays(vertices)
    limit = precision.absolute
    fine = min(t for _,t in precision.bands)
    error = z0-view.z
    valid = (h>=0)&(h0>=0)&view.valid&(abs(error)<=limit)
    i = h[valid]
    if not len(i):
        return
    uv = b[valid].astype(float)
    bary = np.c_[1.-uv.sum(1),uv]
    distance = z0[valid]-z[valid]
    shift = interior_target(error[valid],limit,fine)
    room = np.maximum(limit-abs(error[valid]),fine)
    incidence = normals[i]@view.camera.R[2]
    inv = 1./np.maximum(abs(incidence),precision.grazing)
    w = view.weight/view.camera.scale**2*(limit*inv/room)**2
    if view.confidence is not None:
        w *= view.confidence[valid]
    index = 3*i[:,None]+np.arange(3)
    J = sparse.csr_matrix((bary.ravel(),index.ravel(),np.arange(len(i)+1)*3),shape=(len(i),planes.shape[0]))
    yield J@planes,distance*incidence+shift*incidence,w


def constraints(vertices,faces,views,maps,precision,*,original,occluder=None,stats=None):
    """Keep directional relief active while reserving movement near the limit."""
    from . import chords,fusion
    from .rays import face_geometry
    n = face_geometry(vertices,faces)[0]
    planes = fusion.plane_rows(maps,faces,n)
    for view in views:
        yield from reserve(view,original,vertices,faces,planes,n,precision,occluder=occluder)
    for view in views:
        row = dict(valid=0,active=0,energy=0.)
        if stats is not None:
            stats[view.name] = row
        yield from chords.rows(view,vertices,faces,maps,precision,occluder=occluder,planes=planes,stats=row)

