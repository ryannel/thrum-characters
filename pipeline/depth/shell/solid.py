"""Sample a closed solid for a continuous exterior prior with no baked relief."""
import ctypes as ct
import numpy as np
from .field import library
from .surface import exterior,topology,redistribute


def density(v,t,spacing,pad,*,samples=2):
    if spacing<=0 or pad<1 or samples<1 or not np.isfinite(v).all():
        raise ValueError("Invalid solid sampling grid")
    if t.dtype.kind not in 'ui' or t.min()<0 or t.max()>=len(v):
        raise ValueError("Invalid surface indices")
    origin=v.min(0).astype(float)-pad*spacing
    p=np.ascontiguousarray((v-origin)/spacing,'d')
    dims=np.ceil(p.max(0)+pad+1.).astype(int)
    if np.prod(dims.astype(float))>4.e8:
        raise ValueError("Solid grid too large")
    grid=np.zeros(tuple(dims),'f')
    fn=library("solid").solid
    fn.argtypes=[ct.c_void_p,ct.c_void_p]+[ct.c_int]*4+[ct.c_double]*2+[ct.c_void_p]
    fn.restype=ct.c_int
    tri=np.ascontiguousarray(t,'i')
    for sx in (np.arange(samples)+.5)/samples-.5:
        for sy in (np.arange(samples)+.5)/samples-.5:
            missing=fn(p.ctypes.data,tri.ctypes.data,len(t),*dims,sx,sy,grid.ctypes.data)
            if missing:
                raise ValueError(f'Open solid on {missing} sampled rays')
    grid/=samples*samples
    return grid,origin


def fill_hidden(occ,iso,clearance):
    """Fill cavities unreachable at the sampling resolution, before filtering.

    Closing here defines the probe's traversable space, never the outer
    surface. Filling its entire mask would also flatten exposed concavities.
    Only cells in components cut off from the outside get a new value.
    """
    from scipy import ndimage as ndi
    if not isinstance(clearance,int) or clearance<0 or occ.ndim!=3:
        raise ValueError('Invalid cavity clearance')
    mask=occ>iso
    blocked=ndi.binary_closing(mask,iterations=clearance) if clearance else mask
    reachable=~ndi.binary_fill_holes(blocked)
    hidden=~(reachable|blocked|mask)
    result=occ.copy()
    result[hidden]=1.
    return result,int(hidden.sum())


def at_resolution(occ, iso, clearance, band):
    """Retry a penetrated thin wall only at the filter's physical resolution.

    A neck into an internal cavity can be wider than one cell but narrower
    than the smoothing radius. Smoothing may then break through another wall.
    Increasing the test radius can also mark *previously* filled cells as
    blocked, so retain the union of inaccessible cells. Never apply the
    morphological closing itself to the exterior.
    """
    base, _ = fill_hidden(occ, iso, clearance)
    reach = int(np.ceil(band))
    hidden, _ = fill_hidden(occ, iso, reach)
    return np.maximum(base, hidden), reach


def isolated_clearance(occ, iso, radius):
    """Distinguish a connected escape path from a sequence of local fits.

    A sphere can fit at both ends of a passage even though its centre cannot
    travel through the pinched middle. Flood centre space before expanding
    the reachable set. Do not copy the closing onto open concavities. Only
    enclosed components big enough to contain this probe are candidates.
    Keep the first surface along the 26 lattice directions unchanged.
    """
    from itertools import product
    from scipy import ndimage as ndi

    if not isinstance(radius, int) or radius < 1 or occ.ndim != 3:
        raise ValueError("Invalid centre-space radius")
    solid = occ > iso
    blocked = ndi.binary_dilation(solid, iterations=radius)
    trapped = ndi.binary_fill_holes(blocked) & ~blocked
    if not trapped.any():
        return np.zeros_like(solid)
    # Back-project each component only up to the probe radius. The inside of
    # a real hollow body can be visible through a small, straight aperture.
    hidden = ndi.binary_dilation(trapped, iterations=radius) & ~solid
    for direction in product((-1, 0, 1), repeat=3):
        if not any(direction):
            continue
        lead = next(i for i, d in enumerate(direction) if d)
        # Coordinate flips reduce each face, edge or corner case to a
        # forward traversal with steps zero or one in transverse axes.
        order = (lead, *(i for i in range(3) if i != lead))
        flip = tuple(slice(None, None, -1 if d < 0 else 1) for d in direction)
        material = solid[flip].transpose(order)
        keep = hidden[flip].transpose(order)
        before = tuple(slice(0, -1) if direction[i] else slice(None) for i in order[1:])
        after = tuple(slice(1, None) if direction[i] else slice(None) for i in order[1:])
        shadow = np.zeros(material.shape[1:], bool)
        for surface, select in zip(material, keep):
            select &= shadow
            # A ray entering from outside the transverse slice starts clear.
            prior = shadow | surface
            shadow.fill(False)
            shadow[after] = prior[before]
    return hidden


def remesh(v,t,span,*,pitch=.021,sigma=.047,samples=2,iso=.49,clearance=None,genus=None,images=(),carving=None):
    """Suppress high frequency template features before measuring new ones."""
    step=span*pitch
    band=sigma/pitch
    occ,origin=density(v,t,step,int(np.ceil(3*band))+2,samples=samples)
    audit={}
    if carving is not None:
        from .hollow import carve
        candidate,audit=carve(occ,origin,step,v,t,images,span,**carving)
    # A disagreement across views can form a tunnel. Backtrack the new
    # evidence only. Keep the original connectedness and genus checks.
    rejected=[]
    for factor in ([1.,.5,.25,0.] if audit else [0.]):
        trial=occ if not factor else candidate if factor==1. else occ+(candidate-occ)*factor
        hidden=0
        if clearance is not None:
            trial,hidden=fill_hidden(trial,iso,clearance)
        p,f=exterior(iso-trial,origin,step,blur=band,close=0,pairs=3)
        p=redistribute(p,f,passes=4,amount=.42,shrink=.14)
        info=topology(p,f)
        if info['closed'] and (genus is None or info['euler']==2-2*genus):
            break
        rejected.append(dict(factor=factor,topology=info))
    else:
        # The last trial is the original solid with all added carving removed.
        # Only a closed, connected mesh with an unwanted handle may retry.
        # Keep exact results for every mesh that passed at the first radius.
        if (not clearance or genus != 0 or not info['closed'] or info['euler'] >= 2
                or band <= clearance):
            raise ValueError('Unexpected topology at solid conversion '+str(info))
        wider, reach = at_resolution(occ, iso, clearance, band)
        for connected in (False, True):
            if connected:
                # A connected centre path is stricter than locally opening
                # each voxel. Preserve the earlier result whenever it worked.
                unseen = isolated_clearance(occ, iso, reach)
                if not (unseen & (wider <= iso)).any():
                    break
                wider[unseen] = 1.
            added = int(np.count_nonzero(wider > trial))
            if not added:
                continue
            p,f = exterior(iso-wider,origin,step,blur=band,close=0,pairs=3)
            p = redistribute(p,f,passes=4,amount=.42,shrink=.14)
            info = topology(p,f)
            if info['closed'] and info['euler'] == 2:
                break
        if not info['closed'] or info['euler'] != 2:
            raise ValueError('Unexpected topology at solid conversion '+str(info))
        info["cavityRetry"] = dict(initialMm=clearance*step, filterMm=band*step,
                                   addedVoxels=added, rejected=rejected[-1]["topology"])
        if connected:
            info["cavityRetry"]["centreConnectivity"] = True
        hidden += added
        clearance = reach
    if clearance is not None:
        info.update(hiddenVoxels=hidden,clearanceMm=clearance*step)
    if audit:
        info["carving"]=dict(audit,acceptedFraction=factor,rejected=rejected,
                             acceptedVolumeMm3=audit["volumeMm3"]*factor)
    return p,f,info

