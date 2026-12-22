"""Distinguish a tinted floor shadow from skin on the unmeasured foot margins.

Keep all original targets in the score. A separate proposal can flag
small isolated measurements that look like the floor. A removed prediction
still counts as a miss, including in the score for the individual foot.
"""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from PIL import Image

from depth.integration.fringe import incident
import h3_photo_rim as contour


def feet(rgb, mask, valid, ankle, *, threshold=.65):
    """Solve colour affinity in the unsupported strip below the ankles.

    Seed the inside with all measured foreground and the outside with
    explicit background. The photograph has a neutral floor. Learn the
    red-green separation from the seeds and abstain for weak separation.
    """
    if (mask.shape!=valid.shape or mask.dtype!=bool or valid.dtype!=bool or
            rgb.shape!=mask.shape+(3,) or rgb.dtype!=np.uint8 or np.any(valid&~mask)
            or not len(mask)*.5<ankle<len(mask)-1 or not 0<threshold<1):
        raise ValueError("Check ankle line and registered colour")
    under = np.arange(len(mask))[:,None]>=ankle
    air = ~mask & ndimage.binary_dilation(mask,iterations=4)
    warm = rgb[:,:,0].astype(float)-rgb[:,:,1]
    free = mask & ~valid & under
    if not free.any() or not (air&under).any() or not (valid&under).any():
        return mask.copy()
    floor = np.median(warm[air&under])
    skin = np.median(warm[valid&under])
    if skin-floor<12:
        return mask.copy()

    size = int(free.sum())
    ids = np.full(mask.shape,-1,dtype=np.int32)
    ids[free] = np.arange(size)
    # The graph includes fixed seeds on both sides. Large changes of
    # chroma weaken adjacency. A modest intensity term helps at contact.
    pairs = list(incident(np.ones_like(mask),free))
    a,b = [np.concatenate([ids[p[k]] for p in pairs]) for k in (0,1)]
    delta = np.concatenate([rgb[i].astype(float)-rgb[j] for i,j,_,_ in pairs])
    distance = np.concatenate([np.full(len(i[0]),dx**2+dy**2) for i,j,dx,dy in pairs])
    inside = np.concatenate([mask[j] for i,j,_,_ in pairs])
    r,g,b0 = delta.T
    jump = (r-g)**2+(r-b0)**2+.05*np.sum(delta**2,axis=1)
    weights = (1./(1.+jump/36.)+.001)/distance
    fixed = b<0
    i,j = np.r_[a,b[~fixed]],np.r_[b,a[~fixed]]
    w = np.r_[weights,weights[~fixed]]
    prior = .3
    yes = j>=0
    laplace = sparse.diags(np.bincount(i,w,minlength=size)+prior)-sparse.coo_matrix(
        (w[yes],(i[yes],j[yes])),shape=(size,size)).tocsr()
    rhs = np.bincount(a[fixed],weights[fixed]*inside[fixed],minlength=size)
    rhs += prior*np.clip((warm[free]-floor)/(skin-floor),0.,1.)
    keep = mask.copy()
    keep[free] = spsolve(laplace,rhs)>=threshold
    # Only open air can eat into this margin. No new interior holes or
    # floating islands. Keep the old footprint if a measured part detaches.
    exterior = ndimage.binary_propagation(~mask,mask=~keep)
    keep = mask & ~exterior
    groups,_ = ndimage.label(keep,np.ones((3,3),bool))
    owners = np.unique(groups[valid])
    if len(owners)!=1 or owners[0]==0:
        return mask.copy()
    return groups==owners[0]


def floor_islands(rgb, v, ankle):
    """Flag detached measurement clusters, never split a connected patch.

    Require floor-like colour, an upward direction and a position below
    the ankle. A dark contact under a heel can satisfy one of these alone.
    """
    under = np.arange(len(rgb))[:,None]>=ankle
    air = ~v.foreground & ndimage.binary_dilation(v.foreground,iterations=4)
    warm = rgb[:,:,0].astype(float)-rgb[:,:,1]
    result = np.zeros_like(v.valid)
    if not (under & air).any() or not (under & v.valid).any():
        return result
    floor = np.median(warm[air&under])
    skin = np.median(warm[v.valid&under])
    if skin-floor<12:
        return result
    labels,count = ndimage.label(v.valid,np.ones((3,3),bool))
    sizes = np.bincount(labels.ravel())
    largest = sizes[1:].max()
    for k in range(1,count+1):
        if sizes[k] >= .001*largest:
            continue
        piece = labels==k
        if ((piece & ~under).any() or np.median(warm[piece]) >= .5*(floor+skin) or
                np.median(v.normal[piece,1])<=.5):
            continue
        result[piece] = True
    return result


def outline(photo, *, test_floor):
    line = int(np.floor(photo.joints[13:15,1].min()))
    v = photo.view
    suspect = floor_islands(photo.rgb,v,line) if test_floor else np.zeros_like(v.valid)
    domain = feet(photo.rgb,v.foreground,v.valid&~suspect,line)
    if (domain&~v.foreground).any() or (v.valid & ~suspect & ~domain).any():
        raise ValueError("Unexplained change to measured domain")
    return domain


def trace(v,model,folder):
    with Image.open(folder/"image.png") as original:
        colour = np.asarray(original.convert("RGB"))
    return contour.trace(v,model,colour)
