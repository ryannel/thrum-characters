"""Find the floor contact at native colour and tight-normal resolution.

The direction of the floor distinguishes tinted shadow from skin. Use it
only at a connected exterior and only below a reliable ankle. The same
direction can describe the top of a foot. Preserve the interior and all
original scores. The measured warm/cool contrast is specific to this photo.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

import h3_photo_rim as contour
from raster import sample


def warmth(pixels):
    rgb = pixels.astype(float)
    return rgb[...,0]-.6*rgb[...,1]-.4*rgb[...,2]


@dataclass
class Contact:
    """One local direction field registered in the same colour exposure."""
    photo: np.ndarray
    shape: tuple
    normal: np.ndarray
    box: tuple
    axis: np.ndarray
    air: float
    skin: float
    ankle: int

    def samples(self, points):
        uv = (points+.5)*(np.array(self.photo.shape[:2][::-1])/self.shape[::-1])
        a,b,c,d = self.box
        xy = (uv-[a,b])*(np.array(self.normal.shape[:2][::-1])/[c-a,d-b])-.5
        col = sample(self.photo,uv-.5)
        return warmth(col),sample(self.normal,xy)

    def signed(self, points):
        tone,n = self.samples(points)
        colour = ((tone-self.air)/(self.skin-self.air)).clip(0,1)
        return .65-n@self.axis+.5*(colour-.60)

    def contains(self, ij):
        a,b,c,d = self.box
        x,y = ij.T
        u,v = ((ij+.5)*(np.array(self.photo.shape[:2][::-1])/self.shape[::-1])).T
        return (y>self.ankle)&(u>a+6)&(u<c-6)&(v>b+6)&(v<d-6)


def classify(original, trimmed, photo, ankle, fields):
    """Distinguish contact from open air within one cell of the floor test.

    The direction-only proposal is an exterior flood at 18 degrees from
    the inferred floor. Bound the further edit to its immediate neighbours
    and never add support outside the proposed colour mask.
    """
    if (original.shape!=trimmed.shape or original.dtype!=bool or trimmed.dtype!=bool
            or (trimmed&~original).any() or photo.ndim!=3 or photo.shape[2]!=3
            or photo.dtype!=np.uint8 or not len(original)*.5<ankle<len(original)-1):
        raise ValueError("Check floor masks, colour and feet")
    result = original.copy()
    sensors = []
    scale = np.array(original.shape[::-1])/photo.shape[:2][::-1]
    for part in ("foot0","foot1"):
        n,_,box = fields[part]
        a,b,c,d = box
        if not (0<=a<c<=photo.shape[1] and 0<=b<d<=photo.shape[0] and b<ankle/scale[1]<d
                and n.ndim==3 and n.shape[2]==3 and np.isfinite(n).all()):
            raise ValueError("Unregistered tight foot window")
        x0,y0,x1,y1 = np.ceil(np.tile(scale,2)*box-.5).astype(int)
        y,x = np.mgrid[max(y0,ankle-3):y1,x0:x1]
        q = np.dstack((x,y))
        sensor = Contact(photo,original.shape,n,box,None,0.,0.,ankle)
        chroma,normal = sensor.samples(q)
        mask,guide = original[y,x],trimmed[y,x]
        surround = ~mask & ndimage.binary_dilation(mask,iterations=20)
        likely = surround & (normal[...,1]>.6)
        if likely.sum()<128:
            continue
        axis = np.median(normal[likely],axis=0)
        axis /= np.linalg.norm(axis)
        cos = normal@axis
        inside = mask & ~ndimage.binary_erosion(mask,iterations=7) & (cos<.5)
        outside = surround & ndimage.binary_dilation(mask,iterations=3) & (cos>.94)
        if min(inside.sum(),outside.sum())<64 or np.median(cos[surround])<.95:
            continue
        skin,air = (float(np.median(chroma[i])) for i in (inside,outside))
        if skin-air<12:
            continue
        sensor = replace(sensor,axis=axis,air=air,skin=skin)
        signed = sensor.signed(q)
        area = np.ones((3,3),bool)
        margin = ~ndimage.binary_erosion(guide,area)
        outer = ~ndimage.binary_dilation(guide,area)
        # Keep the transition connected to air. Exclude an interior dark
        # spot even if its predicted normal happens to point upward.
        open_to_air = ndimage.binary_propagation(~mask,mask=~mask|outer|(margin&(signed<=0)))
        result[y,x] &= ~(open_to_air & (y>ankle))
        sensors.append(sensor)
    groups,_ = ndimage.label(result,np.ones((3,3),bool))
    main = np.argmax(np.bincount(groups.ravel())[1:])+1
    if np.any((result & (groups!=main))[:ankle]):
        raise ValueError("Contact would detach a limb")
    return groups==main,sensors


def positions(view, mesh, sensors):
    """Refine the crossing on each affected half-edge. Keep the centre heights."""
    mask = view.foreground
    k = int(mask.sum())
    length = int((mask[:,:-1]!=mask[:,1:]).sum()+(mask[:-1]!=mask[1:]).sum())
    rim = slice(k,k+length)
    q = view.camera.project(mesh.xyz[:rim.stop])
    xy = q[rim,:2]
    # The existing trace moved vertices strictly inside their axial edges.
    moving = np.abs(xy-np.rint(xy))>.001
    if not (moving.sum(axis=1)==1).all():
        raise ValueError("Expected one fractional coordinate per boundary crossing")
    lo = np.floor(np.where(moving,xy,np.rint(xy))).astype(int)
    a,b = lo.T
    step = moving.astype(int)*np.where(mask[b,a],1,-1)[:,None]
    inside = lo+np.where(step<0,1,0)
    x,y = inside.T
    u,v = (inside+step).T
    if not mask[y,x].all() or mask[v,u].any():
        raise ValueError("Missing supported edge")
    update = np.zeros(length,bool)
    required = 0
    for sensor in sensors:
        labels = np.flatnonzero(sensor.contains(inside))
        if not len(labels):
            continue
        if update[labels].any():
            raise ValueError("Overlapping contact hypotheses")
        steps = np.linspace(0,1,25)
        samples = inside[labels,None,:]+step[labels,None,:]*steps[None,:,None]
        values = sensor.signed(samples)
        crosses = (values[:,:-1]>=0)&(values[:,1:]<0.)
        best = np.where(crosses,np.abs(steps[:-1]+.5/24-.5),np.inf).argmin(axis=1)
        first,last = values[np.arange(len(labels)),best],values[np.arange(len(labels)),best+1]
        fraction = (best+first/np.maximum(first-last,1.e-6))/24
        found = crosses.any(axis=1)
        required += len(labels)
        ix = labels[found]
        update[ix] = True
        xy[ix] = inside[ix]+step[ix]*np.clip(fraction[found,None],.08,.92)
    if not update.any():
        return mesh,dict(total=required,changed=0)
    z = np.zeros_like(view.z,dtype=float)
    z[mask] = q[:k,2]
    q[:k,:2] = np.rint(q[:k,:2])
    q[:,2] *= view.camera.scale
    gradients = contour.owner_gradients(view,z,inside)
    faces = mesh.faces[((mesh.faces>=k)&(mesh.faces<rim.stop)).any(axis=1)]
    heights = contour.solve_heights(q,faces,k,gradients)/view.camera.scale
    xyz = mesh.xyz.copy()
    xyz[k+np.flatnonzero(update)] = view.camera.unproject(
        np.column_stack((xy[update],heights[update]))).astype("f")
    return replace(mesh,xyz=xyz),dict(total=required,changed=int(update.sum()))
