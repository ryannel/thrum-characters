"""Fit a depth adjustment to every incident plane outside the five detail windows."""
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from h3 import SIZE
from h3_range_balance import registration_bias
from depth.integration import fan, pinned, projective


def free_area(shape, visible, measured, boxes):
    """Leave a four-sample buffer around unsupported rays and each whole window."""
    h,w = shape
    if (visible.shape!=shape or measured.shape!=shape or visible.dtype!=bool or
            measured.dtype!=bool or w*SIZE[1]!=h*SIZE[0]):
        raise ValueError("Check measurement domains")
    inside = visible&measured
    y,x = np.ogrid[:h,:w]
    u,v = (x+.5)*SIZE[0]/w,(y+.5)*SIZE[1]/h
    for a,b,c,d in boxes:
        if not (0<=a<c<=SIZE[0] and 0<=b<d<=SIZE[1]):
            raise ValueError("Invalid local detail window")
        inside &= ~((u>=a)&(u<=c)&(v>=b)&(v<=d))
    full = ndimage.minimum_filter(visible&measured,size=9,mode="constant")
    return full&(ndimage.distance_transform_edt(inside)>4.)


def registered(camera, xyz, visible):
    """The first vertex block is the original chart in row-major order."""
    y,x = np.nonzero(visible)
    chart = camera.project(xyz)
    if (not len(x) or len(chart)<len(x) or not np.isfinite(chart).all() or
            np.max(np.abs(chart[:len(x),:2]-np.column_stack([x,y])))>.001):
        raise ValueError("Different camera or chart order")
    return chart


def select(view, mesh, mask, boxes):
    """Allow only existing interior vertices with mutually close directions."""
    chart = registered(view.camera,mesh.xyz,mask)
    count = int(mask.sum())
    region = free_area(view.z.shape,mask,view.valid,boxes)
    active = np.zeros(len(chart),bool)
    active[:count] = region[mask]
    touching = mesh.faces[active[mesh.faces].any(axis=1)]
    if not len(touching) or touching.max()>=count:
        raise ValueError("No simple interior or overlapping local corrections")
    normals = view.normal[mask][touching].astype(float)
    normals /= np.maximum(1.e-10,np.linalg.norm(normals,axis=2,keepdims=True))
    cos = np.einsum("ijk,ijk->ij",normals,np.roll(normals,1,axis=1))
    # Do not let a large jump cross a crease, such as the two sides of an armpit.
    active[touching[cos.min(axis=1)<np.cos(np.deg2rad(6.))].ravel()] = False
    return chart,active


def anchor(view, mean, mode):
    """Treat the original and the mean of four as correlated estimates.

    Pool their difference over a decoder cycle. Each free point has a
    complete 8 x 8 neighbourhood in all four centred placements. High
    phase variance reduces the influence of a single depth reading.
    """
    if mode=="average":
        return mean.astype(float)
    step = 1./view.camera.scale
    delta = registration_bias(view.z,mean,view.valid)
    if mode=="corners":
        reach = .9*step
    elif mode=="cycle":
        square = (view.z.astype(float)-mean)**2
        second = registration_bias(square,np.zeros_like(square),view.valid)
        variance = np.maximum(0.,second-delta**2)
        reach = .65*step*(1.+variance/(step*step))
    else:
        raise ValueError("Unknown range rule")
    return mean+.9*step*np.tanh(delta/reach)


@dataclass
class Fit:
    mesh: object
    support: np.ndarray
    mask: np.ndarray
    chart: np.ndarray
    active: np.ndarray
    view: object
    mean: np.ndarray

    def solve(self,mode):
        cam = self.view.camera
        target = anchor(self.view,self.mean,mode)
        faces = self.mesh.faces
        local = faces[self.active[faces].any(axis=1)]
        ids,inverse = np.unique(local,return_inverse=True)
        tri = inverse.reshape(-1,3)
        xy = self.chart[ids,:2]
        original = self.chart[ids,2]
        x,y = np.rint(xy).astype(int).T
        if not self.view.valid[y,x].all():
            raise ValueError("Missing range near an adjustable vertex")
        normal = self.view.normal[y,x].astype(float)
        mean_direction = normal[tri].sum(axis=1)
        tilt = (xy-cam.center)*cam.inverse_distance/cam.scale
        projected = normal[:,2]-tilt[:,0]*normal[:,0]+tilt[:,1]*normal[:,1]
        confidence = .1+.9*np.clip(projected,0.,1.)
        planes = projective.objective(xy,tri,cam,original,target[y,x],self.view.z[y,x],
                                       confidence,mean_direction,length=.0026,gain=0.)
        free = self.active[ids]
        z,trace = pinned.solve(fan.constrain(planes,normal),free,passes=6)
        xyz = self.mesh.xyz.copy()
        xyz[ids[free]] = cam.unproject(np.column_stack([xy[free],z[free]])).astype("f")
        changed = np.any(self.mesh.xyz!=xyz,axis=1)
        if (changed&~self.active).any():
            raise ValueError("Changes outside the permitted area")
        delta = np.abs(z[free]-original[free])*1000
        record = dict(mode=mode,active=int(free.sum()),changed=int(changed.sum()),costs=trace,
                      moveMm=np.percentile(delta,[50,95,100]).round(6).tolist())
        result = replace(self.mesh,xyz=xyz)
        values = np.zeros_like(self.view.z)
        values[self.mask] = xyz[:int(self.mask.sum()),2]
        return result,self.support,values,record
