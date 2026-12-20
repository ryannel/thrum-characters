"""Necessary agreement of orthographic silhouettes, independent of all ranges.

Each witness contributes a convex outer bound on its projected foreground.
Eliminate the free depth of a source ray. A contradiction is conclusive only
under the given cameras and complete common framing. A feasible ray need not
belong to any coherent surface, and may pass through a silhouette concavity.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import linprog
from .camera import Camera


def vertices(mask):
    """Integer pixel hull. The extreme centres of each occupied row suffice."""
    if mask.ndim!=2 or mask.dtype!=bool or not mask.any():
        raise ValueError('Expected visible foreground')
    y = np.flatnonzero(mask.any(axis=1))
    left = mask.argmax(1)[y]
    right = mask.shape[1]-1-mask[:,::-1].argmax(1)[y]
    px = np.column_stack((np.r_[left,right],np.r_[y,y])).astype(np.int32)
    return cv2.convexHull(px).reshape(-1,2)


@dataclass(frozen=True)
class Outline:
    name: str
    camera: Camera
    shape: tuple
    pixels: np.ndarray

    @classmethod
    def from_mask(cls,name,camera,mask):
        points = vertices(mask)
        if len(points)<3:
            raise ValueError('Expected a two-dimensional outline')
        return cls(name,camera,mask.shape,points)

    def supports(self,opening=None):
        """Outward unit normals, support values, and corresponding mask pixels.

        Treat contact with a frame side as open towards that side. An optional
        world direction allows a common cut (e.g. unknown continuation downwards).
        Remove every support that would bound either continuation.
        """
        p = self.pixels
        h,w = self.shape
        edge = np.roll(p,-1,axis=0)-p
        normal = edge[:,::-1]*[1.,-1.]
        normal /= np.linalg.norm(normal,axis=1)[:,None]
        test = np.einsum('ij,ij->i',normal,p-p.mean(0))
        normal[test<0] *= -1.
        outward = normal[:,0,None]*self.camera.R[0]-normal[:,1,None]*self.camera.R[1]
        keep = np.ones(len(p),bool)
        for axis,limit in enumerate((w,h)):
            if np.any(p[:,axis]==0):
                keep &= normal[:,axis]>=0.
            if np.any(p[:,axis]==limit-1):
                keep &= normal[:,axis]<=0.
        if opening is not None:
            v = np.asarray(opening,float)
            if v.shape!=(3,) or not np.isfinite(v).all() or not np.linalg.norm(v):
                raise ValueError('Expected a nonzero open direction')
            keep &= outward@v<=0.
        height = np.einsum('ij,ij->i',normal,p-self.camera.offset[:2])/self.camera.scale
        return outward[keep],height[keep],p[keep]


@dataclass(frozen=True)
class Bounds:
    normals: np.ndarray
    heights: np.ndarray
    names: np.ndarray
    contacts: np.ndarray
    padding: np.ndarray

    @classmethod
    def collect(cls,others,*,pixels,opening=None):
        others = list(others)
        if (not others or len({o.name for o in others})!=len(others)
                or pixels<0 or not np.isfinite(pixels)):
            raise ValueError('Expected distinct witnesses and a nonnegative pixel margin')
        items = []
        for o in others:
            m,h,p = o.supports(opening)
            items.append((m,h,np.full(len(m),o.name),p,np.full(len(m),pixels/o.camera.scale)))
        return cls(*(np.concatenate(x) for x in zip(*items,strict=True)))

    def projected(self,source,extra=0.):
        """Project all allowed 3-D points onto one source, by ray elimination.

        In a frame translated to a strict interior point, write each inequality
        as p.x + s*z <= 1, with x in the source image plane. Either s is zero
        or pair opposite signs and interpolate at s=0. Only extreme rows of
        this two-dimensional convex combination can reject an image point.
        """
        if extra<0 or not np.isfinite(extra) or source.name in self.names:
            raise ValueError('Expected nonnegative allowance and independent sources')
        if not len(self.normals):
            return np.empty((0,2)),np.zeros(2)
        b = self.heights+self.padding+extra
        center = np.zeros(3)
        if np.any(b<=0):
            q = linprog([0.,0.,0.,-1.],np.column_stack([self.normals,np.ones(len(b))]),b,
                        bounds=[(None,None)]*3+[(0.,1./source.camera.scale)],method='highs')
            if not q.success or q.x[3]<=0:
                raise ValueError('No common open volume for these silhouettes')
            center = q.x[:3]
        slack = b-self.normals@center
        if not np.all(slack>0):
            raise ValueError('Insufficient numerical clearance')
        r = (self.normals@source.camera.R.T)/slack[:,None]
        front,back = r[r[:,2]>0],r[r[:,2]<0]
        direct = r[r[:,2]==0,:2]
        if len(front) and len(back):
            a,c = front[:,2,None],back[:,2]
            t = a/(a-c)
            points = np.column_stack([((1.-t)*front[:,i,None]+t*back[:,i]).ravel() for i in range(2)])
            direct = np.vstack([direct,points])
        if len(direct)>2:
            from scipy.spatial import ConvexHull,QhullError
            try:
                direct = direct[ConvexHull(direct).vertices]
            except QhullError:
                # A line or point is still a valid set of inequalities.
                pass
        return direct*np.array([1.,-1.])/source.camera.scale,source.camera.project(center)[:2]

    def feasible(self,source,extra=0.):
        planes,center = self.projected(source,extra)
        h,w = source.shape
        x,y = np.arange(w)-center[0],np.arange(h)-center[1]
        lo,hi = np.full(h,-np.inf),np.full(h,np.inf)
        ok = np.ones(h,bool)
        # Round outwards. A ray exactly on a support plane stays eligible.
        for a,b in planes:
            value = 1.+1.e-10-b*y
            if a>0.:
                hi = np.minimum(hi,value/a)
            elif a<0.:
                lo = np.maximum(lo,value/a)
            else:
                ok &= value>=0.
        return ok[:,None]&(x>=lo[:,None])&(x<=hi[:,None])

    def witness(self,source,mask):
        """Maximum required common outward slack, with at most two witnesses.

        For each source vertex minimise the largest linear violation over
        unbounded depth. Either a single depth-independent constraint is tight
        or a rising and falling line meet. A maximum of this convex value on
        the whole source domain is attained at a hull vertex.
        """
        if source.name in self.names or mask.shape!=source.shape:
            raise ValueError('Expected an independent source and aligned mask')
        corners = vertices(mask)
        p = source.camera.unproject(np.column_stack((corners,np.zeros(len(corners)))))
        slope = self.normals@source.camera.R[2]
        values = p@self.normals.T-(self.heights+self.padding)
        candidates = []
        fixed = np.flatnonzero(slope==0.)
        if len(fixed):
            block = values[:,fixed]
            i,j = np.unravel_index(block.argmax(),block.shape)
            candidates.append((float(block[i,j]),int(i),[(fixed[j],1.)]))
        inc,dec = np.flatnonzero(slope>0),np.flatnonzero(slope<0)
        if len(inc) and len(dec):
            a,b = values[:,inc],values[:,dec]
            u,v = slope[inc],slope[dec]
            # At the crossing neither side can exceed the value at zero.
            # This stays tight even with a nearly parallel extra plane.
            peak = np.maximum(a.max(1),b.max(1))[:,None]
            lower = ((peak-b)/v).max(1)
            upper = ((peak-a)/u).min(1)
            for _ in range(64):
                z = .5*(lower+upper)
                down = (a+z[:,None]*u).max(1)>(b+z[:,None]*v).max(1)
                upper[down] = z[down]
                lower[~down] = z[~down]
            i = np.arange(len(corners))
            j = inc[(a+z[:,None]*u).argmax(1)]
            k = dec[(b+z[:,None]*v).argmax(1)]
            w = -slope[k]/(slope[j]-slope[k])
            bound = w*values[i,j]+(1.-w)*values[i,k]
            pick = int(np.argmax(bound))
            candidates.append((float(bound[pick]),pick,[(j[pick],w[pick]),(k[pick],1.-w[pick])]))
        if not candidates:
            return None
        gap,i,terms = max(candidates,key=lambda x:x[0])
        combined = sum(w*self.normals[j] for j,w in terms)
        if abs(combined@source.camera.R[2])>1.e-10:
            raise ArithmeticError('Uncancelled ray depth')
        return dict(pixel=corners[i].tolist(),zero=p[i].tolist(),required=max(0.,gap),
                    simultaneous=max(0.,gap)/(1.+np.linalg.norm(combined)),gap=gap,
                    constraints=[dict(view=str(self.names[j]),contact=self.contacts[j].tolist(),
                        normal=self.normals[j].tolist(),weight=float(w),padding=float(self.padding[j]),
                        support=float(self.heights[j])) for j,w in terms])
