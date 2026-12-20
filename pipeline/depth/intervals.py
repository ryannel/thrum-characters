"""Ask whether any single point along a ray projects inside all witnesses."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import ctypes
import cv2
import numpy as np
from native_build import shared_object
from .camera import Camera
from .peers import change_of_frame


@lru_cache(maxsize=1)
def _load():
    path = Path(__file__).with_suffix('.cpp')
    library = shared_object(path,path.parents[2]/'.cache/libdepthintervals.so',
                             ['-std=c++17','-O3','-shared','-fPIC'],stdlib=True)
    fn = ctypes.CDLL(str(library)).intersect_cells
    fn.argtypes = [ctypes.c_int]*4+[ctypes.c_void_p]*7
    fn.restype = None
    return fn


@dataclass(frozen=True)
class Cells:
    camera: Camera
    table: np.ndarray

    def __post_init__(self):
        if (self.table.dtype!=np.int32 or not self.table.flags.c_contiguous
                or self.table.ndim!=2 or min(self.table.shape)<2 or self.table.size>=2**31):
            raise ValueError('Expected an int32 summed area table')
        self.table.setflags(write=False)

    @classmethod
    def from_mask(cls,camera,mask,*,pixels=0.,margin=0.):
        """Keep original cells, optionally enlarge by a world and/or pixel margin.

        When adding clearance, include the half diagonal of a target cell so
        a rejected continuous point also lies outside the specified radius
        from every original foreground centre. No dilation at zero margin.
        """
        if mask.ndim!=2 or mask.dtype!=bool or not mask.any():
            raise ValueError('Expected nonempty foreground')
        radius = pixels+margin*camera.scale
        if not np.isfinite(radius) or margin<0 or pixels<0:
            raise ValueError('Expected nonnegative margins')
        if radius>0.:
            radius += np.sqrt(.5)
            pad = int(np.ceil(radius))+1
            if (mask.shape[0]+2*pad+1)*(mask.shape[1]+2*pad+1)>=2**31:
                raise ValueError('Image too large for int32 counts')
            im = (~np.pad(mask,pad)).astype('uint8')
            distance = cv2.distanceTransform(im,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            mask = distance<=np.nextafter(np.float32(radius),np.float32(np.inf))
            camera = Camera(camera.R,camera.scale,camera.offset+[pad,pad,0.])
        return cls(camera,cv2.integral(mask.astype('uint8'),sdepth=cv2.CV_32S))

    def contains(self,p):
        """Direct check of the returned witness points on the same cells."""
        y,x = np.floor(self.camera.project(p)[:,:2]+.5).T[::-1].astype(np.int64)
        T = self.table
        test = (x>=0)&(y>=0)&(x<T.shape[1]-1)&(y<T.shape[0]-1)
        u,v = x[test],y[test]
        test[test] = (T[v+1,u+1]-T[v+1,u])>(T[v,u+1]-T[v,u])
        return test


def locate(camera,pixels,witnesses,limits=None,*,levels=32,budget=4096):
    """Return state in {-1 uncertain, 0 impossible, 1 witness} and camera depth.

    With no limits the entire real line is searched. A nonparallel camera
    clips it to a finite interval. Optional (n,2) limits must use the source
    camera's range convention. Near pixel ties and unfinished searches are
    never interpreted as contradictions.
    """
    pts = np.ascontiguousarray(pixels,dtype=np.float64)
    group = tuple(witnesses)
    if (pts.ndim!=2 or pts.shape[1]!=2 or not np.isfinite(pts).all() or len(pts)>=2**29
            or not group or len(group)>=2**26 or not all(isinstance(q,Cells) for q in group)
            or not isinstance(levels,int) or not 0<=levels<=52
            or not isinstance(budget,int) or not 1<=budget<2**30):
        raise ValueError('Expected finite image points, witnesses and valid search limits')
    if limits is not None:
        limits = np.ascontiguousarray(limits,dtype=np.float64)
        if (limits.shape!=pts.shape or not np.isfinite(limits).all()
                or (limits[:,0]>limits[:,1]).any()):
            raise ValueError('Expected an ordered depth interval for each ray')
    transforms = [change_of_frame(camera,q.camera) for q in group]
    coeff = np.ascontiguousarray([np.vstack([M[:,:2],off[:2]]) for M,off in transforms],np.float64)
    if not np.isfinite(coeff).all():
        raise ValueError('Invalid projection')
    if limits is None and not np.max(abs(coeff[:,2,:]))>0:
        raise ValueError('At least one camera must supply parallax')
    shapes = np.array([q.table.shape[::-1] for q in group],np.int32)-1
    pointers = np.array([q.table.ctypes.data for q in group],dtype=np.uintp)
    state = np.full(len(pts),-1,dtype=np.int8)
    z = np.full(len(pts),np.nan)
    _load()(len(pts),len(group),levels,budget,pts.ctypes.data,
            limits.ctypes.data if limits is not None else None,
            *(a.ctypes.data for a in (coeff,shapes,pointers,state,z)))
    return state,z
