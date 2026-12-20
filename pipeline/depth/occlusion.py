"""Conservative visibility for an organised first surface at all subpixels."""
from functools import lru_cache
import ctypes
from pathlib import Path
import numpy as np
from native_build import shared_object
from .section import screen_depth


@lru_cache(maxsize=1)
def _exact():
    src=Path(__file__).with_suffix('.cpp')
    path=shared_object(src,src.parents[2]/'.cache/libocclusion.so',
                       ['-std=c++17','-O3','-shared','-fPIC'],stdlib=True)
    lib=ctypes.CDLL(str(path))
    ptr=ctypes.c_void_p
    lib.prepare_grid.argtypes=[ctypes.c_int]*3+[ptr]*3
    lib.prepare_grid.restype=ctypes.c_int
    lib.blocked_faces.argtypes=[ctypes.c_int]*3+[ptr]*3+[ctypes.c_float,ptr]
    lib.blocked_faces.restype=None
    return lib


def _arrays(cam,q,tri):
    pix=np.array(q,np.float32,order='C',copy=True)
    faces=np.ascontiguousarray(tri,dtype='i')
    if (pix.ndim!=2 or pix.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3
            or not np.isfinite(pix).all() or (faces.size and (faces.min()<0 or faces.max()>=len(pix)))):
        raise ValueError('Expected finite camera points and indexed triangles')
    pix[:,2]=screen_depth(cam,pix[:,2])
    return pix,faces


class Shadow:
    """The allowed solid lies behind a measured front and inside its contour.

    Assumes a regular grid split along top-left to bottom-right diagonals.
    Steps can have separate front and rear vertices at identical positions.
    """
    def __init__(self,front,size,q,tri):
        self.front=front
        self.w,self.h=map(int,np.asarray(size)-1)
        if min(self.w,self.h)<1:raise ValueError('No front grid')
        self.planes=np.full((self.h,self.w,2,3),-np.inf,'f')
        points,faces=_arrays(front,q,tri)
        if not _exact().prepare_grid(self.w,self.h,len(faces),points.ctypes.data,faces.ctypes.data,
                                     self.planes.ctypes.data):
            raise ValueError('Need a single organised surface')

    def test(self,q,tri,*,clearance=0.):
        """Refuse any face leaving that solid, even between raster samples."""
        pos,faces=_arrays(self.front,q,tri)
        if not np.isfinite(clearance) or clearance<0:raise ValueError('Invalid setback')
        result=np.empty(len(faces),bool)
        _exact().blocked_faces(self.w,self.h,len(faces),self.planes.ctypes.data,
                              pos.ctypes.data,faces.ctypes.data,clearance,result.ctypes.data)
        return result


def transitions(view, hit, depth, width):
    """Match measured foreground steps along detector rows and columns.

    Axis 0 is horizontal. The sign points from the closer sample to the
    farther one. A positive offset grows the nearer sheet. Stop the search
    at missing observations or hidden geometry, even for the intervening
    pixels. A jump on a continuous mesh is subsequently vetoed by scanline.
    """
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Expected a positive search width")
    valid = (hit >= 0) & view.valid & np.isfinite(depth)
    height, columns = valid.shape
    radius = max(1, round(view.camera.scale * width))
    for axis, (dx, dy) in enumerate(((1, 0), (0, 1))):
        diff = np.diff(depth, axis=1-axis)
        pair = valid[:, :-1] & valid[:, 1:] if dx else valid[:-1] & valid[1:]
        y, x = np.where(pair & (abs(diff) > width))
        if not len(y):
            continue
        jump = diff[y, x]
        sign = np.where(jump < 0, 1, -1)
        x += dx * (sign < 0)
        y += dy * (sign < 0)
        sx, sy = dx * sign, dy * sign
        # Prefer an equally strong edge at the current position. Never
        # induce motion at an already correct measurement.
        best = np.maximum(0., view.z[y, x] - view.z[y+sy, x+sx])
        offset = np.zeros_like(sign)
        contrast = best.copy()
        for direction in (1, -1):
            use = np.arange(len(y))
            for step in range(1, radius+1):
                move = step * direction
                p = y[use] + move * sy[use]
                q = x[use] + move * sx[use]
                r = p + sy[use]
                s = q + sx[use]
                inside = ((p >= 0) & (r >= 0) & (q >= 0) & (s >= 0) &
                          (p < height) & (r < height) & (q < columns) & (s < columns))
                use = use[inside]
                p, q, r, s = p[inside], q[inside], r[inside], s[inside]
                good = valid[p, q] & valid[r, s]
                use = use[good]
                if not len(use):
                    break
                drop = view.z[p[good], q[good]] - view.z[r[good], s[good]]
                score = drop / (1 + (step / radius)**2)
                winner = score > best[use]
                index = use[winner]
                best[index] = score[winner]
                contrast[index] = drop[winner]
                offset[index] = move
        # A neighbouring supported jump must also improve the first
        # switched pixel. Otherwise a single steep slope can submit rows
        # for both the true boundary and the sample immediately before it.
        near = depth[y, x]
        far = depth[y+sy, x+sx]
        growing = offset > 0
        source = np.where(growing, view.z[y+sy, x+sx], view.z[y, x])
        before = np.where(growing, far, near)
        after = np.where(growing, near, far)
        take = (offset != 0) & (contrast > 0) & (abs(source-after) < abs(source-before))
        if take.any():
            gain = np.minimum(1., contrast[take] / abs(jump[take]))
            yield y[take], x[take], axis, sign[take], offset[take], gain


def constraints(v, t, view, maps, width, mass, buffer=None, occluder=None):
    """Legacy whole-pixel rows for the prior crossing control.

    The current fractional solver uses scanline.constraints. Keep this
    version available to compare the original interior-point derivative.
    """
    from scipy import sparse
    from .rays import face_geometry

    if not np.isfinite(mass) or mass < 0:
        raise ValueError("Expected a nonnegative line weight")
    hit, bar, depth = view.render(v, t) if buffer is None else buffer
    if occluder is not None:
        other, _, z = view.render(*occluder)
        hit = np.where((other >= 0) & (z > depth), -1, hit)
    cam = view.camera
    normals = face_geometry(v, t)[0]
    for y, x, axis, sign, delta, gain in transitions(view, hit, depth, width):
        ids = hit[y, x]
        weights = bar[y, x]
        weights = np.column_stack([1.-weights.sum(1), weights])
        n = normals[ids]
        screen = n - (n @ cam.R[2])[:, None] * cam.R[2]
        cosine = (screen @ cam.R[axis]) * sign * (1 if axis == 0 else -1)
        B = sparse.csr_matrix((weights.ravel(), (np.arange(len(ids)).repeat(3), t[ids].ravel())),
                              shape=(len(ids), len(v)))
        row = sum((B @ m).multiply(a[:, None]) for m, a in zip(maps, screen.T, strict=True))
        target = cosine * delta / cam.scale
        strength = gain * np.maximum(0., cosine) * mass * view.weight / cam.scale
        if view.confidence is not None:
            strength *= view.confidence[y, x]
        yield row, target, strength

