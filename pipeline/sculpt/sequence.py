"""Use the head study's ordered depth accumulation on an arbitrary turn.

A stamp records the original depth and normal codes. The GLB displays
geometric normals. Lock the actual GLB first hits, including misses, in each
successive camera. Later cameras may add geometry only behind those samples.
"""
from dataclasses import replace

import numpy as np
from depth import accumulate, relief
from depth.camera import Camera
from depth.locks import History
from depth.occlusion import Shadow
from depth.rays import digest
from depth.section import raster_camera
from depth.turn import complete as fill_support
from .surface import Surface


def front_camera(view):
    """Snap pitch to a representable spacing for exact GLB front samples."""
    c = view.camera
    if not np.array_equal(c.R,np.eye(3)) or c.offset[2] or type(c) is not Camera:
        raise ValueError("Use the first camera as the coordinate system")
    offset = np.rint(c.offset)
    reach = np.max(np.maximum(offset[:2], np.array(view.z.shape[::-1])-offset[:2]))
    power = int(np.floor(np.log2((2**24-1)*c.scale / reach)))
    # An even number of binary steps keeps the half-pixel rim representable
    # in GLB float32 too. Otherwise the back can win a silhouette tie.
    stride = 2 * np.rint(2.**(power-1) / c.scale)
    if stride <= 0 or reach * stride >= 2**24:
        power -= 1
        stride = 2 * np.rint(2.**(power-1) / c.scale)
    return replace(view, camera=Camera(c.R, 2.**power / stride, offset))


def complete(view):
    """A nearest support value for the unmeasured rim. Never widen validity."""
    if view.foreground is None or view.normal is None:
        raise ValueError("Need an observed silhouette and normal field")
    return tuple(fill_support(field,view.valid,view.foreground).astype('f')
                 for field in (view.z,view.normal))


def rim_cells(mask, q, code, faces):
    """Clip the remaining cells at the half-pixel contour of an 8-connected mask.

    All complete quads and sensor vertices retain their original indices. Each
    crossing has one owner, the foreground endpoint of that sensor edge. The
    appended vertices are support only. No new measured depth is implied.
    """
    if mask[[0,-1]].any() or mask[:,[0,-1]].any():
        raise ValueError("A closed outline needs a margin around the subject")
    ids = np.full(mask.shape,-1,dtype=np.int32)
    ids[mask] = np.arange(len(q))
    # Walking down first gives the same positive camera Z winding as relief.mesh.
    corners = np.stack((ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]),axis=-1)
    occupancy = np.count_nonzero(corners>=0,axis=2)
    rim = {}
    owner,extra,tri = [],[],[]
    shifts = ((0,1),(1,0),(0,-1),(-1,0))
    for cell in corners[(occupancy>0)&(occupancy<4)]:
        # A fan from a measured vertex keeps every internal edge off the rim.
        first = int(np.argmax(cell>=0))
        loop = []
        for k in range(first,first+4):
            i = k%4
            a,b = int(cell[i]),int(cell[(i+1)%4])
            if a>=0:
                loop.append(a)
            if (a>=0)==(b>=0):
                continue
            ref = max(a,b)
            dx,dy = shifts[i]
            direction = .5 if a>=0 else -.5
            x,y,z = q[ref]
            point = (float(x)+direction*dx,float(y)+direction*dy)
            if point not in rim:
                rim[point] = len(q)+len(extra)
                extra.append((*point,z))
                owner.append(ref)
            loop.append(rim[point])
        # When both endpoints are on the rim, put the first shared vertex
        # first. The opposing triangle uses the same interpolation origin.
        tri.extend((a,b,loop[0]) for a,b in zip(loop[1:],loop[2:]))
    return (np.vstack((q,np.asarray(extra,dtype='f'))),
            np.vstack((faces,np.asarray(tri,dtype='i'))),
            np.vstack((code,code[owner])))


def stamp(view, *, rim=False):
    """One visible sheet, open on its far side. Respect holes in the silhouette."""
    z,n = complete(view)
    mask = view.foreground
    y,x = np.where(mask)
    q = np.c_[x,y,z[mask]].astype('f')
    _,faces = relief.mesh(z,mask,view.camera)
    base = len(faces)
    if not base:
        raise ValueError("No complete range cells")
    code = np.clip(np.rint(n[mask]*[-127.5,127.5,127.5]+127.5),0,255).astype('uint8')
    # A thin tip can be narrower than a complete quad. The two missing
    # support vertices lie inside its own pixel. They contain no new data.
    orphan = np.flatnonzero(np.bincount(faces.ravel(),minlength=len(q))==0)
    if rim:
        q,faces,code = rim_cells(mask,q,code,faces)
    elif len(orphan):
        extra = np.repeat(q[orphan],2,axis=0)
        extra[:,:2] += np.tile([[-.25,.25],[.25,.25]],(len(orphan),1))
        fringe = np.c_[orphan,len(q)+np.arange(len(extra)).reshape(-1,2)]
        faces = np.vstack((faces,fringe))
        q = np.vstack((q,extra))
        code = np.vstack((code,np.repeat(code[orphan],2,axis=0)))
    mesh = q,faces.astype('uint32'),code
    hit,_,d = raster_camera(view.camera,q,mesh[1],*mask.shape[::-1])
    if not np.array_equal(mask,hit>=0) or not np.array_equal(d[mask],z[mask]):
        raise ValueError("Stamp changed the silhouette or a depth")
    return mesh,base


def as_surface(front,mesh):
    q,faces,_ = mesh
    xyz = front.unproject(q).astype('f').astype(float)
    return Surface(xyz,faces,np.zeros(len(q),'f'))


def on_grid(camera, surface, shape, scale=1):
    if scale!=1:
        camera = camera.resample(scale,origin=((scale-1)*.5,)*2)
    size = ((np.asarray(shape)[::-1]-1)*scale+1).tolist()
    hit,_,z = raster_camera(camera,camera.project(surface.xyz),surface.faces,*size)
    return hit,z


def compare(view, surface, before=None):
    """All foreground and background samples count, even where fields fail."""
    h,d = on_grid(view.camera,surface,view.z.shape)
    observed = view.foreground
    visible = h>=0
    joint = view.valid & visible
    residual = np.abs(d[joint]-view.z[joint])*1000
    result = dict(inside=int(observed.sum()),hits=int((visible&observed).sum()),
                  missed=int((observed&~visible).sum()),outside=int((visible&~observed).sum()),
                  iou=float((visible&observed).sum()/(visible|observed).sum()),
                  usable=int(view.valid.sum()),sampled=int(joint.sum()),
                  depthMedianMm=float(np.median(residual)) if residual.size else None,
                  depthP95Mm=float(np.percentile(residual,95)) if residual.size else None)
    if before is not None:
        old,_ = on_grid(view.camera,before,view.z.shape)
        result.update(gained=int((observed & (old<0) & visible).sum()),
                      replaced=int((observed & (old>=0) & (old!=h)).sum()),
                      priorOutside=int((~observed & (old>=0)).sum()))
    return result


class WorldLocks(History):
    """Use exactly the final 32-bit world positions for the GLB visibility test."""
    def project(self,q,cam):
        return cam.project(q)


class Sequence:
    def __init__(self,front,span,*,subpixel=True,rim=False):
        if not np.isfinite(span) or span<=0:
            raise ValueError("A positive design span is required")
        self.front = front.camera
        self.span = span
        self.mesh,self.base = stamp(front,rim=rim)
        self.surface = as_surface(self.front,self.mesh)
        self.views = []
        self.scales = (1,2) if subpixel else (1,)
        self.locks = WorldLocks(self.front)
        self.shadow = Shadow(self.front,front.z.shape[::-1],self.front.project(self.surface.xyz),
                             self.surface.faces[:self.base])
        self.triangles = {}
        self.log = []
        self.register(front)
        h,d = on_grid(self.front,self.surface,front.z.shape)
        if not np.array_equal(h>=0,front.foreground) or not np.array_equal(
                d[front.valid],front.z[front.valid].astype('f')):
            raise ValueError("Front GLB drift. Use front_camera before stamping")
        self.log.append(dict(view=front.name,after=compare(front,self.surface),
                             support=int((front.foreground & ~front.valid).sum()),
                             triangles=self.base, fringe=len(self.mesh[1])-self.base))

    def register(self,view):
        for scale in self.scales:
            name = f"{view.name}@{scale}"
            camera = view.camera if scale==1 else view.camera.resample(
                scale, origin=((scale-1)*.5,)*2)
            hit,_ = on_grid(view.camera,self.surface,view.z.shape,scale)
            self.triangles[name] = digest(hit)
            # Lock every miss too. There is no permission to fill an old
            # foreground miss after the chosen camera was committed.
            self.locks.accept(name,camera,self.surface.xyz,self.surface.faces,np.zeros_like(hit,bool))
        self.views.append(view)

    def verify(self,surface):
        if len(surface.faces)>len(self.mesh[1]):
            extra = surface.faces[len(self.mesh[1]):]
            if self.shadow.test(self.front.project(surface.xyz),extra).any():
                raise ValueError("Added geometry crosses the front between samples")
        result = self.locks.verify(surface.xyz,surface.faces)
        for view in self.views:
            for scale in self.scales:
                name = f"{view.name}@{scale}"
                hit,_ = on_grid(view.camera,surface,view.z.shape,scale)
                if self.triangles[name]!=digest(hit):
                    raise ValueError("First triangle changed in "+name)
        return result

    def add(self,view,*,max_step=None,max_departure=None,**options):
        if any(v.name==view.name for v in self.views):
            raise ValueError("Already committed this view")
        if any(m is not None and (not np.isfinite(m) or m<=0) for m in (max_step,max_departure)):
            raise ValueError("Use positive limits in scene units")
        before = self.surface
        z,n = complete(view)
        history = [(v.name,v.camera,v.foreground) for v in self.views]
        proposed = accumulate.extend(self.front,view.camera,self.mesh,history,
                                     view.foreground,z,n,self.span,self.base,
                                     blend=0,midpoint=False,**options)
        for old,updated in zip(self.mesh,proposed,strict=True):
            if not np.array_equal(old,updated[:len(old)]):
                raise ValueError("Proposal rewrote previously stored vertices, faces or normals")
        start = len(self.mesh[0])
        extra,faces,codes = (a[len(b):] for a,b in zip(proposed,self.mesh,strict=True))
        if faces.size and faces.min()<start:
            raise ValueError("Cannot alter shading by joining old vertices")
        proposed_count = len(faces)
        faces = faces.astype('i')-start
        xyz = self.front.unproject(extra).astype('f').astype(float)
        # A long search may land behind an unrelated limb. A match to
        # the old shadow is necessary, but it does not support that depth.
        dropped = 0
        if max_departure is not None and faces.size:
            p = view.camera.project(xyz)
            x,y = np.rint(p[:,:2]).astype(int).T
            x,y = x.clip(0,z.shape[1]-1),y.clip(0,z.shape[0]-1)
            good = view.foreground[y,x] & (np.abs(z[y,x]-p[:,2])<=max_departure)
            keep = good[faces].all(axis=1)
            dropped = int((~keep).sum())
            faces = faces[keep]
        if max_step is not None and faces.size:
            corners = xyz[faces]
            length = np.linalg.norm(corners-np.roll(corners,1,axis=1),axis=2)
            faces = faces[length.max(1)<=max_step]
        # A proposed face can move a few ulps when the GLB stores it. Check
        # the continuous first shadow on these actual world coordinates too.
        conflict = self.shadow.test(self.front.project(xyz),faces) if faces.size else np.empty(0,bool)
        faces = faces[~conflict]
        faces,removed = self.locks.clip(xyz,faces,single_pass=True)
        if len(faces):
            from depth.extension import pack
            mesh = pack(self.mesh,(extra,faces,codes))
            after = as_surface(self.front,mesh)
        else:
            mesh,after = self.mesh,before
        result = self.verify(after)
        self.mesh,self.surface = mesh,after
        self.log.append(dict(view=view.name,before=compare(view,before),
                             after=compare(view,after,before),proposed=proposed_count,
                             triangles=len(faces),clipped=removed,unsupportedDepth=dropped,
                             quantisedCrossings=int(conflict.sum()),
                             previous=result))
        self.register(view)
        return self.log[-1]

    def export(self,path,support):
        self.surface.export(path,support)
        actual,count = Surface.reload(path)
        for src,read in ((self.surface.xyz,actual.xyz),(self.surface.faces,actual.faces),
                         (self.surface.prior,actual.prior),(support,count)):
            if not np.array_equal(src,read):
                raise ValueError("Geometry changed on export")
        self.log[-1]['verified'] = self.verify(actual)
        return actual
