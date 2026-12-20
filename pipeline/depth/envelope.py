"""Silhouette bounds on the surface, and a native coverage guard.

Range rows constrain a first hit. A sample extending OUTSIDE a measured
outline has no such row. Integrate its distance cost on the projected
surface, including points behind the current rim so an extremum can slide.
"""
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from raster import sample, raster


def projected(maps, gradient, points):
    """Directional derivative of signed-distance observations in world units."""
    return sum((points@m).multiply(a[:,None]) for a,m in zip(gradient.T,maps,strict=True)).tocsr()


def directions(field, xy, camera):
    g = sample(field,xy).astype(float)
    g /= np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1.e-12)
    return (g*[1.,-1.])@camera.R[:2]


def rows(view, vertices, faces, maps, area, confidence, *, reach, width):
    """Pointwise outside penalty and first-hit contour support, in world units.

    The caller supplies triangle-lumped areas, a fixed surface confidence
    field, a characteristic width for line integration and a robust scale.
    A clipped image border has no negative evidence beyond its frame.
    """
    if (view.foreground is None or min(reach,width)<=0 or area.shape!=(len(vertices),)
            or confidence.shape!=area.shape or np.any(area<0)
            or not np.isfinite(area+confidence).all() or np.any((confidence<0)|(confidence>1))):
        raise ValueError('Invalid surface or observed silhouette')
    mask = view.foreground
    h, bar, _ = view.render(vertices,faces)
    exposed = h>=0
    if np.array_equal(exposed,mask):
        return
    m = mask.astype('uint8')
    f = cv2.distanceTransform(m,cv2.DIST_L2,5)-cv2.distanceTransform(1-m,cv2.DIST_L2,5)
    sdf = cv2.GaussianBlur(f,(0,0),1.1)
    gradient = np.dstack(np.gradient(sdf)[::-1])
    cam = view.camera
    pitch = cam.scale
    height, width_px = mask.shape

    def inside(xy):
        x,y = xy.T
        return (x>1)&(y>1)&(x<width_px-2)&(y<height-2)

    # The measured pixel centres determine the outline to within a pixel
    # diagonal. Leave this margin unforced, even at grazing incidence.
    if np.any(exposed & ~mask):
        xy = cam.project(vertices)[:,:2]
        gap = -np.sqrt(2.)-sample(sdf,xy)
        active = inside(xy)&(gap>0)&(area>0)&(confidence>0)
        if active.any():
            ids = np.flatnonzero(active)
            G = directions(gradient,xy[ids],cam)
            block = sum(B[ids].multiply(g[:,None]) for B,g in zip(maps,G.T,strict=True))
            yield block.tocsr(), gap[ids]/pitch, view.weight*area[ids]*confidence[ids]

    if not np.any(mask & ~exposed):
        return
    curves,_ = cv2.findContours(exposed.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    for curve in curves:
        xy = curve[:,0]
        x,y = xy.T
        # The nearest visible pixel centre is typically between zero and
        # one pixel inside the true rim. Retain the diagonal half-pixel.
        residual = (np.sqrt(.5)-sdf[y,x])/pitch
        use = inside(xy)&(residual<0)
        if not use.any():
            continue
        x,y = xy[use].T
        tri = faces[h[y,x]]
        b = bar[y,x]
        bary = np.c_[1.-b.sum(1),b]
        target = residual[use]
        confidence_at_hit = np.sum(bary*confidence[tri],axis=1).clip(0,1)
        w = (reach/pitch)*view.weight*confidence_at_hit/(1.+(target/width)**2)
        points = sparse.csr_matrix((bary.ravel(),(np.arange(len(tri)).repeat(3),tri.ravel())),
                                   shape=(len(tri),len(vertices)))
        yield projected(maps,directions(gradient,xy[use],cam),points),target,w


def edge_graph(vertices,faces):
    edges = np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    a,b = np.unique(np.sort(edges,axis=1),axis=0).T
    length = np.linalg.norm(vertices[a]-vertices[b],axis=1)
    return sparse.csr_matrix((length,(a,b)),shape=(len(vertices),)*2)


def retain(original, trial, triangles, cameras, radius, *, store=np.asarray, passes=None):
    """Restore supports of any lost valid ray and ease nearby displacements.

    Re-test after rounding to the actual storage format. Every formerly
    covered ray must still be covered. Reject the entire trial on failure.
    Stream the observations once, caching only the integer support sets.
    Each failing pass must hold at least one new vertex, so the exact
    process terminates even when a loss propagates along a silhouette.
    """
    if passes is None:
        passes = len(original)+1
    if (not np.isfinite(radius) or radius<=0 or original.shape!=trial.shape
            or passes<1 or not np.array_equal(store(original),original)):
        raise ValueError('Invalid base, storage or coverage guard')
    fixed = np.zeros(len(original),bool)
    graph = None
    history = []
    result = store(trial)
    supporting = {}
    for view in cameras():
        if view.name in supporting:
            raise ValueError('Duplicate camera')
        h = view.render(original,triangles)[0]
        h[~view.valid] = -1
        supporting[view.name] = (view.camera,h)
    if not supporting:
        raise ValueError('No cameras')
    for _ in range(passes):
        lost = {}
        before = int(fixed.sum())
        for name,(camera,a) in supporting.items():
            b = raster(camera.project(result),triangles,*a.shape[::-1])[0]
            dropped = (a>=0) & (b<0)
            lost[name] = int(dropped.sum())
            fixed[triangles[a[dropped]].ravel()] = True
        history.append(dict(lost=lost,heldVertices=int(fixed.sum())))
        if not any(lost.values()):
            return result, history
        if int(fixed.sum())<=before:
            break
        if graph is None:
            graph = edge_graph(original,triangles)
        distance = dijkstra(graph,directed=False,indices=np.flatnonzero(fixed),limit=radius,min_only=True)
        s = np.minimum(distance/radius,1.)
        move = (s*s*(3.-2.*s))[:,None]*(trial-original)
        result = store(original+move)
    history.append(dict(rejected=True))
    return original.copy(), history
