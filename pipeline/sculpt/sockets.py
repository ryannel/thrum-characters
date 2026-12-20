"""Separate the rigid eye inserts from the *outside* of the HM08 lids.

A good frontal IoU does not imply clearance. The inner socket lining can
intersect the insert by design, but the exterior of the skin cannot. Split
these surfaces by the existing closed margin loops, before subdivision.
Work in mm in the head frame. No depth image or subject label is required.
"""
from functools import lru_cache
import cv2
import numpy as np
from scipy.sparse.csgraph import connected_components
from base import triangles,catmull
from conform import LID,mirror,neighbor
from clay.rig import patches
from orbital import RINGS
from raster import raster


def exterior(ids,q,loops):
    """Mark the outer face-connected sheet after cutting the two lid loops."""
    boundary = np.zeros(len(ids),bool)
    adj = neighbor(len(ids),q)
    for loop in loops:
        ix = np.searchsorted(ids,loop)
        if (np.max(ix)>=len(ids) or not np.array_equal(ids[ix],loop)
                or not np.asarray(adj[ix,np.roll(ix,-1)]).all()):
            raise ValueError('The eye margin must be a closed edge loop')
        boundary[ix] = True
    keep = ~boundary
    _,part = connected_components(adj[keep][:,keep],directed=False)
    # The exterior is the common component touching *both* rims.
    sets = []
    for loop in loops:
        ix = np.searchsorted(ids,loop)
        touch = np.unique(adj[ix][:,keep].indices)
        sets.append(set(part[touch]))
    common = set.intersection(*sets)
    if len(common)!=1:
        raise ValueError('Ambiguous socket topology')
    out = np.zeros(len(ids),bool)
    out[keep] = part==common.pop()
    outer = out[q].any(axis=1)
    if np.any((~out&keep)[q[outer]]):
        raise ValueError('Open socket boundary')
    return outer


@lru_cache(maxsize=1)
def _split(n):
    ids,quads,_ = patches(np.zeros((n,3)))
    main = exterior(ids,quads,(LID,mirror()[LID]))
    S,first = catmull(len(ids),quads)
    _,last = catmull(S.shape[0],first)
    # Catmull-Clark emits four children per parent. triangles emits the
    # entire first half of each quad, followed by the second half.
    faces = triangles(last)
    selection = np.tile(np.repeat(main,16),2)
    return faces,faces[selection]


def outside(body,t):
    faces,ext = _split(len(body))
    if not np.array_equal(faces,t):
        raise ValueError('Unexpected exported skin topology')
    return ext


def closest(points):
    """Closest point to the origin on each triangle, including edges.

    In normalized eye coordinates, testing this point against the unit
    sphere gives a continuous triangle test even for long, coarse faces.
    """
    a,b,c = np.asarray(points,float).transpose(1,0,2)
    diff = np.roll(points,-1,axis=1)-points
    den = np.einsum('ijk,ijk->ij',diff,diff)
    coeff = -np.einsum('ijk,ijk->ij',diff,points)/np.maximum(den,1.e-30)
    edges = points+np.clip(coeff,0.,1.)[:,:,None]*diff
    ids = np.argmin(np.einsum('ijk,ijk->ij',edges,edges),axis=1)
    foot = edges[np.arange(len(ids)),ids]
    u,v = b-a,c-a
    cross = np.cross(u,v)
    squared = np.einsum('ij,ij->i',cross,cross)
    proj = cross*(np.einsum('ij,ij->i',a,cross)/np.maximum(squared,1.e-30))[:,None]
    x = np.einsum('ij,ij->i',np.cross(proj-a,v),cross)
    y = np.einsum('ij,ij->i',np.cross(u,proj-a),cross)
    inside = (x>=0)&(y>=0)&(x+y<=squared)&(squared>1.e-30)
    foot[inside] = proj[inside]
    return foot


def nearby(v,t,c,r,reach=1.5):
    """Retain triangles whose AABB overlaps the expanded insert."""
    p = v[t]
    return t[((p.min(1)<=c+reach*r)&(p.max(1)>=c-reach*r)).all(1)]


def clearance(v,t,c,r):
    """The exported triangles of an insert lie inside its analytic ellipsoid."""
    p = (v[t]-c)/r
    foot = closest(p)
    d = np.linalg.norm(foot,axis=1)
    if not len(d):
        raise ValueError('No exterior skin in the socket region')
    gap = d.min()-1.
    # min(r) * gap lower-bounds the distance for a separated pair.
    return dict(trianglesChecked=len(t),intersections=int((d<=1.).sum()),
                verticesInside=int((np.linalg.norm((v[np.unique(t)]-c)/r,axis=1)<=1.).sum()),
                minimumScaledRadius=float(d.min()),
                lowerBoundMm=float(min(r)*gap) if gap>0 else None,
                witness=t[d.argmin()].tolist())


def optical(skin,eye,span,landmarks,*,samples=512):
    """Visible aperture, extra connected components and their area.

    Magnification is tied to the pupil span. All triangles of the two
    original parts are rendered, including the hidden socket backing.
    """
    scale = samples/span
    summary = []
    for top,bottom,iris in RINGS:
        poly = landmarks[top+bottom[-2:0:-1]]
        aim = landmarks[iris]
        def depth(part):
            v,t = part
            xyz = (v-np.r_[aim,0])*[scale,-scale,1]+[samples/2,samples/2,0]
            return raster(xyz,t,samples)[2]
        shown = depth(eye)>depth(skin)
        ref = (poly-aim)*[scale,-scale]+samples/2
        desired = cv2.fillPoly(np.zeros_like(shown,'uint8'),[np.rint(ref).astype('int32')],1)>0
        count,group,stats,_ = cv2.connectedComponentsWithStats(shown.astype('uint8'),connectivity=8)
        overlap = np.bincount(group[desired],minlength=count)[1:]
        winner = (1+overlap.argmax()) if len(overlap) and overlap.max()>0 else 0
        extra = shown&(group!=winner)
        area = 1/scale**2
        summary.append(dict(n=int(shown.sum()),target=int(desired.sum()),components=count-1,
            satellitePx=int(extra.sum()),satelliteMm2=float(area*extra.sum()),
            spillMm2=float((shown&~desired).sum()*area),missMm2=float((~shown&desired).sum()*area),
            iou=float((shown&desired).sum()/max(1,(shown|desired).sum()))))
    return summary


def ceiling(points,radius=1.):
    """Last safe z for a sphere travelling along +Z, on each triangle.

    In normalized eye coordinates minimize z - sqrt(r²-x²-y²). The first
    contact can occur in a triangle interior, on an edge or at a vertex.
    Return infinity where the triangle misses the cylinder completely.
    """
    p = np.asarray(points,dtype=float)
    a,b,c = p.transpose(1,0,2)
    if radius<=0 or not np.isfinite(p).all():
        raise ValueError('Expected finite triangles and a positive radius')
    def length2(v):
        return np.einsum('...i,...i->...',v,v)
    h2 = radius**2-length2(p[:,:,:2])
    vertex = np.min(np.where(h2>=0,p[:,:,2]-np.sqrt(np.maximum(0,h2)),np.inf),1)
    line = np.roll(p,-1,axis=1)-p
    width = np.maximum(1.e-30,length2(line[:,:,:2]))
    t = -np.einsum('ijk,ijk->ij',p[:,:,:2],line[:,:,:2])/width
    at = p+line*t[:,:,None]
    edge2 = radius**2-length2(at[:,:,:2])
    h = np.sqrt(np.maximum(0,edge2))
    length = np.sqrt(np.maximum(1.e-30,length2(line)))
    dz = line[:,:,2]
    x = t-dz*h/(np.sqrt(width)*length)
    z = at[:,:,2]-h*length/np.sqrt(width)
    edge = np.min(np.where((edge2>=0)&(x>0)&(x<1)&(width>1.e-29),z,np.inf),axis=1)
    u,v = b-a,c-a
    cross = np.cross(u,v)
    den = np.maximum(length2(cross),1.e-30)
    axis = cross*(np.sign(cross[:,2])/np.sqrt(den))[:,None]
    height = (np.einsum('ij,ij->i',axis,a)-radius)/np.maximum(axis[:,2],1.e-30)
    point = radius*axis
    point[:,2] += height
    x = np.einsum('ij,ij->i',np.cross(point-a,v),cross)
    y = np.einsum('ij,ij->i',np.cross(u,point-a),cross)
    inside = (x>=0)&(y>=0)&(x+y<=den)&(axis[:,2]>1.e-14)
    return np.minimum(np.minimum(edge,vertex),np.where(inside,height,np.inf))


def safe_center(v,outer,center,radii,*,padding=.001):
    """The extra 0.1% of the insert protects against float32 and posing roundoff."""
    c = center.copy()
    p = v[outer]
    low = center[:2]-radii[:2]*(1+padding)
    high = center[:2]+radii[:2]*(1+padding)
    overlap = ((p[:,:,:2].max(1)>=low)&(p[:,:,:2].min(1)<=high)).all(1)
    # A ray from the socket towards +Z must ignore the opposite skull.
    support = overlap&(p[:,:,2].max(1)>=c[2])
    shift = ceiling((p[support]-c)/radii,1+padding)
    if not np.isfinite(shift).any():
        raise ValueError('No lid or orbital rim over this insert')
    c[2] += radii[2]*np.min(shift)
    return c


def seat(v,t,outer,eyes):
    result = []
    for c,r,i in eyes:
        c = safe_center(v,outer,c,r)
        cert = clearance(v,nearby(v,outer,c,r),c,r)
        if cert['intersections']>0:
            raise ValueError('Infeasible eye support')
        result.append((c,r,i))
    return result


def fit(body,v,t,eyes,joints,p,span,*,iterations=3):
    """Project to safe inserts, then follow the two observed wet margins.

    Re-solve clearance after each lid correction. The optical reference is
    the chosen portrait's landmark curve even in the atlas-only workflow.
    Reject any trade of an improved mean for an injured individual eye.
    """
    from scipy import sparse
    from types import SimpleNamespace
    from clay import curves,margins
    from clay.project import Camera
    from clay.rig import eyeballs
    from clay.fit import safety

    ext = outside(body,t)
    cam = Camera(0.,0.,512/(3*span),0.,0.)
    front = SimpleNamespace(cam=cam)
    points = p*[cam.scale,-cam.scale]
    faces = t[np.min(v[t,1],axis=1)>-148]
    before = v
    def diags(vertices,inserts):
        part = eyeballs(inserts,joints)
        return part,optical((vertices,t),(part.v,part.t),span,p)
    record = dict(before=diags(v,eyes)[1],steps=[])
    adjusted = seat(v,t,ext,eyes)
    globes,initial = diags(v,adjusted)
    record['seated'] = initial

    # Keep an already clear insert in place if advancing it has no benefit.
    for j,(c,r,i) in enumerate(eyes):
        if (c[2]<=adjusted[j][0][2] and
                record['before'][j]['iou']>=initial[j]['iou'] and
                record['before'][j]['satellitePx']<=initial[j]['satellitePx']):
            adjusted[j] = c,r,i
    globes,best = diags(v,adjusted)
    for it in range(iterations):
        change,info = curves.apertures(v,t,globes,front,points)
        row = dict(fit=info,trials=[])
        record['steps'].append(row)
        if not np.any(change):
            break
        for gain in (1.,.5,.25):
            test = v+gain*change
            check = safety(v,test,t)
            trial = dict(gain=gain,initial=check)
            row['trials'].append(trial)
            if not check['ok'] and check.get('intersections'):
                # Resolve only the colliding patch, with no change to the
                # reference image or to the other side of the face.
                test,trial['local'] = margins.backtrack(v,test,sparse.eye(len(v),format='csr'),
                                                     faces,neighbor(len(v),faces),expand=True)
                check = safety(v,test,t)
            if not check['ok']:
                continue
            trial['safety'] = safety(before,test,t)
            if not trial['safety']['ok']:
                continue
            proposal = seat(test,t,ext,adjusted)
            globes2,current = diags(test,proposal)
            trial['eyes'] = current
            improvements = np.array([a['iou']-b['iou'] for a,b in zip(current,best)])
            if any(a['satellitePx']>b['satellitePx'] for a,b in zip(current,best)):
                continue
            if np.all(improvements>=0.) and np.any(improvements>0.):
                row['accepted'] = gain
                v,adjusted,globes,best = test,proposal,globes2,current
                break
        else:
            break
    record.update(after=best,peakMm=float(np.max(abs(v-before))),
                  insertShiftMm=[float(a[0][2]-b[0][2]) for a,b in zip(adjusted,eyes)])
    return v,adjusted,record


def verify(rig,body,eyes,p,span,*,require=True):
    """Audit the exported insert envelope and exterior at each actual rig pose."""
    from clay.verify import POSES
    from scipy.spatial.transform import Rotation
    v,t = rig.parts['Skin']
    outer = outside(body,t)
    results = dict(optical=optical((v,t),rig.parts['Eyes'],span,p),poses={})
    for key,angles in POSES.items():
        for fraction in ((1.,) if key=='Rest' else (.5,1.)):
            rotation = np.array(angles)*fraction
            def head_local(part):
                x = rig.pose(part,rotation)
                for bone,ratio in (('Neck',.38),('Head',.62)):
                    c = rig.centers[bone]*1000.
                    matrix = Rotation.from_euler('YXZ',ratio*rotation,degrees=True).as_matrix()
                    x = (x-c)@matrix+c
                return x
            skin = head_local('Skin')
            globes = np.split(head_local('Eyes'),2)
            result = []
            for (c,r,_),mesh in zip(eyes,globes,strict=True):
                # Include float32 storage error. The ellipsoid contains every
                # triangle by convexity, including those between samples.
                size = max(1.,np.linalg.norm((mesh-c)/r,axis=1).max())
                radii = r*size
                subset = nearby(skin,outer,c,radii)
                stats = clearance(skin,subset,c,radii)
                stats['envelopeScale'] = float(size)
                result.append(stats)
            results['poses'][key+('50' if fraction<1 else '')] = result
    results['clear'] = all(r['intersections']==0 for pair in results['poses'].values() for r in pair)
    if require and not results['clear']:
        raise ValueError('Eye insert intersects the outside of an eyelid')
    return results
