"""Camera-only diagnostic for bare-head turnarounds, with no identity template.

Inputs are 2-D landmarks (MediaPipe numbering) and the external contour in
each image's original pixel coordinates. Weak perspective, a fixed neutral
subject and approximately cardinal anchors are assumptions. We cannot
establish an absolute world frame or verify an unmarked rear angle here.
No fitted angle is used to silently replace a missing observation.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

VIEWS_WITH_FACE = ('front', 'left45', 'right45', 'above', 'below')
QUERIES = VIEWS_WITH_FACE[1:]
# Prefer interior points. Visible cheek and jaw silhouettes slide with pose.
FIT = [33,133,362,263,159,145,386,374,130,359,243,463,468,473,
       1,2,4,6,168,195,5,45,275,98,327,197,19,94,97,326,
       0,13,14,17,61,291,78,308,37,267,84,314,152,175,18,200,
       70,105,334,300,107,336,9,10,151,8,66,296,67,297]
# Approximately same depth within a pair. Do not use alar edges, which
# occlude one another, or contour landmarks whose 3-D identities change.
PAIRS = np.array([[33,263],[133,362],[159,386],[145,374],[468,473],
                  [61,291],[78,308],[70,300],[105,334],[107,336],[130,359]])
# These sites never set the rotation, zoom, translation or contour scale.
CHECK = [160,387,144,373,158,385,153,380,193,417,46,276,63,293,
         52,282,65,295,55,285,40,270,82,312,87,317,91,321,57,287]


def _projection(angles):
    # azimuth, elevation, roll in radians. X right, Y up, Z anterior.
    return Rotation.from_euler('ZXY', angles[:,[2,1,0]]*[1,1,-1]).as_matrix()[:,:2]


def _offsets(matrices, front, targets):
    xy = front @ matrices[:,:,:2].transpose(0,2,1)
    dz = matrices[:,:,2]
    strength = np.sum(dz**2)
    if strength < 1e-8:
        raise ValueError('No angular baseline')
    z = np.einsum('ijk,ik->j', targets-xy, dz)/strength
    return xy + z[None,:,None]*dz[:,None,:] - targets


def landmarks(images):
    """Factor head-fixed correspondences across the five visible faces.

    The front defines image-plane coordinates. For each trial camera set,
    eliminate the unknown relative Z of every site analytically. Camera
    rotations, magnifications and offsets are shared across sites. The seeds
    select a handedness. There is no penalty for missing a requested angle.
    """
    pts = []
    for name in VIEWS_WITH_FACE:
        p = np.asarray(images.get(name+'_xy', []), dtype=float)
        if p.ndim != 2 or p.shape[1]!=2 or len(p)<=max(FIT+CHECK) or not np.isfinite(p).all():
            raise ValueError('Missing or invalid landmarks for '+name)
        pts.append(p*[1,-1])
    points = np.stack(pts)
    eye = np.linalg.norm(points[0,468]-points[0,473])
    center = points[:,FIT].mean(1,keepdims=True)
    cloud = points-center
    radii = np.linalg.norm(cloud[:,FIT], axis=(1,2))
    if eye <= 0 or np.min(radii)<=0 or (np.linalg.matrix_rank(cloud[:,FIT])<2).any():
        raise ValueError('Degenerate landmarks')
    norm = eye*radii/radii[0]
    cloud /= norm[:,None,None]
    fit_points = cloud[:,FIT]

    def project(x):
        a = x.reshape(4,6)
        M = _projection(a[:,:3])*np.exp(a[:,3,None,None])
        return M, a[:,None,4:]

    def residual(x):
        M, shift = project(x)
        return _offsets(M, fit_points[0], fit_points[1:]-shift).ravel()

    seed = np.zeros((4,6))
    seed[:,:2] = np.deg2rad([[34,0],[-34,0],[0,20],[0,-20]])
    result = least_squares(residual, seed.ravel(), x_scale='jac', loss='soft_l1',
                           f_scale=.025, max_nfev=80)
    if not result.success or np.linalg.matrix_rank(result.jac)<len(seed.ravel()):
        raise ValueError('Camera fit is underdetermined')
    a = result.x.reshape(4,6)
    poses = np.rad2deg(a[:,:3])
    M, shift = project(result.x)
    # Keep a reusable image transform in pupil-span units, including zoom.
    return poses, M, shift, cloud, norm


def predict_held_sites(poses, cloud, norm):
    """Predict sites excluded from the fit, keeping each query out of its own Z.

    Fit nuisance scales/offsets using FIT only. Refit these fairly for both
    nominal and measured cameras. Errors are fractions of a front pupil span.
    """
    def project(x):
        a = x.reshape(4,3)
        return _projection(np.deg2rad(poses))*np.exp(a[:,0,None,None]), a[:,None,1:]

    def residual(x):
        M, shift = project(x)
        return _offsets(M, cloud[0,FIT], cloud[1:,FIT]-shift).ravel()

    fit = least_squares(residual, np.zeros(12), loss='soft_l1', f_scale=.025)
    if not fit.success:
        raise ValueError('Failed nuisance fit')
    M, shift = project(fit.x)
    base = cloud[0,CHECK] @ M[:,:,:2].transpose(0,2,1) + shift
    dz = M[:,:,2]
    errors = []
    for i in range(len(M)):
        others = np.arange(len(M))!=i
        den = np.sum(dz[others]**2)
        if den < 1e-8:
            raise ValueError('Insufficient baseline for held-out projection')
        z = np.einsum('ijk,ik->j', cloud[1:,CHECK][others]-base[others], dz[others])/den
        err = base[i]+z[:,None]*dz[i]-cloud[i+1,CHECK]
        errors.append(np.median(np.linalg.norm(err,axis=1))*norm[i+1]/norm[0])
    return np.array(errors)


def _frame(images, name, roll=0):
    edge = np.asarray(images.get(name+'_edges',[]),dtype=float)
    if (edge.ndim!=2 or edge.shape[1]!=2 or len(edge)<12 or not np.isfinite(edge).all()
            or np.min(np.ptp(edge,axis=0))<10 or np.linalg.matrix_rank(edge-edge.mean(0))<2):
        raise ValueError('Missing or degenerate outline for '+name)
    a = np.deg2rad(roll)
    rotate = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    edge = (edge*[1,-1]) @ rotate
    rise = edge[:,1].max()-edge[:,1]
    height = np.ptp(rise)
    if name in ('left','right'):
        # Both signed profiles use positive Z towards the nose. A profile's
        # extreme must be in the face band, away from the crown and shoulders.
        edge[:,0] *= -1 if name=='left' else 1
        segment = edge[(rise>.36*height) & (rise<.75*height)]
        if len(segment)<3:
            raise ValueError('No profile face band')
        tip = np.median(segment[segment[:,0]>=segment[:,0].max()-.004*height],axis=0)
        if tip[1] >= edge[:,1].max()-.37*height or tip[1] <= edge[:,1].max()-.74*height:
            raise ValueError('Ambiguous profile tip in '+name)
    elif name=='rear':
        return edge
    else:
        tip = (images[name+'_xy'][4]*[1,-1]) @ rotate
    local = edge-tip
    if local[:,1].max()<=0 or local[:,1].min()>=0:
        raise ValueError('Nose outside outline for '+name)
    return local


def _breadth(points):
    # The ears' lateral separation is approximately invariant to pure pitch.
    # Exclude shoulders. Use the same criterion for both ends of a diameter.
    rise = points[:,1].max()-points[:,1]
    y = rise/np.ptp(rise)
    body = points[(y>.26) & (y<.73)]
    if not len(body) or np.ptp(body[:,0])<=0:
        raise ValueError('No cranial breadth')
    return np.ptp(body[:,0])


def _spans(points, distances):
    """External outline widths at distances below the crown, after de-rolling."""
    p = np.vstack([points, .5*(points+np.roll(points,1,axis=0))])
    y = np.rint(p[:,1].max()-p[:,1]).astype(int)
    rows, index = np.unique(y,return_inverse=True)
    lo, hi = np.full((2,len(rows)),np.inf)
    np.minimum.at(lo,index,p[:,0])
    np.minimum.at(hi,index,-p[:,0])
    if distances.max()>rows[-1]:
        raise ValueError('Incomplete cranial arc')
    return np.interp(distances,rows,-hi-lo)


def _spacings(points, roll):
    a = np.deg2rad(roll)
    x = points @ np.array([np.cos(a),-np.sin(a)])
    return x[PAIRS[:,1]]-x[PAIRS[:,0]]


def _arc(edge):
    # A support maximum can only lie on the convex hull.
    return edge[ConvexHull(edge).vertices]


def _result(grid, loss, alternates, face_angle, tolerance):
    best = int(np.argmin(loss))
    primary = grid[best]
    alternatives = grid[np.argmin(alternates,axis=1)]
    flags = []
    if best in (0,len(grid)-1):
        flags.append('minimum at search limit')
    if abs(face_angle-primary)>tolerance:
        flags.append('landmark and outline estimates disagree')
    if np.max(abs(alternatives-primary))>tolerance:
        flags.append('sensitive to anchor choice')
    # A second low-cost basin can occur above a very round crown.
    low = np.where((loss[1:-1]<loss[:-2]) & (loss[1:-1]<=loss[2:]))[0]+1
    if any(abs(grid[i]-primary)>tolerance and loss[i]<=max(1.25*loss[best],.003) for i in low):
        flags.append('competing minima')
    return dict(angleDeg=float(primary), faceDeg=round(float(face_angle),2),
                anchorAlternatesDeg=alternatives.tolist(), inspect=flags,
                score=round(float(loss[best]),6),
                curve=dict(startDeg=float(grid[0]), stepDeg=float(grid[1]-grid[0]),
                           values=loss.round(6).tolist()))


def estimate(images, tolerance=7.5):
    """Estimate four angles from cardinal observations, then audit on other sites.

    All scores are dimensionless. Reversing the camera mirrors the silhouette,
    so front and back contribute two estimates of breadth. Profile projections
    give two estimates of sagittal extent. Never enforce a centre angle.
    """
    if not 0<tolerance<90:
        raise ValueError('Invalid angular tolerance')
    pose, _, _, cloud, norm = landmarks(images)
    front = _frame(images,'front')
    rear = _frame(images,'rear')
    h = front[:,1].max()
    # Normalize at ear width for the opposing faces and tip height for
    # profiles. Use upper cranial cross-sections above the facial features.
    steps = np.linspace(.18,.55,25)
    breadth = _breadth(front)
    rear = rear*(breadth/_breadth(rear))
    widths = [_spans(p,h*steps) for p in (front,rear)]
    sides = [_frame(images,k) for k in ('left','right')]
    sides = [p*(h/p[:,1].max()) for p in sides]
    depths = [_spans(p,h*steps) for p in sides]
    gaps = _spacings(images['front_xy'],0)
    if np.min(gaps)<=0 or min(np.min(v) for v in widths+depths)<=0:
        raise ValueError('Ambiguous eye order or cranial cross-section')
    results = {}
    seeds = pose.copy()
    for i,k in enumerate(QUERIES):
        roll = pose[i,2]
        edge = _frame(images,k,roll)
        height = edge[:,1].max()
        if i<2:
            # Symmetric pair separations contract by cos(theta). Divide by
            # projected skull width to cancel each photograph's magnification.
            # An elliptical section projects to hypot(w cos, d sin).
            spacing = _spacings(images[k+'_xy'],roll)/gaps
            observed = _spans(edge,height*steps)
            if np.median(spacing)<=0 or np.min(observed)<=0:
                raise ValueError('No valid paired features in '+k)
            # Direction from nose displacement, independent of tile label.
            upper = edge[(edge[:,1]>.42*height)&(edge[:,1]<.82*height)]
            sign = np.sign(upper[:,0].max()+upper[:,0].min())
            if not sign:
                raise ValueError('Ambiguous turn direction')
            grid = sign*np.arange(0.,75.01,.25)
            c = np.cos(np.deg2rad(grid))[:,None]
            s = np.sin(np.deg2rad(grid))[:,None]
            def score(w,d):
                expected = c*observed/np.hypot(w*c,d*s)
                return np.median(abs(expected[:,:,None]-spacing),axis=(1,2))
            loss = score(np.mean(widths,0),np.mean(depths,0))
            alt = np.array([score(w,d) for w in widths for d in depths])
            axis = 0
        else:
            # Relative to the nose tip, the projected crown is the support
            # of the profile in the rotated vertical direction. This follows
            # the moving tangent, rather than a fixed point on the scalp.
            grid = np.arange(-55.,55.01,.25)
            angle = np.deg2rad(grid)
            direction = np.stack([-np.sin(angle),np.cos(angle)])
            support = np.array([np.max(_arc(p)@direction,axis=0) for p in sides])
            measured = height*breadth/_breadth(edge)
            loss = abs(support.mean(0)-measured)/h
            alt = abs(support-measured)/h
            axis = 1
        row = _result(grid,loss,alt,pose[i,axis],tolerance)
        if row['angleDeg']*(1 if i%2==0 else -1)<=0:
            row['inspect'].append('wrong direction or repeated front')
        if not row['inspect']:
            seeds[i,axis] = row['angleDeg']
        row['initialDeg'] = seeds[i].round(4).tolist()
        row['initialSource'] = 'landmarks' if row['inspect'] else 'cardinal'
        results[k] = row
    nominal = np.array([[45.,0,0],[-45.,0,0],[0,30.,0],[0,-30.,0]])
    for method, cameras in [('nominal',nominal),('initial',seeds),('face',pose)]:
        errors = predict_held_sites(cameras,cloud,norm)
        for k,err in zip(QUERIES,errors):
            results[k].setdefault('checkPupilSpans',{})[method] = round(float(err),6)
    return dict(frontRearWidthRms=float(np.mean(((widths[0]-widths[1])/breadth)**2)**.5),
                profileWidthRms=float(np.mean(((depths[0]-depths[1])/breadth)**2)**.5),
                checkLandmarks=CHECK, estimates=results)
