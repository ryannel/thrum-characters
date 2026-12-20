"""Orthographic bundle adjustment for generated views.

The frontal pupil frame fixes the gauge. Each other camera has a rigid
orientation, a single magnification and a translation. Re-establish visibility
after each nonlinear step. Depth units are independent across panels.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from base import unit, normals, ramp
from multifit import depth_scale
from raster import interp
from .project import Camera, correspondences, normal_field, outline


def guided_angles(panels):
    # The physical camera moves opposite to the object's yaw in project.py.
    # Signed angles on either side of the rear need a continuous branch.
    from turnaround.rig import VIEWS
    for view in VIEWS:
        if view.name in panels:
            yaw = (180-view.azimuth)%360-180
            panels[view.name].angles = (180 if yaw == -180 else yaw, view.elevation)
            panels[view.name].guided = True


def vec(camera):
    return np.array([camera.x, camera.y, camera.scale, camera.yaw, camera.pitch, camera.roll])


def priors(panels):
    """Pool scale only if two independent nose-to-crown baselines agree
    with the front span. Avoid biasing the tilt with neck cut length."""
    result = {k:vec(o.cam) for k,o in panels.items()}
    front = panels['front']
    if not getattr(front,'guided',False):
        return result
    scales = [result[k][2] for k in ('left','front','right')]
    shared = np.median(scales)
    if np.ptp(scales)/shared <= .04:
        for k,o in panels.items():
            if k != 'front':
                result[k][2] = shared
                if o.angles[1] == 0:
                    result[k][1] = o.top+(front.cam.y-front.top)*shared/front.cam.scale
                o.common_scale = True
    return result


def lookup(field, xy):
    # cv2.remap quantises the subpixel position. Use continuous bilinear
    # sampling for the finite-difference Jacobian of pose.
    coords = xy[:,1::-1].T
    return map_coordinates(field, coords, order=1, mode='nearest', output=float)


def weights(pts, confidence, span):
    x,y,z = pts.T/span
    return 1-(1-confidence)*ramp(-.63,-1.03,y)*ramp(-1.45,-.5,z)


def depth_planes(o, v, t, n, buffer, area, span):
    """Linearise point-to-plane distance at each visible surface sample.

    Fit per-camera range and intercept on a regular pixel grid so the number
    of vertices around the mouth cannot bias the implied skull thickness.
    Convert a ray residual to signed distance via the measured incidence.
    """
    from .project import angular, visible
    from raster import sample
    if o.depth is None:
        return
    p,_ = samples(o,v,t,n,buffer,span)
    if len(p)<100:
        return
    camera = o.cam
    cal = camera.project(p[weights(p,o.confidence,span)>.5])
    if len(cal)<100:
        return
    a,b,conf = depth_scale(lookup(o.depth,cal),cal[:,2])
    if conf <= 0:
        return
    pos,_,_,z = buffer
    view = camera.normals(v,n)
    good = visible(pos,z,o,view)&(v[:,1]>-1.95*span)
    weight = good*ramp(.36,.8,view[:,2])*weights(v,o.confidence,span)
    plane = view
    if o.normal is not None:
        obs = normal_field(o,pos,view,good)
        quality = ramp(65,20,angular(obs,view))*ramp(.15,.55,obs[:,2])
        plane = unit(view + quality[:,None]*obs)
        weight *= .35+.65*quality
    err = (sample(o.depth,pos[:,:2])*a+b-pos[:,2])*plane[:,2]
    strength = weight*area*conf/(1+(err/(.075*span))**2)
    i = np.flatnonzero(strength>.005)
    if not len(i):
        return
    data = dict(depthConfidence=float(conf), rangeScale=float(a), offset=float(b),
                samples=len(i), medianPlaneMm=float(np.median(abs(err[i]))))
    return i,camera.pull(v[i],plane[i]@camera.R),np.clip(err[i],-.12*span,.12*span),strength[i],data


def samples(o, v, t, n, buffer, span):
    _, hit, bar, _ = buffer
    # Screen-uniform density stops the dense lip and eye topology from
    # redefining a wide shot. Omit contours and grazing triangles.
    step = max(3, round(o.cam.scale*span/12))
    y,x = np.where(((hit >= 0) & (o.sdf > 5))[::step,::step])
    y,x = y*step,x*step
    p = interp(v,t,hit[y,x],bar[y,x])
    normal = unit(interp(n,t,hit[y,x],bar[y,x]))
    if o.cam.vault:
        normal=unit(o.cam.pull(p,normal,True))
    valid = (normal@o.cam.R[2] > .55) & (p[:,1] > -1.65*span)
    return p[valid], normal[valid]


def fit_pose(o, body, v, t, n, span, prior, steps=2):
    """Alternate visibility and bounded robust pose resection.

    The relative count of samples is bounded per channel. A thick beard or
    occluded cheek cannot become a high-confidence depth landmark.
    """
    if o.name == 'front':
        return []
    yaw, pitch = o.angles
    prior = prior.copy()
    prior[3:] = yaw, pitch, getattr(o,'roll_prior',0.)
    marked = o.points is not None
    if marked:
        sites, xy = correspondences(body, o.points)
        reliability = np.sqrt(weights(sites, o.confidence, span))[:,None]
    px = prior[2]
    bound = np.array([.48*px*span,.44*px*span,.20*px,
                      18. if marked else 10., 17. if pitch else 8., 7.])
    if abs(yaw) == 180:
        bound[3] = 5.
    if getattr(o,'refine_pose',False):
        # Half a compass interval either side of uncertain rear obliques.
        # Landmarked views can move a whole interval. Do not penalise a
        # miss relative to a requested pose when a measured seed exists.
        if marked:
            bound[3:] = 45.,35.,15.
        elif o.name in ('left135','right135'):
            bound[3:] = 22.5,12.,10.
    history = []
    for _ in range(steps):
        _, line, _, _, buf = outline(o,v,t)
        line = line[line[:,1] > -1.58*span]
        if len(line) < 80:
            raise ValueError('Insufficient contour support for '+o.name)
        line = line[::max(1,len(line)//240)]
        edge_weight = np.sqrt(weights(line,o.confidence,span))
        p, norm = samples(o,v,t,n,buf,span)
        uv = o.cam.project(p)
        conf = 0.
        use = len(p) >= 100
        if use and o.depth is not None:
            a,b,conf = depth_scale(lookup(o.depth,uv),uv[:,2])
        use_normals = use and o.normal is not None
        if use_normals and not hasattr(o,'signs'):
            normal_field(o,uv,norm@o.cam.R.T,np.ones(len(p),bool))
        if use:
            weight = np.sqrt(weights(p,o.confidence,span)*len(line)/len(p))

        def residual(q):
            cam = Camera(*q,vault=o.cam.vault)
            edge = (lookup(o.sdf,cam.project(line))-.8)/px
            regular = (q-prior)/bound * [6,6,9,13,13,12]
            if getattr(o,'common_scale',False):
                # Use units comparable to projected motion at the edge
                # of the head. Robust loss acts per sample, so one giant
                # residual would saturate and lose this scale constraint.
                regular = np.tile((q-prior)/bound *
                                  [1.5, 2 if pitch else 16, 20, 3, 2 if pitch else 6, 8],64)
            terms = [edge*edge_weight, regular]
            if marked:
                diff = (cam.project(sites)[:,:2]-xy)/px
                terms.append((diff*reliability).ravel()*np.sqrt(len(line)/diff.size))
            if use:
                pos = cam.project(p)
                if conf > 0:
                    err = a*lookup(o.depth,pos)+b-pos[:,2]
                    terms.append(weight*np.sqrt(conf)*.33*err)
                if use_normals:
                    obs = unit(np.column_stack([lookup(c,pos) for c in o.normal.transpose(2,0,1)]))*o.signs
                    terms.append((weight[:,None]*(norm@cam.R.T-obs)*(.16*span)).ravel())
            return np.concatenate(terms)

        initial = np.clip(vec(o.cam),prior-bound,prior+bound)
        fit = least_squares(residual, initial, bounds=(prior-bound,prior+bound), x_scale=bound,
                            loss='soft_l1', f_scale=.035*span, max_nfev=12)
        o.cam = Camera(*fit.x,vault=o.cam.vault)
        history.append(dict(camera=fit.x.tolist(), samples=len(p), depthConfidence=float(conf),
                            signal='landmarks+surface' if marked else 'surface',
                            constrained=bool(np.any(fit.active_mask)), cost=float(fit.cost)))
    return history


def resection(panels, body, surface, span, priors, steps=2):
    v = surface.smooth(body)
    n = normals(v, surface.tri)
    return {k:fit_pose(o,body,v,surface.tri,n,span,priors[k],steps)
            for k,o in panels.items() if k != 'front'}
