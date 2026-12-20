"""Fit rigid cameras without a depth-derived shape and seal one calibration.

Only the original frontal landmarks and four main silhouettes/normal maps
participate in the reference scaffold. Additional views register to it
individually. They cannot change any of the four cameras, foreground masks,
or affine depth coefficients.
"""
from copy import copy
from dataclasses import replace
import json

import numpy as np
from banana import sha
from base import normals, unit
from depth.camera import Camera as Rigid, affine, register
from depth.rays import View, digest, interior
from raster import interp, raster
from . import bundle, camera_fit, metrics, poles
from .anchors import coordinates, frontal
from .observations import all_views
from .project import Camera, calibrate, cameras, correspondences
from .rig import template, Surface
from .volume import solve_volume

MAIN = ('front', 'left', 'rear', 'right')
POLES = ('above', 'below')
NECK_CUT = -2.35  # relative to the pupil span, below the freely moving region


def head_triangles(v,t,span):
    """Keep the entire jaw and upper neck, without inventing a cap.

    Call on the fixed scaffold, once per level of subdivision. In the
    observation domain of these busts the torso is physically absent.
    """
    return t[np.max(v[t,1],axis=1)>NECK_CUT*span]


def cranium(surface,v):
    """HM08's head island for pose only. Projecting the long cut edge of
    the neck through the crown can change the best pose by a whole basin.
    """
    local = np.tile(np.repeat(surface.tag==0,4),2)
    ids,tri = np.unique(surface.tri[local],return_inverse=True)
    return v[ids],tri.reshape(-1,3)


def rigid(cam):
    if cam.vault is not None:
        raise ValueError('Depth comparisons require a rigid camera')
    return Rigid(cam.R,cam.scale,cam.project(np.zeros(3)))


def inputs(folder):
    panels, points, meta = all_views(folder)
    if 'guide' in meta['inputs']:
        raise ValueError('Depth fitting uses only portrait-conditioned sheets')
    if 'portrait' in meta:
        original = camera_fit.original(folder,meta)
        panels['atlasFront'] = panels['front']
        panels['front'] = original
        original.outlineWeight = panels['atlasFront'].outlineWeight = .5
        points = original.points
    elif 'identity' in meta:
        path = folder/'identity.npy'
        if sha(path)!=meta['identity']:
            raise ValueError('Changed portrait landmarks')
        points = np.load(path,allow_pickle=False)
    else:
        raise ValueError('Expected an independent portrait')
    if points.shape!=(478,2) or not np.isfinite(points).all():
        raise ValueError('Invalid portrait landmarks')
    return panels, points, meta


def initial(panels, points, recipe):
    span = recipe['pupilSpanMm']
    p, _, _ = coordinates(points, span)
    # The chosen portrait fixes the facial proportions. A styled portrait
    # may have hair and shoulders. Use the actual bare frontal tile for top.
    front = panels['front']
    _, center, scale = coordinates(front.points, span)
    raw = template(recipe)
    surface = Surface(raw)
    body = frontal(raw, p, (center[1]-front.top)/scale, span)
    cameras(panels,front.points,span,surface.smooth(body),surface.tri,body)
    return body,surface,p


def pole_normals(o,v,t,candidates,span):
    """Disambiguate a near-circular silhouette with an independent normal field.

    All poses are whole-image rigid transforms. Compare on identical source
    pixels among nearby contour hypotheses, in one normal convention. No
    range or fitted geometry enters the choice.
    """
    from .project import normal_field, angular, visible
    best = min(r[0] for r in candidates)
    n = normals(v,t)
    xy = o.cam.project(v)
    bd = raster(xy,t,o.w,o.h)[2]
    facing = n@o.cam.R.T
    normal_field(o,xy,facing,visible(xy,bd,o,facing))
    # A reliable normal constrains change in height over a local patch.
    # Cap outlier angles, including texture edges that are not creases.
    reach = span/4
    options = []
    common = (o.sdf>2)&(unit(o.normal)[:,:,2]>.5)
    for contour,q in candidates:
        if contour>best+reach*.1:
            continue
        cam = Camera(*q)
        hit,bar,_ = raster(cam.project(v),t,o.w,o.h)
        seen = hit>=0
        field = np.zeros_like(o.normal,dtype='f')
        field[seen] = unit(interp(n,t,hit[seen],bar[seen]))@cam.R.T
        options.append((contour,q,field))
    count = int(common.sum())
    if count<.1*o.mask.sum():
        return dict(method='contour only',pixels=count,reason='no shared normal support')
    observed = unit(o.normal[common]*o.signs)
    rows = []
    for contour,q,field in options:
        # A miss leaves a zero vector, hence 90 degrees before clipping.
        angle = angular(observed,field[common])
        diff = float(np.mean(np.minimum(angle,45.)))
        rows.append(dict(pose=q.tolist(),contour=contour,angle=diff,
                         rank=contour+reach*np.radians(diff)))
    chosen = min(rows,key=lambda a:a['rank'])
    o.cam = Camera(*chosen['pose'])
    return dict(method='contour and normal',pixels=count,options=rows,selection=chosen)


def attach(o,body,surface,span):
    """Single secondary camera. Severe elevations often lack facial landmarks."""
    v,t = surface.smooth(body),surface.tri
    if o.name=='front':
        _,center,scale = coordinates(o.points,span)
        o.cam = Camera(*center,scale,0.,0.)
        return dict(method='pupil baseline')
    if o.name in POLES:
        head,faces = cranium(surface,v)
        candidates = []
        pose = poles.fit(o,head,faces,span,body,candidates_out=candidates)
        if not np.isfinite(pose['rank']):
            raise ValueError('Insufficient pole contour support')
        # A seed with fewer than 80 contour samples is not a finite pose.
        pose['basins'] = [[a,b if np.isfinite(b) else None] for a,b in pose['basins']]
        if o.normal is not None and o.points is None:
            # The neck cutoff is a poor *outline*, but its visible outer
            # surface is strong orientation evidence. Without it a low
            # view can match the inside of a hollow skull or the forehead.
            support = head_triangles(v,t,span)
            pose['normalCheck'] = pole_normals(o,v,support,candidates,span)
            pose['normalCheck']['support'] = 'head and neck'
            pose['contourFlags'] = pose['flags']
            pose['flags'] = poles.pitch_flags(o.cam.pitch) + [
                f for f in pose['contourFlags'] if f not in poles.pitch_flags(pose['camera'][4])]
        pose['selectedCamera'] = bundle.vec(o.cam).tolist()
        return dict(method='pole search on HM08 head island',**pose)
    o.refine_pose = True
    diagnostics = {}
    if o.points is not None:
        from scipy.spatial.transform import Rotation
        sites, xy = correspondences(body,o.points)
        pose = register(sites,xy)
        roll,pitch,yaw = Rotation.from_matrix(pose.R).as_euler('ZXY',degrees=True)
        if yaw*o.angles[0]<=0:
            raise ValueError('Repeated front or wrong direction for '+o.name)
        o.angles = (yaw,pitch)
        o.roll_prior = roll
        diagnostics['resection'] = pose.record()
    o.cam = calibrate(o,v,t,body)
    info = bundle.fit_pose(o,body,v,t,normals(v,t),span,bundle.vec(o.cam),steps=5)
    return dict(method='contour and pose',steps=info,**diagnostics)


def scaffold(panels,points,recipe):
    """Registration is independent of every range sample, including the portrait."""
    span = recipe['pupilSpanMm']
    ring = {k:copy(panels[k]) for k in MAIN}
    for o in ring.values():
        o.depth = None
        o.refine_pose = True
    body,surface,p = initial(ring,points,recipe)
    info = dict(labels={k:list(o.angles) for k,o in panels.items()},
                initial={k:bundle.vec(o.cam).tolist() for k,o in ring.items()}, iterations=[], auxiliary={})
    if 'atlasFront' in panels:
        o = ring['atlasFront'] = copy(panels['atlasFront'])
        o.depth = None
        attach(o,body,surface,span)
    priors = bundle.priors(ring)
    metrics.measure(ring,surface.smooth(body),surface.tri)
    for spacing,iters in ((.66,3),(.47,3),(.35,2)):
        body,steps = solve_volume(body,surface,ring,span,[(spacing,iters)],planes=True)
        fits = bundle.resection(ring,body,surface,span,priors,steps=2)
        info['iterations'].append(dict(spacing=spacing,contours=steps,resection=fits))
    for k,o in panels.items():
        if k in ring:
            o.cam = ring[k].cam
        else:
            c = copy(o)
            c.depth = None
            info['auxiliary'][k] = attach(c,body,surface,span)
            o.cam = c.cam
    return body,surface,p,info


def calibrate_range(o,v,t,n,span):
    """An affine map per image, sampled on the depth-blind scaffold at pixel centres."""
    if o.depth is None:
        raise ValueError('No registered depth for '+o.name)
    cam = rigid(o.cam)
    hit,bar,z = raster(cam.project(v),t,o.w,o.h)
    # Use a regular grid in model space. Avoid grazing rays and the truncated
    # neck. This is a calibration support only, not the evaluation mask.
    spacing = max(1,round(span*cam.scale/48))
    y,x = np.where(((hit>=0)&(o.sdf>4))[::spacing,::spacing])
    y,x = y*spacing,x*spacing
    i,j = hit[y,x],bar[y,x]
    p = interp(v,t,i,j)
    nz = unit(interp(n,t,i,j)) @ cam.R[2]
    selected = (nz>.5)&(p[:,1]>-1.7*span)&(bundle.weights(p,o.confidence,span)>.5)
    y,x = y[selected],x[selected]
    fit = affine(o.depth[y,x],z[y,x])
    fit.update(grid=spacing,support=digest(np.stack([x,y])),rawDigest=digest(o.depth))
    return fit


def prepare(folder, destination):
    panels,points,meta = inputs(folder)
    recipe = meta['recipe']
    span = recipe['pupilSpanMm']
    body,surface,p,diagnostics = scaffold(panels,points,recipe)
    v = surface.smooth(body)
    t = head_triangles(v,surface.tri,span)
    n = normals(v,t)
    # Use the same convention for the entirety of a normal field.
    for o in panels.values():
        if o.normal is not None:
            from .project import normal_field
            pos = o.cam.project(v)
            _,_,d = raster(pos,t,o.w,o.h)
            from .project import visible
            view = n@o.cam.R.T
            use = visible(pos,d,o,view)
            if not np.any(use):
                raise ValueError('No normal orientation support for '+o.name)
            normal_field(o,pos,view,use)
    manifest = {}
    for k,o in panels.items():
        manifest[k] = dict(pose=bundle.vec(o.cam).tolist(),camera=rigid(o.cam).record(),
            normalSigns=getattr(o,'signs',None),calibration=calibrate_range(o,v,t,n,span),
            silhouette=digest(o.mask),size=[o.w,o.h],fieldIoU=o.ious)
    destination.mkdir(parents=True,exist_ok=True)
    file = destination/'scaffold.npz'
    np.savez(file,body=body,p=p,points=points)
    report = dict(version=2,inputs=meta['inputs'],review=meta['review'],outlineOnly=meta['outlineOnly'],
        neckCut=NECK_CUT,comparisonTriangles=digest(t),
        pack=sha(folder/'source.json'),reference=sha(file),span=span,jawConfidence=meta['jawConfidence'],
        process=diagnostics,views=manifest)
    (destination/'cameras.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def load(folder,destination):
    report = json.loads((destination/'cameras.json').read_text())
    file = destination/'scaffold.npz'
    if report['pack']!=sha(folder/'source.json') or report['reference']!=sha(file):
        raise ValueError('Different observation or camera scaffold')
    panels,points,meta = inputs(folder)
    for key,o in panels.items():
        record = report['views'][key]
        o.cam = Camera(*record['pose'])
        if (record['calibration']['rawDigest']!=digest(o.depth) or record['silhouette']!=digest(o.mask)
                or rigid(o.cam).record()!=record['camera']):
            raise ValueError('Different observations or camera for '+key)
        if record['normalSigns'] is not None:
            o.signs = record['normalSigns']
    with np.load(file, allow_pickle=False) as data:
        if not np.array_equal(points,data['points']):
            raise ValueError('Different landmark frame')
        # Match initial() exactly. Surface chooses its subdivision support by
        # height. Repeating that choice after fitting can renumber retained
        # triangles even when only geometry below the neck cut moved.
        s = Surface(template(meta['recipe']))
        triangles = head_triangles(s.smooth(data['body']),s.tri,report['span'])
        if report['neckCut']!=NECK_CUT or digest(triangles)!=report['comparisonTriangles']:
            raise ValueError('Different observation cut')
        return data['body'],data['p'],points,panels,report


def metric_view(key,o,record,*,weight=1.,confidence=None):
    spec = record['calibration']
    z = (o.depth*spec['scale']+spec['bias']).astype('f')
    normal = None if o.normal is None else unit(o.normal*np.float32(o.signs))
    return View(key,rigid(o.cam),z,interior(o.mask,2),normal,weight,confidence,
                foreground=o.mask.copy())


class NativeRays:
    """Stream native depth and normal arrays one camera at a time.

    Interpolate only the prior confidence, using the exact quarter-size
    packing convention. The reference values never move between pixels.
    """
    def __init__(self,views,folder,calibration,use_depth):
        self.views = views
        self.folder = folder
        self.use_depth = use_depth
        self.record = json.loads((folder/'registration.json').read_text())
        if self.record['calibration']!=sha(calibration/'cameras.json'):
            raise ValueError('Native data belong to different cameras')

    def __iter__(self):
        import cv2
        from turnaround.fields import measurement
        for view in self.views:
            native = measurement(self.folder,view.name,self.record,normals=True)
            if native.camera.record()!=view.camera.resample(4.).record():
                raise ValueError('Different native and packed pixel frames')
            def lift(a):
                if a is None:
                    return None
                return cv2.warpAffine(a,np.float32([[.25,0,-.375],[0,.25,-.375]]),native.z.shape[::-1],
                        flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).clip(0,1)
            yield replace(native,weight=view.weight,confidence=lift(view.confidence),
                          range_confidence=lift(view.range_confidence),
                          z=native.z if self.use_depth else np.zeros_like(native.z))
