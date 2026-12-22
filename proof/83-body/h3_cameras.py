"""One front and one incoming observation at a time. No fit to future views."""
from dataclasses import dataclass, replace
import cv2
import numpy as np

from h3_angles import bilateral, rotation_check, range_axes
from h3_body import DIM, RAW, describe, read_view, orbit, Camera, View
from h3_colour import broad
from h3_outline import silhouette
from depth import registration, relief
from sculpt.sequence import front_camera, complete


@dataclass(frozen=True)
class Reading:
    view: View
    rgb: np.ndarray
    joints: np.ndarray
    meta: dict


def read_photo(job, pins, span, name=None, *, factor=1):
    from h3_local_relief import resample
    spec = dict(describe(job,pins),span=span)
    view,rgb,meta = read_view(spec)
    mask = silhouette(rgb)
    y,x = np.where(mask)
    if min(x.min(),y.min(),len(mask)-1-y.max(),mask.shape[1]-1-x.max()) < 2:
        raise ValueError("Check clipped figure in " + job)
    with np.load(RAW/job/'fields.npz',allow_pickle=False) as data:
        joints = data["pose"]*np.array([*DIM,1.])
        axes = range_axes(data['pointmap'],data['pose'])
    valid = mask & view.valid
    meta.update(pointAxes=axes,span=span,inside=int(mask.sum()),usable=int(valid.sum()),
                colourHeight=int(np.ptp(y)))
    cam = Camera(view.camera.R,np.ptp(y)/span,[(x.max()+x.min())*.5,(y.max()+y.min())*.5,0.])
    view = replace(view,name=name or view.name,foreground=mask,valid=valid,camera=cam)
    return resample(Reading(view,rgb,joints,meta),factor)


def prepare_front(photo):
    if photo.meta["angle"]!=[0,0]:
        raise ValueError("The first observation must be frontal")
    return replace(photo,view=front_camera(photo.view))


PAIRS = np.array([5,6,7,8,9,10,11,12,13,14,62,41])


def centres(first):
    """Approximate joint depths for camera initialisation, never mesh vertices.

    The centre of a locally round limb is one image radius behind its
    nearest surface. Resist an overestimate where limbs join the torso.
    """
    v = first.view
    z,_ = complete(v)
    xy = first.joints[PAIRS,:2]
    x,y = np.rint(xy).astype(int).T
    dist = cv2.distanceTransform(v.foreground.astype('uint8'),cv2.DIST_L2,5)
    # A cached camera has a Python float scale. Fresh registration can
    # supply a NumPy scalar. Do not let weak promotion change the radius.
    radius = np.minimum(dist[y,x].astype(np.float64)/v.camera.scale,.065*first.meta["span"])
    return v.camera.unproject(np.c_[xy,z[y,x]-radius])


def residuals(cam, xyz, pixels):
    dist = np.linalg.norm(cam.project(xyz)[:,:2]-pixels,axis=1)
    return dict(median=float(np.median(dist)),maximum=float(dist.max()))


def initialise(first, photo):
    """A frozen camera measured only against the original front.

    Each depth image has a free origin. The gauge is fixed at the median
    visible projection of the estimated joint centres plus local front
    radii. Do not treat this estimate as independent metric evidence.
    """
    a,b = first.joints,photo.joints
    target = photo.meta['angle']
    turn = rotation_check(a/first.meta.get('sampleFactor',1),b)
    angles = bilateral(a,b)
    yaw,pitch = angles["yaw"],angles["pitch"]
    if abs(target[0]) in (0,180) and abs(target[1])<1:
        yaw,pitch = target
    if yaw is None or abs((yaw-target[0]+180)%360-180)>23 or abs(pitch-target[1])>12:
        raise ValueError(f'Unresolved camera for {photo.view.name} {target} {angles}')
    if turn["status"] in ("Head only","Body only"):
        raise ValueError("Pose split in "+photo.view.name)
    rotation = orbit(yaw,pitch)
    def height(p):
        return float((p[13:15,1]-p[5:7,1]).mean())
    scale = first.view.camera.scale*height(b)/height(a)/np.cos(np.radians(pitch))
    xyz = centres(first)
    pixels = b[PAIRS,:2]
    # The shoulders and hips are the most useful centres when the stance changes.
    delta = pixels - (xyz@rotation[:2].T)*[scale,-scale]
    offset = np.median(delta,axis=0)
    v = photo.view
    x,y = np.rint(pixels).astype(int).T
    keep = v.valid[y,x]
    if keep.sum()<4:
        raise ValueError('Too few visible landmarks for '+v.name)
    # Use the range closest to the camera in each projected joint pair in profile.
    zf,_ = complete(first.view)
    u,w = np.rint(a[PAIRS,:2]).astype(int).T
    radius = zf[w,u] - xyz[:,2]
    expected = xyz@rotation[2]+radius
    if abs(np.cos(np.radians(yaw)))<.24:
        expected = np.repeat(expected.reshape(-1,2).max(1),2)
    raw = v.z
    axes = photo.meta['pointAxes']
    coeff = 0.
    if abs(pitch)>12 and axes and axes["pitch"] is not None:
        # Relieve persistent monocular tilt along the long axis. Preserve
        # raw values for evaluation and record this one-plane correction.
        coeff = np.tan(np.radians(pitch))-np.tan(np.radians(axes["pitch"]))
    corrected = raw+((offset[1]-np.arange(len(raw))[:,None])/scale)*coeff
    dz = np.median((corrected[y,x]-expected)[keep])
    cam = Camera(rotation,scale,[*offset,dz])
    prior = dict(joints=angles,rotation=turn,initial=cam.record(),slope=float(coeff),
                 anchors=residuals(cam,xyz,pixels))
    return replace(photo,view=replace(v,camera=cam),meta=dict(photo.meta,**prior))


def working_view(photo, length, *, mute=True):
    """Keep the original fields and the screened estimate as separate records."""
    v = photo.view
    z,n = broad(photo.rgb,v) if mute else (v.z,v.normal)
    if photo.meta.get("local"):
        from h3_local_relief import local_normals
        n,_ = local_normals(photo,n)
    slope = photo.meta.get("slope",0.)
    offset = photo.meta.get("initial",v.camera.record())
    if slope:
        z = z + slope*(offset["offset"][1]-np.arange(len(z))[:,None])/offset["scale"]
    if length:
        # A JSON round trip converts np.float64 to Python float. NumPy's
        # weak scalar promotion otherwise changes the FFT result by one ulp
        # and tied half-pixel hits may pick a different triangle on replay.
        z = relief.integrate(z,n,v.valid,np.float64(v.camera.scale),length,edge_scale=.013)
    return replace(v,z=np.where(v.valid,z,0).astype("f"),normal=n)


def refine(first, photo, seq, working):
    """Head solver camera fit on the current accepted surface only."""
    z,n = complete(working)
    v = photo.view
    xyz = centres(first)
    pixels = photo.joints[PAIRS,:2]
    try:
        candidate,trace = registration.align(seq.front,seq.mesh,v.camera,v.foreground,n,z,seq.span,
            passes=(.022,.010,.005),no=.38,range_sigma=.03,boundary=.015,angle=4.,
            upper=.04,free=.025,peak=.022,prior=2.)
    except ValueError as exc:
        if "Insufficient independent overlap" not in str(exc):
            raise
        return replace(photo,meta=dict(photo.meta,fit=str(exc)))
    actual = residuals(candidate,xyz,pixels)
    move = np.asarray(trace[-1]["params"])
    reason = "accepted"
    if np.max(np.abs(move[:3]))>5 or actual["median"]>photo.meta["anchors"]["median"]+3:
        reason = "joint or rotation limit"
    if abs(move[-1])>.07:
        reason = "depth origin limit"
    info = dict(fit=reason,alignment=trace,proposed=actual)
    fitted = candidate if reason=="accepted" else v.camera
    return replace(photo,view=replace(v,camera=fitted),meta=dict(photo.meta,**info))

def corroborate(first, photo, seq, working):
    """Fit only the new sensor against all older sensors on the head solver.

    Require agreement on independent samples. An opposing view can have so
    little shared area that it cannot constrain the camera independently.
    """
    from depth.shell import field, calibrate
    v = photo.view
    def exposure(frame):
        return field.Exposure(frame.name,frame.camera,frame.foreground,frame.z,frame.normal,frame.valid)
    frames = [exposure(f) for f in [*seq.views,working]]
    try:
        out,report = calibrate.bundle(frames,.52,fixed=len(frames)-1,
            schedule=((.029,3,4),(.017,4,4)),strength=.035)
    except ValueError as exc:
        if 'independent sensor support' not in str(exc):
            raise
        return replace(photo,meta=dict(photo.meta,fit=str(exc)))
    if not all(a is b for a,b in zip(frames[:-1],out[:-1],strict=True)):
        raise ValueError("A previous camera was adjusted")
    before,after = (report[k][v.name] for k in ('before','after'))
    fit = out[-1].camera
    actual = residuals(fit,centres(first),photo.joints[PAIRS,:2])
    motion = np.array(report['changes'][-1])
    reason = "accepted"
    if min(before['covered'],after['covered'])<24 or after['covered']<.85*before['covered']:
        reason = "insufficient shared support"
    elif (after['depth'][0]>before['depth'][0] or after['outside']>before['outside']*1.1+2 or
          after['normal'][0]>before['normal'][0]+3):
        reason = "cross-camera regression"
    elif (np.max(np.abs(motion[:3]))>np.deg2rad(7) or abs(motion[3])>.045 or
          actual["median"]>photo.meta["anchors"]["median"]+9 or abs(motion[-1])*.52>.065):
        reason = "pose limit"
    info = dict(fit=reason,proposed=actual,corroboration=dict(count=len(frames)-1,
        before=before,after=after,motion=motion.tolist(),proposed=fit.record()))
    return replace(photo,view=replace(v,camera=fit if reason=="accepted" else v.camera),
                   meta=dict(photo.meta,**info))
