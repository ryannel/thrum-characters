"""Join the calibrated views without changing the step-by-step baseline."""
from pathlib import Path
import numpy as np
from run_pair import decoded, CACHE, read, save, inputs, measurement
from third import lens, ORDER, complete
from low_view import eye_guard
from depth.shell.field import Exposure, field
from depth.shell.surface import exterior, topology, normals
from depth.palette import reliable
from depth.section import raster_camera


def exposures(s, card, *, pilot=False):
    if s.raw["inputs"]["sheet"] != card["sheet"]:
        raise ValueError("References and surface disagree")
    if not pilot and tuple(card["used"]) != ORDER:
        raise ValueError("Finish the full camera sequence first")
    front = lens(card["cameras"]["front"])
    for key in ORDER:
        camera = lens(card["cameras"][key]) if key in card["cameras"] else s.camera(key)
        if pilot and key not in card["used"]:
            pose = CACHE / ("turn"+str(1+ORDER.index(key))+"-pose.json")
            camera = lens(read(pose)["camera"]) if pose.exists() else s.camera(key)
        d = decoded(s,key)
        domain = s.domain(key)[0]
        z = complete(d["z"], d["mask"], domain)
        if key == "front":
            guard = eye_guard(s,front,z)
        raw = measurement(s.native, key, s.raw, normals=True)
        change = card.get("overrides", {}).get(key)
        if change:
            from bearing import integrated
            updated = integrated(s, key, d["raw"], raw.valid, d["mask"], change)
            z = complete(updated, d["mask"], domain)
        use = domain & reliable(d["raw"],raw.valid)
        if key == "below":
            use &= ~guard.protected(camera,domain.shape)
        yield Exposure(key, camera, domain, np.float32(z), raw.normal, use,
                       gain=1.6 if key == "front" else 1.,
                       silhouette=key not in {"above", "below"})


def initial(s, card, step=0.016, *, pilot=False, blur=0.9, close=0, **kw):
    size = s.fixture.span
    cameras = list(exposures(s,card,pilot=pilot))
    print("Cameras",[(e.name,int(e.valid.sum())) for e in cameras])
    scale = step * size
    values, start = field(cameras, scale, size, **kw)
    print("Level set",start,scale,values.shape)
    xyz, tri = exterior(values,start,scale,blur=blur,close=close)
    meta = topology(xyz,tri)
    print("Topology",meta)
    return (xyz, tri), cameras


def quick(cameras,v,t):
    from depth.registration import distance
    from raster import interp
    from base import unit
    from depth.inspection import angle
    n = normals(v,t)
    stats={}
    for e in cameras:
        c = e.camera
        w,h=e.domain.shape[::-1]
        hit,bc,d=raster_camera(c,c.project(v),t,w,h)
        common = (hit>=0) & e.valid
        y,x = np.nonzero(common)
        p = (y[::7],x[::7])
        r = (d-e.z)[p]
        a = angle((unit(interp(n,t,hit[p],bc[p]))@c.R.T)[None],e.normal[p][None])[0]
        excess = int(np.sum((hit>=0) & ~e.domain))
        missing = int(np.sum(e.domain & (hit<0)))
        q=lambda a:np.round(np.percentile(a,[50,95]),2).tolist()
        rim=(hit>=0) ^ e.domain
        stats[e.name]=dict(missing=missing,excess=excess,depth=q(abs(r)),signed=float(np.median(r)),geometric=q(a))
        print(e.name,missing,excess,q(abs(r)),round(float(np.median(r)),2),q(a))
    return stats


def stage_preview(s, cameras, v, t, *, stage, label, n=None):
    """Offer the exact triangulation under /work only. Leave the live sequence intact."""
    from checkpoint import export
    from locked import unpack
    from datetime import datetime, timezone
    from publish_step import WEB
    doc=read(WEB/"steps.json")
    if doc["sheet"] != s.raw["inputs"]["sheet"]:
        raise ValueError("Check capture selection")
    f = cameras[0].camera
    supplied=n is not None
    if n is None:
        n = normals(v,t)
    codes=np.uint8(np.clip(np.rint((n@f.R.T)*[-127.5,127.5,127.5]+127.5),0,255))
    card=export((f.project(v),t,codes))
    q,faces,rgb=unpack(card)
    err = np.abs(f.unproject(q)-v).max()
    if err>1.e-5*s.fixture.span or not np.array_equal(faces,t) or not np.array_equal(rgb,codes):
        raise ValueError("Preview data changed")
    if not topology(f.unproject(q),faces)["closed"]:
        raise ValueError("Open preview surface")
    card.update(title=label,description=("Experimental surface · " + str(stage) +
                " registered cameras. Remaining views use provisional positions. " +
                ("Single fused normal per vertex." if supplied else "Normals are computed on the triangles.")),
                sheet=doc["sheet"],stage=len(cameras),used=[e.name for e in cameras],
                cameras={e.name:e.camera.record() for e in cameras})
    doc.update(steps=[card],current="Surface test · Provisional",active=False,
               updated=datetime.now(timezone.utc).isoformat())
    dest=WEB/"work-steps.json"
    tmp=dest.with_suffix(".tmp")
    save(tmp,doc)
    tmp.replace(dest)
    print("Workbench",card["key"],"drift",err)
    return card


def use_calibration(s, cameras, data):
    from dataclasses import replace
    guard=eye_guard(s,cameras[0].camera,cameras[0].z)
    result=[]
    for e in cameras:
        c=lens(data["cameras"][e.name])
        support=e.valid
        if e.name=="below":
            support=support & ~guard.protected(c,support.shape)
        result.append(replace(e,camera=c,valid=support))
    return result

