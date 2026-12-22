"""One ray geometry per comparison. Use the same height chart and detail readers."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

from h3_sample_review import (read, read_build, BANK, HERE, HEIGHT, digest, frames_for, front, fit)
import h3_digit_fit as contacts
import h3_digit_tracks as tracks
import h3_supported_fit as support
import h3_sensor_height as sensor
import h3_sensor_file as files
from depth.integration import ray_height, fringe
from raster import sample

LABELS = {
    "previous": ("Parallel heights", "Project the previous finger fit at unchanged axial depth into this camera. No new solve."),
    "body": ("Body only", "Solve depth and directions in the fitted camera. Use whole-body maps throughout. The original stamp connects the fingers."),
    "narrow": ("Short reach", "Use the same camera with the five tight windows and the finger splits. Keep local corrections close to the fitted depth over 3 mm."),
    "detail": ("Long reach", "Allow local directions to move the surface over 8 mm. Check the lid edges and the small joints against Short reach."),
    "every": ("All measured", "Use the 3 mm solve. Keep the two disputed patches by the heel and all other original measurements."),
    "shadow": ("Floor normals", "Use the 3 mm solve. Exclude the connected strip whose tight normals match the floor. All omissions count as misses."),
}
CHOICE = "narrow"


def reject_floor(mask, joints, fields, *, degrees=18.):
    """Test a foreground hypothesis where floor shadow touches the toes.

    Estimate the floor direction from the tight sensor outside each foot.
    Require that candidate pixels are connected to air, below the ankle and
    close to the exterior in direction. Leave all source observations intact.
    """
    if not 0<degrees<=25 or mask.dtype!=bool:
        raise ValueError("Check floor threshold or foreground")
    result = mask.copy()
    ankle = int(np.floor(joints[13:15,1].min()))
    if not len(mask)*.5<ankle<len(mask)-1:
        raise ValueError("Unreliable ankle positions")
    for part in ("foot0","foot1"):
        n,_,box = fields[part]
        a,b,c,d = box
        x0,y0,x1,y1 = np.ceil(np.tile(mask.shape[::-1],2)*(np.array(box)/np.tile(fit.SIZE,2))-.5).astype(int)
        y,x = np.mgrid[max(y0,ankle):y1,x0:x1]
        u = ((x+.5)*(fit.SIZE[0]/mask.shape[1])-a)*n.shape[1]/(c-a)-.5
        v = ((y+.5)*(fit.SIZE[1]/mask.shape[0])-b)*n.shape[0]/(d-b)-.5
        local = sample(n,np.stack([u,v],axis=2))
        inside = mask[y,x]
        surrounding = ~inside & ndimage.binary_dilation(inside,iterations=20)
        upward = surrounding & (local[:,:,1]>.6)
        if upward.sum()<128:
            continue
        axis = np.median(local[upward],axis=0)
        axis /= np.linalg.norm(axis)
        cosine = np.einsum("ijk,k->ij",local,axis)
        if np.median(cosine[surrounding])<.95:
            continue
        floor = ndimage.binary_propagation(~inside,mask=~inside|(cosine>np.cos(np.radians(degrees))))
        result[y,x] &= ~floor
    if (result&~mask).any():
        raise ValueError("Expanded foreground")
    return result


def lift(mesh, plane, camera, *, logarithmic):
    """Keep projected XY and lift each vertex along its own camera ray."""
    pixels = plane.project(mesh.xyz)
    if logarithmic:
        pixels[:,2] = ray_height.decode(camera,pixels[:,2])
    return replace(mesh,xyz=camera.unproject(pixels).astype("f").astype(float))


def build(cache, photo, trial, solver, pins, evidence, token, plan, *, methods=None):
    v,camera = photo.view,trial.view.camera
    frame = dict(frames_for(cache,[trial],HEIGHT)[0],used=True)
    prior = read(HERE/"digits-fit.json")
    if prior["samples"]!=token or prior["source"]!=pins["image.png"]:
        raise ValueError("Keep the registered reference and original fields fixed")
    base = read_build(BANK,prior["report"])["front"]["methods"]["fingers"]
    chart,initial,meta = sensor.anchor(cache,photo,camera,solver,token,pins)
    fields = support.detail.directions(solver,plan)
    work = {k:(ray_height.slopes(camera,n,v.z.shape,size=fit.SIZE,box=box)[0],turn,box)
            for k,(n,turn,box) in fields.items()}
    dense = ray_height.slopes(camera,solver.data["normal1536"],v.z.shape)[0]
    detail = SimpleNamespace(folder=solver.folder,data=dict(normal1536=dense))
    hands = list(tracks.windows(solver,v))
    paths = tracks.locate(v,hands)
    fine = ray_height.slopes(camera,tracks.details(v,hands),v.z.shape)[0]
    floor = support.contour.outline(photo,test_floor=True)
    masks = dict.fromkeys(methods or LABELS,floor)
    if "every" in masks:
        masks["every"] = support.contour.outline(photo,test_floor=False)
    if "shadow" in masks:
        masks["shadow"] = reject_floor(floor,photo.joints,fields)

    def transfer():
        row,mesh,marked = front.restore(base)
        if row["glb"]!=prior["methods"]["fingers"]["mesh"]:
            raise ValueError("Different parallel reference")
        z = np.zeros_like(v.z)
        z[floor] = mesh.xyz[:int(floor.sum()),2]
        model = lift(mesh,v.camera,camera,logarithmic=False)
        return model,marked,z,dict(method="previous",chart=base["build"])

    def solve(key,mask):
        fitted = front.geometry(chart,mask,int((chart.valid&~mask).sum()))
        source = replace(photo,view=fitted)
        start = fringe.extend(initial,fitted.normal,mask,fitted.valid,fitted.camera.scale)
        if key=="body":
            model,marked,h,info = fit.source.stamp(source,start,{})
            model,info["contour"] = support.contour.trace(fitted,model,solver.folder)
        else:
            length = .008 if key=="detail" else .003
            model,marked,h,info = support.detail.refine(detail,source,start,work,length=length)
            model,marked,h,contact = contacts.apply(fitted,model,marked,initial,fine,paths,"fingers")
            info.update(contact)
        info.update(method=key,anchor=meta)
        model = lift(model,v.camera,camera,logarithmic=True)
        return model,marked,ray_height.decode(camera,h.astype(float)).astype("f"),info

    deps = dict(code={p.name:digest(p) for p in (Path(__file__),Path(fringe.__file__),
        Path(contacts.__file__),Path(contacts.contact.__file__),Path(contacts.fold.__file__),
        Path(contacts.folds.__file__),Path(tracks.__file__),Path(support.detail.__file__),
        Path(support.contour.__file__),HERE/"h3_photo_rim.py",HERE/"h3_front_margin.py")},
        anchor=meta["key"],samples=token)
    outputs = {}
    for key,mask in masks.items():
        carry = key=="previous"
        signature = dict(base=base["build"],adapter=digest(Path(__file__))) if carry else deps
        fn = transfer if carry else lambda k=key,m=mask:solve(k,m)
        outputs[key] = files.build(cache,trial,frame,pins,evidence["view"],key,LABELS[key],mask,signature,fn)
    return outputs,masks
