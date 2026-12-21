"""Render a guide for H3 camera conditioning only.

Use --standard for the stock HM08 body. Earlier diagrams reprojected three
observations. Neither is a shape or texture input to the sequential fit.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from h3_body import (HERE, RAW, VIEWS, Camera, orbit, describe, read, read_view,
                     digest, pigment, broad, hull)
from raster import raster


def scan(cast, pins):
    readings = []
    for role, view in (("front","front"), ("profile","right"), ("rear","rear")):
        ref = cast[role]
        if ref["sha256"] != pins[ref["job"]]["image.png"]:
            raise ValueError("Check approved "+role)
        spec = describe(ref["job"],pins)
        if spec["angle"]!=list(VIEWS[view]):
            raise ValueError("Check camera "+role)
        readings.append(read_view(dict(spec,span=cast["heightMetres"])))
    return readings


def volume(readings, step=.0035):
    """Estimate a bracket along the front rays in metres, then contour it.

    The centre line and thickness come from the side silhouette at the
    corresponding height. The two opposing predictions vary within a row.
    A distance bound keeps slender parts from extruding across the full
    width of a profile. No rig, body parts or human template are supplied.
    """
    (front,_,_), (side,_,_), _ = readings
    h,w=front.z.shape
    yy,xx=np.indices((h,w))
    origin=front.camera.unproject(np.stack((xx,yy,xx*0),axis=-1))
    near=[]
    for v,rgb,_ in readings[::2]:
        z,_=broad(rgb,v)
        idx=ndimage.distance_transform_edt(~v.valid,return_distances=False,return_indices=True)
        uv=v.camera.project(origin)[...,:2].astype("f")
        # A weak-perspective side supplies the z limits, positive towards the front.
        s=side.foreground
        edge=(s.shape[1]-1-s[:,::-1].argmax(1) if v is front else s.argmax(1))
        signed=1 if v is front else -1
        edge=(edge-side.camera.offset[0])*signed/side.camera.scale
        valid=s.any(axis=1)
        row=side.camera.project(origin[:,0])[:,1]
        bound=np.interp(row,np.where(valid)[0],edge[valid])
        a=cv2.remap(z[tuple(idx)],uv,None,cv2.INTER_LINEAR)
        # A fingertip crossing the profile must not move every ray of that
        # row. Only a slowly varying difference in depth gauge is observable.
        use=front.foreground & (np.abs(origin[:,:,0])<.13*front.z.shape[0]/front.camera.scale)
        highest=np.max(np.where(use,a,-1),axis=1)
        keep=use.any(1)
        residual=np.interp(np.arange(h),np.where(keep)[0],(bound-highest)[keep])
        offset=ndimage.gaussian_filter1d(ndimage.median_filter(residual,53),36.)
        near.append(ndimage.gaussian_filter(a+offset[:,None],1.6))
    centre=ndimage.gaussian_filter((near[0]-near[1])*.5,2.4)
    span=np.maximum((near[0]+near[1])*.5,step)
    dist=cv2.distanceTransform(front.foreground.astype("uint8"),cv2.DIST_L2,5)/front.camera.scale
    thick=np.minimum(span,np.sqrt(dist*np.maximum(.04,2.2*span)))
    outer=ndimage.gaussian_filter(centre+thick,1.)
    inner=ndimage.gaussian_filter(centre-thick,1.)
    cx,cy=front.camera.offset[:2]
    d=front.camera.scale*step
    x=np.arange(-round(w/(2*d)),round(w/(2*d))+1,dtype="f")*step
    y=np.arange(-round(h/(2*d)),round(h/(2*d))+1,dtype="f")*step
    z=np.arange(-round(.4/step),round(.4/step)+1,dtype="f")*step
    grid=np.stack(np.meshgrid(x*front.camera.scale+cx,-y*front.camera.scale+cy,indexing="ij"),axis=-1).astype("f")
    def at(m):
        return cv2.remap(m.astype("f"),grid,None,cv2.INTER_LINEAR)[:,:,None]
    field=np.minimum(at(outer)-z,z-at(inner))
    np.minimum(field,at(dist)-step*.23,out=field)
    return hull.extract((x,y,z),ndimage.gaussian_filter(field,.8),step,smooth=3,min_voxels=14)[0]


def standard_body():
    """Unmodified MakeHuman HM08 body group, excluding rig helpers."""
    import base
    from sculpt.surface import Surface
    v,_,q,_,groups = base.obj(base.T/'base.obj')
    ids,faces = np.unique(q[groups["body"]],return_inverse=True)
    return Surface(v[ids],base.triangles(faces.reshape(-1,4)),np.ones(len(ids)))


def guide(mesh,readings,view,width=768,*,grey=False):
    """Encode the measured framing, normals and coverage as a flat diagram."""
    height=width*3//2
    R=orbit(*VIEWS[view])
    q=mesh.xyz@R.T
    scale=min(.925*height/np.ptp(q[:,1]),.92*width/np.ptp(q[:,0]))
    centre=(q.min(0)+q.max(0))/2
    cam=Camera(R,scale,[width/2-centre[0]*scale,height/2+centre[1]*scale,0])
    hit,_,depth=raster(cam.project(mesh.xyz),mesh.faces,width,height)
    y,x=np.nonzero(hit>=0)
    pts=cam.unproject(np.c_[x,y,depth[y,x]])
    directions=mesh.axes()[mesh.faces[hit[y,x]]].mean(axis=1)
    tone=145+directions@(np.array([-.24,.38,.77])@R)*64.
    canvas=np.full((height,width,3),245,"uint8")
    if grey:
        # Pose only. No painted labels in the camera condition. Opaque
        # coverage remains required in the photograph and its appearance guide.
        canvas[y,x]=tone[:,None].astype("uint8")
        return Image.fromarray(canvas)
    ink=np.zeros(len(y),bool)
    for v,rgb,_ in readings[::2]:
        xy=v.camera.project(pts)[:,:2]
        i,j=np.rint(xy).astype(int).T
        label=cv2.dilate(pigment(rgb).astype("uint8"),np.ones((7,7),"uint8"))
        ink|=(label[j,i]>0)&(directions@v.camera.R[2]>-.10)
    canvas[y,x]=(tone[:,None]*np.where(ink[:,None], [.17,.39,1.], [1.,.98,.97])).astype("uint8")
    return Image.fromarray(canvas)


def create(views,output,cast,pins,*,standard=False):
    import re
    if not re.fullmatch(r"[a-z][a-z0-9]{0,15}",cast['id']):
        raise ValueError("Invalid character name")
    readings=[] if standard else scan(cast,pins)
    mesh=standard_body() if standard else volume(readings)
    output.mkdir(parents=True,exist_ok=True)
    for view in views:
        image=guide(mesh,readings,view,grey=standard)
        prefix=f"shot_{cast['id']}_{view}_"
        requested=[prefix+"standard"] if standard else [prefix+"guide",prefix+"camera"]
        if standard:
            requested += [job for job in cast.get("framing",[])
                          if cast.get("attempts",{}).get(job)==view]
        for job in requested:
            if not job.replace("_","").isalnum():
                raise ValueError("Invalid projection name")
            file=output/(job+"_rays.png")
            if file.exists():
                with Image.open(file) as saved:
                    if not np.array_equal(np.asarray(image),np.asarray(saved)):
                        raise ValueError("Projection changed. Keep the existing study and name a new comparison")
            else:
                image.save(file)
            sha=digest(file)
            if sha!=cast.get("projections",{}).get(job,sha):
                raise ValueError("Projection does not match the reviewed bytes")
            print(job,sha,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("views",nargs="+",choices=list(VIEWS))
    cli.add_argument("--subject",type=Path,default=HERE/"orla-orbit.json")
    cli.add_argument("--inputs",type=Path,default=HERE/"h3-turns.json")
    cli.add_argument("--output",type=Path,default=RAW/"inputs")
    cli.add_argument("--standard",action="store_true",help="Pure grey unmodified MakeHuman HM08 in its original pose")
    args=cli.parse_args()
    create(args.views,args.output,read(args.subject),{} if args.standard else read(args.inputs)["files"],standard=args.standard)
