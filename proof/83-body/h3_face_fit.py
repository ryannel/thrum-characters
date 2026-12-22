"""Use the front head sensor for facial relief on the same closed estimate."""
from dataclasses import replace
import argparse
import numpy as np
from h3_closure import HERE, digest, on_grid
from h3_palm import Sensor, solve, patch, ease
from h3_patch import publish


def window(sensor,model,frame):
    """Use measured interocular spacing. Taper before the ears and jaw."""
    face=sensor.mm(sensor.xy[:5])
    if sensor.confidence[:5].min()<.55:
        raise ValueError("Check face detections")
    centre=face[1:3].mean(0)
    axis=face[1]-face[2]
    width=np.linalg.norm(axis)
    if not 30<width<110 or abs(axis[1])>.35*width:
        raise ValueError("Non-frontal or unresolved eyes")
    offset=sensor.camera.project(model.xyz)
    uv=offset[:,:2]
    basis=np.array([axis,[-axis[1],axis[0]]])/width
    x,y=((sensor.mm(uv)-centre)@basis.T/width).T
    # The visible face and rear skull project to the same region.
    hit,z=on_grid(sensor.camera,model,frame['shape'])
    xx,yy=np.rint(uv).astype(int).T
    if np.any((xx<0)|(yy<0)|(xx>=hit.shape[1])|(yy>=hit.shape[0])):
        raise ValueError("Out-of-frame mesh")
    visible=(hit[yy,xx]>=0)*ease(1.3-(z[yy,xx]-offset[:,2])/.012)
    fade=ease((1.12-abs(x))/.28)*ease((1.43-y)/.34)*ease((y+1.18)/.5)*visible
    return uv,fade


def apply(source,record,**cfg):
    first=Sensor(record['frames'][0])
    if not np.array_equal(first.camera.R,np.eye(3)):
        raise ValueError("Require the original front plane")
    xy,fade=window(first,source,record['frames'][0])
    selected,t=patch(source.faces,fade)
    xyz=source.xyz.copy()
    normal,confidence=first.field('_head')(xy[selected])
    updated,result=solve(xyz[selected],t,fade[selected],(normal,confidence),
                         (-normal,confidence*0.),mode='front',**cfg)
    xyz[selected]=updated
    return replace(source,xyz=xyz),dict(face=dict(vertices=len(selected),**result))


def build(token,**config):
    cfg=dict(code={p:digest(HERE/(p+'.py')) for p in ('h3_palm','h3_patch','h3_motion','h3_face_fit')},
             options=config)
    return publish(token,'faceFit','Front facial relief',
                   "A local prediction on the same front photograph determines the central facial gradients.",
                   cfg,lambda model,row:apply(model,row,**config))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source')
    cli.add_argument('--length',type=float,default=.012)
    cli.add_argument('--iterations',type=int,default=3)
    cli.add_argument('--fair',type=int,default=4)
    args=vars(cli.parse_args())
    token=args.pop("source")
    build(token,**args)
