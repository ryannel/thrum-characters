"""Render the stock HM08 camera control offline, without a character recipe."""
import json
import numpy as np

from reference import HERE, VIEWS, raw, save, section, sha
from base import T, normals, obj
from clay.rig import eyeballs
from turnaround.diagram import neutral


def render(size=480):
    dest=HERE/'generic'
    dest.mkdir(exist_ok=True)
    v,t,n,poles=neutral()
    parts=section(v,t,n)
    # Derive the blank globes from the same unmodified base as the camera diagram.
    vertices,_,faces,_,groups=obj(T/'base.obj')
    eyes=[]
    for side,pole in zip(('l','r'),poles,strict=True):
        helper=vertices[np.unique(faces[groups['helper-'+side+'-eye']])]*100
        radius=np.ptp(helper[:,0])/2
        eyes.append((pole-[0,0,radius],radius,None))
    eye=eyeballs(eyes,['Head'])
    parts.append(('Eyes',eye.v,eye.t,normals(eye.v,eye.t)))
    pts=np.vstack([p[np.unique(tri)] for _,p,tri,_ in parts])
    span=1.10*max(np.max(abs((pts@cam.basis.T)[:,:2])) for cam in VIEWS)
    tiles=[raw(parts,c.azimuth,c.elevation,size,span,center=np.zeros(3)) for c in VIEWS]
    target=dest/'target.jpg'
    save(target,np.vstack([np.hstack(tiles[:5]),np.hstack(tiles[5:])]))
    data=dict(input=sha(T/'base.obj'),source='templates/base.obj',target=sha(target),
              halfFrameMm=span,origin=[0,0,0],requested=[v.record() for v in VIEWS])
    (dest/'reference.json').write_text(json.dumps(data,indent=2)+'\n')
    print(target,data['target'])


if __name__=='__main__':
    render()
