"""Source-only reconstruction in the portrait camera."""
from common import np,ROOT,read,sha,save
from pathlib import Path
from render import Source,Clay,frame,Image
from trace import surface,profile
from turnaround.fields import measurement
from depth.relief import integrate,mesh
from base import unit
import cv2,sys
import os
OUT=Path(os.environ.get('THRUM_MERGE_REPORT',Path(__file__).resolve().parent))
CACHE=Path(os.environ.get('THRUM_MERGE_CACHE',ROOT/'.cache/surface80'))
CACHE.mkdir(exist_ok=True,parents=True)
OUT.mkdir(exist_ok=True,parents=True)


def inputs(name):
    if (CACHE/'source.json').exists():
        from single import Single
        return Single(name)
    s=Source(name,'alternative')
    if s.old:
        raise ValueError('This sheet is restricted to geometry. Use reviewed observations.')
    return s


def normal_error(z,o):
    gy,gx=np.gradient(z)
    n=unit(np.dstack([-gx*o.camera.scale,gy*o.camera.scale,np.ones_like(z)]))
    both=cv2.erode(o.valid.astype('uint8'),np.ones((3,3),'uint8')).astype(bool)&(o.normal[...,2]>0)
    angle=np.rad2deg(np.arccos(np.clip((n[both]*o.normal[both]).sum(1),-1,1)))
    return np.percentile(angle,[50,95]).tolist()


def preview(s,z,o,stamp):
    v,t=mesh(z,o.valid,o.camera,stride=2)
    span=s.fixture.span
    size=(900,1080)
    rect=frame(o.camera.offset[:2]+[0,span*o.camera.scale*.04],3.02*span*o.camera.scale,size)
    im=Clay((v,t)).draw(o.camera,rect,size,1)
    im.save(CACHE/(stamp+'.jpg'),quality=96)
    print(stamp,profile(surface(v,t)),normal_error(z,o),np.percentile(abs(z[o.valid]-o.z[o.valid]),[50,95]))


if __name__=='__main__':
    s=inputs(sys.argv[1])
    o=measurement(s.native,'front',s.raw,normals=True)
    print(o.z.shape,o.camera.record(),np.percentile(o.z[o.valid],[0,2,50,98,100]))
    preview(s,o.z,o,'raw')
    for radius in (3,9,24):
        z=integrate(o.z,o.normal,o.valid,o.camera.scale,radius)
        preview(s,z,o,'r'+str(radius))
    from skimage.measure import marching_cubes

