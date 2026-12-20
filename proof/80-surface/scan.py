"""One organised depth surface for each camera. Never edit the measured maps."""
from front import *
from scipy import ndimage as ndi
from depth.camera import Camera
from raster import sample
from dataclasses import dataclass

@dataclass
class Panel:
    name:str
    cam:Camera
    z:np.ndarray
    n:np.ndarray
    mask:np.ndarray
    sdf:np.ndarray

    def grid(self,stride=2):
        return mesh(self.z,self.mask,self.cam,stride)

    def xy(self,v):
        q=self.cam.project(v)
        return q[:,:2],q[:,2]


def prepare(s,key):
    o=measurement(s.native,key,s.raw,normals=True)
    mask=ndi.binary_fill_holes(o.valid)
    pitch=o.camera.scale
    holes=mask&~o.valid
    z=cv2.inpaint(np.where(o.valid,o.z,0).astype('f'),holes.astype('uint8'),3,cv2.INPAINT_NS)
    n=o.normal.astype('f')
    # The normal validity test excludes near-flat normal codes too.
    # Bridge the gaps for the solve only. Do not edit the score mask.
    missing=mask&((n**2).sum(2)<.5)
    n[missing,2]=1.
    z=cv2.GaussianBlur(z,(0,0),.11*pitch)
    z=integrate(z,n,mask,pitch,s.fixture.span*.10)
    r=mask.astype('uint8')
    sdf=(cv2.distanceTransform(r,cv2.DIST_L2,5)-cv2.distanceTransform(1-r,cv2.DIST_L2,5))/pitch
    print(key,'inferred depths',int(holes.sum()),'missing normals',int(missing.sum()),'integrated normal error',normal_error(z,o))
    return Panel(key,o.camera,z,n,mask,sdf)


def directory(s):
    d=CACHE/s.name
    d.mkdir(exist_ok=True)
    return d


def load(s,key,build=False):
    file=directory(s)/(key+'.npz')
    row=s.raw['views'][key]
    if build:
        p=prepare(s,key)
        np.savez_compressed(file,z=p.z,n=p.n.astype('f'),sdf=p.sdf.astype('f'),mask=p.mask,pack=row['pack'])
        return p
    with np.load(file,allow_pickle=False) as rec:
        assert rec['pack']==row['pack']
        return Panel(key,s.camera(key),rec['z'],rec['n'],rec['mask'],rec['sdf'])


if __name__=='__main__':
    s=inputs(sys.argv[1])
    for key in ('front',*s.ring[1:]):
        p=load(s,key,build=True)
        if key=='front':
            v,t=p.grid()
            print(profile(surface(v,t)))
            clay=Clay((v,t))
            for k in ('front','left45','left'):
                cam=s.camera(k)
                size=(800,930)
                rect=frame(cam.project([0,-3,-35])[:2],cam.scale*194,size)
                clay.draw(cam,rect,size,1).save(CACHE/('first-'+k+'.jpg'),quality=96)
