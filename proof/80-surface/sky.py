"""Diffuse sky visibility from the actual mesh. No photos or observed maps."""
from front import *
from base import normals
from raster import raster,sample


def visibility(v,t,span=62.5,rays=72):
    n=normals(v,t)
    length=span*.36
    scale=2.8*62.5/span
    total=np.zeros(len(v))
    occluded=np.zeros(len(v))
    for j in range(rays):
        z=2*(j+.5)/rays-1
        theta=j*np.pi*(3-np.sqrt(5))
        r=np.sqrt(1-z*z)
        d=np.array([np.cos(theta)*r,np.sin(theta)*r,z])
        x=np.array([-np.sin(theta),np.cos(theta),0.])
        y=np.cross(d,x)
        coords=v@np.stack([scale*x,scale*y,d],axis=1)
        coords[:,:2]+=2-coords[:,:2].min(0)
        w,h=np.ceil(coords[:,:2].max(0)+3).astype(int)
        depth=raster(coords,t,w,h)[2]
        cosine=n@d
        ids=np.where(cosine>0)[0]
        u=coords[ids]
        # Bias the origin away from the surface to reject its own triangle.
        dz=sample(depth,u[:,:2])-u[:,2]
        wt=cosine[ids]
        total[ids]+=wt
        occluded[ids]+=wt*np.clip((dz*wt*scale-.6)*2,0,1)*np.clip(1.-dz/length,0,1)
    return 1-occluded/np.maximum(total,1.e-6)


def read_mesh(key,n):
    from mesh_store import payload
    data=payload(CACHE/'live'/(key+'.bin'))
    return np.frombuffer(data,'f',3*n).reshape(-1,3).astype(float),np.frombuffer(data,'i',offset=12*n).reshape(-1,3)


def bake(step):
    path=CACHE/'live'/(step['key']+'.ao')
    if not path.exists():
        v,t=read_mesh(step['key'],step['count'])
        value=visibility(v,t)
        print(step['key'],np.percentile(value,[0,1,25,50,95]))
        path.with_suffix('.tmp').write_bytes(np.uint8(np.round(255*value)).tobytes())
        path.with_suffix('.tmp').replace(path)


if __name__=='__main__':
    for step in read(CACHE/'live/steps.json')['steps']:
        if not step.get('stamp'):
            bake(step)

def light_neutral(step,vertices,faces,span,*,rays=96):
    """Clay lighting from world-space triangles only, never the projected buffer."""
    from publish_step import WEB
    from hashlib import sha256
    if len(vertices)!=step["count"] or not step.get("trianglesOnly"):
        raise ValueError("Lighting input does not match the neutral export")
    path=WEB/(step['key']+'.ao')
    from depth.shell.visibility import visible
    field=visible(vertices,faces,span,rays=rays)
    if not np.all(np.isfinite(field)):
        raise ValueError("Invalid sky visibility")
    buf=np.uint8(np.round(255*field.clip(0.,1.))).tobytes()
    pending=path.with_suffix(".ao.next")
    pending.write_bytes(buf)
    pending.replace(path)
    step.update(sky=True,visibility=dict(
        rays=rays,method="first-hit",min=float(field.min()),median=float(np.median(field)),
        checksum=sha256(buf).hexdigest()))
    return step

