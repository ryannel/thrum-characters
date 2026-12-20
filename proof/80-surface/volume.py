"""Build a closed starting volume from the projected spans of the level ring."""
from scan import *
from side_fit import profiles,show
from skimage.measure import marching_cubes
from scipy import sparse
from base import normals
from raster import raster


def sample_world(grid,cam,v):
    # Fast remap for regular world planes, including a separate Z derivative.
    x,y,z=v
    def coord(i):
        a,b,c=np.float32(cam.R[i]*(cam.scale if i==0 else -cam.scale))
        return x*a+y*b+z*c+np.float32(cam.offset[i])
    return cv2.remap(grid,coord(0),coord(1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def connected(v,t):
    g=sparse.coo_matrix((np.ones(t.size,'uint8'),(t.ravel(),t[:,[1,2,0]].ravel())),shape=(len(v),len(v)))
    count,labels=sparse.csgraph.connected_components(g,directed=False)
    keep=labels==np.bincount(labels).argmax()
    indices=np.cumsum(keep,dtype='i')-1
    print('components',count,'removed',int((~keep).sum()))
    return v[keep],indices[t[keep[t[:,0]]]]


def surface_grid(field,corner,step):
    v,t,_,_=marching_cubes(field,level=0.,allow_degenerate=False)
    v=np.array(corner)+v*step
    v,t=connected(v,t)
    if np.einsum('ij,ij->',v[t[:,0]],np.cross(v[t[:,1]],v[t[:,2]]))<0:
        t=t[:,::-1].copy()
    return v,t


def volume(s,step):
    span=s.fixture.span
    # The common frame is in pupil spans. The base is a temporary closure.
    coords=[np.arange(a*span,b*span,step,dtype='f') for a,b in [(-1.65,1.65),(-2.2,2.),(-3.2,.9)]]
    x,y,z=[a.reshape(tuple(len(a) if j==i else 1 for j in range(3))) for i,a in enumerate(coords)]
    shape=tuple(map(len,coords))
    field=np.full(shape,-np.inf,'f')
    # Both profiles constrain forward reach. Suppress the influence of a
    # single inconsistent silhouette with the next most restrictive one.
    second=field.copy()
    for key in ('front',*s.ring[1:8]):
        p=load(s,key)
        sdf=-cv2.GaussianBlur(p.sdf,(0,0),p.cam.scale*step*.45)
        for i in range(len(x)):
            q=sample_world(sdf,p.cam,(x[i,0,0],y[0],z[0]))
            second[i]=np.maximum(second[i],np.minimum(field[i],q))
            field[i]=np.maximum(field[i],q)
        print(key,'outline')
    hull=field-.35*np.minimum(field-second,step*6)
    hull=np.maximum(hull,-y-2.1*span)
    return hull,coords


def run(s):
    step=s.fixture.span/62.5
    hull,coords=volume(s,step)
    origin=[c[0] for c in coords]
    # Remove the angular ridges left by discrete directions.
    smoothed=ndi.gaussian_filter(np.clip(hull,-12*step,12*step),2)
    v,t=surface_grid(smoothed,origin,step)
    print(v.shape,t.shape)
    np.savez(directory(s)/'hull.npz',v=v,t=t)
    show(s,v,t,'hull',('front','left45','left','below','rear'))
    profiles(s,v,t)


if __name__=='__main__':
    run(inputs(sys.argv[1]))
