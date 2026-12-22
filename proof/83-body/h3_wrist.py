"""Close finger sections without changing the registered head or torso.

Use the head study's shared crop, boundary and ring bridge code. The wrist
transition is supplied. Do not count it as recovered from another view.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse.csgraph import connected_components
from depth.shell import surface, clip, boundary, base_disk, normal_fit
from sculpt.surface import Surface


def trim(v,t,start,*,body=False,reach=0.):
    """Cut the distal component only, never a leg in the same half space."""
    v = v.copy()
    at = np.abs(v[:,0]-start)<.00001
    v[at,0] = start
    d = v[:,0]-start
    if body:
        d = -d
        ids = np.flatnonzero(d<0)
        if not len(ids):
            raise ValueError("Body does not reach wrist")
        g = surface.graph(t,len(v))[ids][:,ids]
        _,groups = connected_components(g,directed=False)
        # Identify the hand by the centre of the actual wrist in the
        # plane. Reject an arm attached to another surface below the cut.
        close = (np.abs(v[ids,0])<reach*.24)&(np.abs(v[ids,1])<reach*.31)
        labels = np.unique(groups[close])
        if len(labels)!=1:
            raise ValueError("Ambiguous wrist attachment")
        cut = ids[groups==labels[0]]
        if np.max(np.abs(v[cut,1]))>.85*reach or v[cut,0].max()>1.6*reach:
            raise ValueError("Hand intersects another component")
        d[ids[groups!=labels[0]]]=0.
    vertices,faces = clip._clip(v,t,0,start,d)
    rim = boundary.loop(faces,len(vertices))
    if not np.all(vertices[rim,0]==start):
        raise ValueError("Mismatched wrist loop")
    return vertices,faces,rim


def finger_surface(hands,profile,origin,axes,length,box,pitch):
    """A local grid in the forearm frame, with no change to the body grid."""
    low,high=box
    a=np.arange(-.32*length,1.31*length,pitch)
    b=np.arange(-.72*length,.72*length,pitch)
    c=np.arange(low[2]-.2*length,high[2]+.12*length,pitch).astype('f')
    if len(a)*len(b)*len(c)>45e6:
        raise ValueError("Check clipped hand extent")
    q = np.stack(np.meshgrid(a,b,indexing='ij'),axis=-1)@axes[:2,:2]+origin[:2]
    uv = q*[hands.camera.scale,-hands.camera.scale]+hands.camera.offset[:2]
    def sample(field):
        return ndi.map_coordinates(field,uv[:,:,::-1].transpose(2,0,1),order=1,mode='nearest').astype('f')
    edge,z,width = [sample(f) for f in profile]
    section = np.maximum(edge[:,:,None],np.maximum(c-z[:,:,None],(z-width)[:,:,None]-c))
    v,t = surface.exterior(section,np.array([a[0],b[0],c[0]]),pitch,blur=.53,pairs=5)
    v=surface.relax(surface.redistribute(v,t,passes=6,shrink=.15),t,pairs=12)
    return v.astype(float),t


def phase(points):
    d=np.linalg.norm(np.diff(points,axis=0,append=points[:1]),axis=1)
    if np.min(d)<=0:
        raise ValueError("Collapsed section edge")
    return np.r_[0,np.cumsum(d)]/d.sum()


def ring(points,times,u):
    return np.stack([np.interp(u,times,np.r_[p,p[0]]) for p in points.T],axis=1)


def connect(core,distal,pitch=.003):
    """Interpolate matching arc positions and bridge two oriented open rims."""
    a,f,edge=core
    b,g,other=distal
    other = other[::-1]
    wall = a[edge]
    width = b[other[0],0]-wall[0,0]
    if width<=pitch:
        raise ValueError("No room for a wrist transition")
    def select(branch):
        start = np.argmax(branch[:,1])
        return np.roll(np.arange(len(branch)),-start)
    edge=edge[select(wall)]
    other=other[select(b[other])]
    # Resolve the angular phase of both lips using full loops. A single
    # rightmost sample can be ambiguous near a flat edge.
    t=phase(a[edge])
    u=phase(b[other])
    grid=np.arange(128)/128.
    left=ring(a[edge],t,grid)[:,1:]
    right=ring(b[other],u,grid)[:,1:]
    shift=min(range(128),key=lambda j:float(np.mean((left-np.roll(right,-j,axis=0))**2)))
    other=np.roll(other,-np.argmin(np.abs(u[:-1]-shift/128.)))
    u=phase(b[other])
    v = [a,b]
    faces = [f,g+len(a)]
    current,at=edge,t
    length=len(a)+len(b)
    rows=max(2,int(round(width/pitch)))
    count=max(28,int(round(np.linalg.norm(np.diff(left,axis=0),axis=1).sum()/pitch)))
    pos=np.linspace(0,1,count+1)
    left=ring(a[edge],t,pos[:-1])
    right=ring(b[other],u,pos[:-1])
    for i in range(1,rows):
        fraction=i/rows
        p = left+(right-left)*fraction
        scale=1.6*np.sin(np.pi*fraction)
        p[:,1:] = ndi.gaussian_filter1d(p[:,1:],scale,axis=0,mode='wrap')
        addr=length+np.arange(len(p))
        faces.append(base_disk.bridge(current,addr,at,pos))
        v.append(p)
        length+=len(p)
        current,at=addr,pos
    faces.append(base_disk.bridge(current,other+len(a),at,u))
    v,t=np.vstack(v),np.vstack(faces)
    estimated=np.zeros(len(v),bool)
    estimated[len(a)+len(b):]=True
    estimated[np.r_[edge,other+len(a)]]=True
    # Relax only the supplied section. Protect the rest of the mesh.
    M=surface.average(t,len(v))
    weight=estimated.astype('f')
    for _ in range(4):
        weight=np.maximum(weight,M@weight)
    # A stretched triangle must not carry a smoothing step up the arm.
    distance=np.maximum(wall[0,0]-v[:,0],v[:,0]-wall[0,0]-width)
    weight*=np.clip(1.-distance/(4*pitch),0.,1.)
    candidate=v.copy()
    for _ in range(7):
        candidate+=.47*weight[:,None]*(M@candidate-candidate)
    v=normal_fit.guarded_update(v,t,candidate-v)
    return v,t


def isolate(model,hands,*,pitch=.0012):
    """Retain original triangles wherever the front hand silhouette is irrelevant."""
    profile=hands.profile()
    xyz,faces=model.xyz,model.faces
    info=[]
    for (p,basis,pixels),box in zip(hands.regions,hands.windows,strict=True):
        origin=hands.camera.unproject(np.r_[p,0.])
        x,y=basis[0]*[1.,-1.]
        axes=np.array([[x,y,0.],[-y,x,0.],[0.,0.,1.]])
        length=pixels/hands.camera.scale
        v,t=finger_surface(hands,profile,origin,axes,length,box,pitch)
        core=trim((xyz-origin)@axes.T,faces,-.49*length,body=True,reach=length)
        distal=trim(v,t,-.112*length)
        merged,faces=connect(core,distal)
        xyz=(merged@axes+origin).astype('f').astype(float)
        check=surface.topology(xyz,faces)
        if not check["closed"]:
            raise ValueError("Check wrist seam "+str(check))
        info.append(dict(bodyRing=len(core[2]),handRing=len(distal[2]),euler=check['euler']))
    return Surface(xyz,faces,np.zeros(len(xyz),'f')),info


def supplied(v,hands):
    flags=np.zeros(len(v),bool)
    xy=hands.camera.project(v)[:,:2]
    for p,b,l in hands.regions:
        a,c=((xy-p)@b.T/l).T
        flags|=(a>=-.51)&(a<=-.1)&(np.abs(c)<.4)
    return flags
