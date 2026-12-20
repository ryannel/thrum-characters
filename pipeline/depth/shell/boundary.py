"""Close an open cross-section using measured widths from independent axes.

The section plane and axis convention belong to the caller. The ordinary
case is one connected edge loop. A branched boundary or an uncertain
direction fails explicitly. Do not paper over unrelated holes.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp
from .surface import graph, topology, normals
from .clip import crop


def loop(t,n):
    g=graph(t,n)
    i,j=(g>g.T).nonzero()
    if not len(i) or not np.array_equal(np.sort(i),np.sort(j)) or len(np.unique(i))!=len(i):
        raise ValueError('Missing or branched boundary')
    nxt=dict(zip(i,j))
    start=i.min()
    out=[start]
    while nxt[out[-1]]!=start:
        out.append(nxt[out[-1]])
    if len(out)!=len(i):
        raise ValueError('More than one opening')
    return np.int32(out)


def intervals(e,span,column,step,start):
    """Estimate a world coordinate interval per height in a broadside view.

    Use the original first-hit ranges to assign heights even for pitched
    cameras. The width itself is measured in the plane of the image.
    """
    c=e.camera
    stride=max(1,int(.008*span*c.scale))
    y,x=np.nonzero(e.domain[::stride,::stride])
    y,x=y*stride,x*stride
    p=c.unproject(np.c_[x,y,e.z[y,x]])
    height=p[:,1]
    across=(p@c.R[0]-c.R[0,1]*height)/c.R[0,column]
    low=float(np.percentile(height,.12))
    count=1+int(np.ceil((start-low)/step))
    if count<3:
        raise ValueError('Section has no support along sensor axis')
    bands=start-step*np.arange(count)
    out=[]
    for h in bands:
        m=np.abs(height-h)<step*.75
        if m.sum()>=12:
            out.append([h,*np.percentile(across[m],[.36,99.64])])
    if len(out)<3:
        raise ValueError('No valid width observations')
    data=np.asarray(out)[::-1]
    data[:,1:]=gaussian_filter1d(data[:,1:],.9,axis=0,mode='nearest')
    return data


def width_estimates(images,span,start,step):
    primary=max(images,key=lambda e:e.camera.R[2,2])
    frontal=intervals(primary,span,0,step,start)
    sides=[]
    for sign in (-1,1):
        side=max(images,key=lambda e:sign*e.camera.R[2,0])
        if sign*side.camera.R[2,0]>.80:
            sides.append(intervals(side,span,2,step,start))
    if not sides or primary.camera.R[2,2]<.8:
        raise ValueError('Boundary needs two independent width axes')
    # A pitched contour can sample slightly different heights on each
    # edge. Retain the front extent and report the disagreement.
    end=frontal[0,0]
    heights=np.linspace(start,end,1+round((start-end)/step))
    def sample(data):
        return np.stack([np.interp(heights,data[:,0],data[:,i]) for i in [1,2]],1)
    x=sample(frontal)
    z=np.mean([sample(data) for data in sides],axis=0)
    # A camera does not measure thickness beyond its last supported row.
    # Limit extrapolation to a taper instead of continuing a shoulder.
    low_z=np.mean([data[0,0] for data in sides])
    if end<low_z:
        mid=z.mean(axis=1,keepdims=True)
        z=mid+(z-mid)*np.clip(1.-(low_z-heights)/max(span*.2,low_z-end),.15,1.)[:,None]
    return heights,x,z,dict(frontEnd=end,sideEnds=[float(data[0,0]) for data in sides])


def track(edge,center,size):
    """Correspond by arc length. Index-based interpolation folds clustered cuts."""
    base=(edge-center)/size
    width=np.linalg.norm(np.diff(np.vstack([base,base[0]]),axis=0),axis=1)
    phases=2*np.pi*np.r_[0,np.cumsum(width[:-1])]/width.sum()
    vec=base[:,0]+1j*base[:,1]
    sense=np.sign(np.sum((np.roll(vec,-1)*np.conj(vec)).imag))
    u=np.exp(1j*phases*sense)
    u*=np.exp(1j*np.angle(np.sum(vec*np.conj(u)*width)))
    return np.column_stack([u.real,u.imag])


def extend(v,t,images,span,*,start,step=.022):
    """Extrapolate the incoming tangent into the measured cross sections.

    A slanted termination in profile is one cut through a continuous surface.
    Treating it as a series of narrowing ellipses pinches the surface inward
    prematurely. The cap has no observed detail and is accounted separately.
    """
    step*=span
    body,tri=crop(v,t,1,start)
    rim=loop(tri,len(body))
    edge=body[rim][:,[0,2]]
    center=(edge.max(0)+edge.min(0))/2.
    size=np.ptp(edge,axis=0)/2.
    if min(size)<step:
        raise ValueError('Insufficient loop radius')
    circle=track(edge,center,size)
    # Estimate the incoming cross-section derivative over a physical arc
    # rather than over a fixed number of irregularly spaced rim samples.
    arc=np.linalg.norm(np.roll(edge,-1,0)-edge,axis=1)
    weights=.5*(arc+np.roll(arc,1))
    space=np.sum((edge[:,None]-edge[None,:])**2,axis=2)
    kernel=np.exp(-.5*space/(.065*span)**2)*weights
    n=kernel@normals(body,tri)[rim]
    n/=np.maximum(1.e-10,np.linalg.norm(n,axis=1,keepdims=True))
    slope=n[:,[0,2]]*n[:,1:2]/np.maximum(.15,1.-n[:,1:2]**2)
    levels,bx,bz,data=width_estimates(images,span,start,step)
    def sample(signal,y):
        return np.interp(y,levels[::-1],signal[::-1])
    # Detect a cut by the receding rear profile while the opposite side
    # remains present. For a flat base the two supports end together.
    rear=min(bz[:,0].min(),edge[:,1].min())
    travel=bz[-1,0]-rear
    slant=float(ramp(.13,.78,travel/(2*size[1])))
    first=int(np.argmax(bz[:,0]>rear+step*3.))
    last=levels[-1]
    top=levels[min(max(first,2),len(levels)-1)]
    height=last+slant*(top-last)
    post=(1.-circle[:,1])*.5
    bottom=last+(height-last)*post
    # Keep a softly flared, eccentric cross-section up to the oblique cut.
    outline=np.minimum.accumulate(np.minimum(bz[:,0],edge[:,1].min()))
    end_depth=bz[-1].mean()
    verts=[body]
    faces=[tri]
    prev=rim
    def connect(row):
        nonlocal prev
        ids=np.arange(len(row),dtype='i')+len(body)+(len(verts)-1)*len(row)
        a,b=prev,np.roll(prev,-1)
        p,q=ids,np.roll(ids,-1)
        faces.extend([np.c_[b,a,p],np.c_[b,p,q]])
        verts.append(row)
        prev=ids
    for frac in np.linspace(0.,1.,len(levels))[1:]:
        y=start+frac*(bottom-start)
        xmax=sample(bx[:,1],y)
        xmin=sample(bx[:,0],y)
        x=.5*((xmax+xmin)+(xmax-xmin)*circle[:,0])
        zmin=sample(outline,y)
        zmax=sample(bz[:,1],y)
        z=zmin*post+zmax*(1.-post)
        # Interpolate toward a planar terminal edge, so the final cap
        # never introduces a second curved surface behind the reference.
        goal_z=post*rear+(1.-post)*end_depth
        z+=slant*frac**2*(goal_z-z)
        d=(start-y)[:,None]
        # Gradual takeover starting with the derivative at the cut.
        u=ramp(0.,np.minimum(.46*span,start-bottom)[:,None],d)
        curve=(1-u)*(edge+slope*d)+u*np.c_[x,z]
        connect(np.c_[curve[:,0],y,curve[:,1]])
    cap_start=sum(map(len,faces))
    # Restrict the shading influence of the flat cap to one short ring.
    last_row=verts[-1]
    center=last_row.mean(0)
    connect(last_row+(center-last_row)*min(.2,step/max(size)))
    rest=np.vstack(verts)
    cap=np.c_[np.roll(prev,-1),prev,np.full(len(prev),len(rest),'i')]
    result=np.vstack([rest,center])
    faces=np.vstack([*faces,cap]).astype('i')
    data.update(start=float(start),step=step,levels=len(levels),
                bridgeStart=len(tri),capStart=cap_start,
                seamVertices=len(rim),end=float(last),rearEnd=float(height),slant=slant)
    report=topology(result,faces)
    if not report['closed']:
        raise ValueError('Incomplete surface '+str(report))
    return result,faces,data
