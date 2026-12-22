"""Test a visible occlusion versus a connecting ramp on a single frontal sheet.

A cut is a hypothesis about visible topology, never a measurement of a
hidden surface. Both open edges share the same projected line. Keep each
original foreground vertex, all original samples and the entire background.
"""
from collections import Counter
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from scipy import sparse
from scipy.sparse.linalg import spsolve
from sculpt.surface import Surface, unit


@dataclass(frozen=True)
class Track:
    start: int
    end: int
    curve: np.ndarray
    side: int

    def __post_init__(self):
        if (self.end<=self.start or self.side not in (-1,1) or
                self.curve.shape!=(self.end-self.start+1,) or not np.isfinite(self.curve).all()):
            raise ValueError("Check occlusion trace")

    def signed(self,x,y):
        return x-np.interp(y,np.arange(self.start,self.end+1),self.curve)

    def distance(self,x,y):
        return np.hypot(self.signed(x,y),np.maximum(0,np.maximum(self.start-y,y-self.end)))


def tracks(v,z4,n,*,step=.014,threshold=35,window=8,above=12):
    """Trace long horizontal range jumps that end at a gap in the photo.

    The thresholds are for the existing factor-two front chart. No marks,
    manual arm positions or subsequent views enter this diagnostic.
    """
    mask=v.foreground
    dx=np.diff(z4,axis=1)
    labels,_=ndimage.label((abs(dx)>step)&v.valid[:,1:]&v.valid[:,:-1],np.ones((3,3)))
    seeds=[]
    cells=ndimage.find_objects(labels)
    for i,box in enumerate(cells,start=1):
        if box[0].stop-box[0].start<=threshold:
            continue
        y,x=np.nonzero(labels[box]==i)
        y+=box[0].start
        x+=box[1].start
        grad=dx[y,x]
        if np.abs(np.mean(np.sign(grad)))<.9:
            continue
        side=int(np.sign(grad.mean()))
        top=int(y.min())-above
        rows=np.arange(top,y.max()+18)
        if top<0 or rows[-1]>=len(mask) or x.min()<window or x.max()+window+2>=mask.shape[1]:
            continue
        wp=grad*grad
        peaks=np.bincount(y,weights=(x+.5)*wp)/np.maximum(1e-8,np.bincount(y,weights=wp))
        ys=np.unique(y)
        raw=np.interp(rows,ys,peaks[ys])
        cols=raw.round().astype(int)[:,None]+np.arange(-window,window+1)
        vals=~mask[rows[:,None],cols]
        openings=np.flatnonzero(vals.any(axis=1))
        if not len(openings) or openings[0]<threshold:
            continue
        stop=openings[0]
        goal=cols[stop,vals[stop]].mean()
        start,end=int(rows[0]),int(rows[stop])
        obs=rows[:stop]
        xs=cols[:stop]
        change=n[obs[:,None],xs,0]-n[obs[:,None],xs+1,0]
        vals=np.maximum(change-.08,0)**2
        val=vals.sum(axis=1)
        position=(vals*(xs+.5)).sum(axis=1)/np.maximum(1e-8,val)
        measured=np.where(val>.002,position,raw[:stop])
        conf=change.max(axis=1)
        if np.median(conf)<.35:
            continue
        t=(obs-start)/(end-start)
        # One quartic arc, with its end at the first silhouette gap.
        basis=np.column_stack([(1-t)*t**i for i in range(4)])
        w=np.clip(conf,.25,1.)
        coeff=np.linalg.lstsq(basis*w[:,None],(measured-goal)*w,rcond=None)[0]
        curve=np.r_[basis@coeff+goal,goal]
        if np.percentile(abs(curve[:-1]-measured),90)>2.:
            continue
        seeds.append(Track(start,end,curve,side))
    return seeds


def joint_trace(track,n,z):
    """Revisit a trace using both the change of direction and a range jump.

    Near the armpit the largest horizontal turn can be a crease behind
    the occluding surface. Estimate an edge centre per row from adjacent
    pairs with evidence from both fields and keep the silhouette endpoint.
    """
    a,b=track.start,track.end
    y=np.arange(a,b)
    x=np.rint(track.curve[:-1]).astype(int)[:,None]+np.arange(-10,11)
    if x.min()<0 or x.max()>=z.shape[1]:
        raise ValueError("Clipped overlap")
    turn=np.linalg.norm(np.diff(n[y[:,None],x],axis=1),axis=2)
    jump=np.maximum(0.,np.diff(z[y[:,None],x],axis=1)*track.side)
    weights=(turn*(1.+jump/.002))**3
    if np.min(weights.sum(axis=1))<=0.:
        raise ValueError("No direction cue")
    estimate=(weights*(x[:,:-1]+.5)).sum(axis=1)/weights.sum(axis=1)
    goal=track.curve[-1]
    u=(y-a)/(b-a)
    basis=np.column_stack([(1-u)*u**i for i in range(4)])
    c=np.linalg.lstsq(basis,estimate-goal,rcond=None)[0]
    return Track(a,b,np.r_[basis@c+goal,goal],track.side)


def split_faces(xyz,faces,xy,track):
    """Clip the original triangles. Share one vertex at the inner tip.

    The outer end must reach the open contour. Split both banks with the
    same edge parameters and affine interpolation. Keep the original
    winding, including the two triangles on the upper side of the tip.
    """
    x,y=xy.T
    a,b=track.start,track.end
    near=(x>=track.curve.min()-3)&(x<=track.curve.max()+3)&(y>=a-1)&(y<=b+1)
    candidates=np.flatnonzero(near[faces].any(axis=1))
    phi=track.signed(x,y)
    phi=np.where(phi<0,np.minimum(phi,-.045),np.maximum(phi,.045))
    cross=phi[faces[candidates]]<0
    mixed=candidates[cross.any(axis=1)&~cross.all(axis=1)]
    yy=y[faces[mixed]]
    selected=mixed[(yy.min(axis=1)>=a)&(yy.min(axis=1)<b)]
    above=mixed[(yy.min(axis=1)<a)&((yy==a).sum(axis=1)==2)]
    above=[k for k in above if np.ptp(np.sign(phi[faces[k][y[faces[k]]==a]]))>0]
    if len(above)!=1 or not len(selected):
        raise ValueError("Occlusion tip must start on one ordinary grid edge")
    old=len(xyz)
    extra=[]
    owners=[]
    after=[]
    edges={}
    use=Counter()
    def intersect(i,j):
        i,j=sorted((int(i),int(j)),key=lambda k:phi[k])
        if not phi[i]<0<phi[j]:
            raise ValueError("Expected a crossing")
        key=i,j
        if key not in edges:
            t=phi[i]/(phi[i]-phi[j])
            p=xyz[i]+t*(xyz[j]-xyz[i])
            k=old+len(extra)
            extra.append(p)
            owners.append(i)
            if y[i]==y[j]==a:
                edges[key]=(k,k)
            else:
                extra.append(p)
                owners.append(j)
                edges[key]=(k,k+1)
        return key
    k,=above
    f=faces[k]
    j,=np.nonzero(y[f]<a)[0]
    i,l,r=map(int,np.roll(f,-j))
    tip=intersect(l,r)
    mid=edges[tip][0]
    after.extend([(i,l,mid),(i,mid,r)])
    for k in selected:
        f=faces[k]
        banks=[[],[]]
        for j in range(3):
            u,w=f[j],f[(j+1)%3]
            banks[int(phi[u]>0)].append(u)
            if phi[u]*phi[w]<0:
                e=intersect(u,w)
                use[e]+=1
                for bank,nxt in zip(banks,edges[e],strict=True):
                    bank.append(nxt)
        for bank in banks:
            if len(bank) not in (3,4):
                raise ValueError("Invalid clipped polygon")
            after.extend((bank[0],bank[j],bank[j+1]) for j in range(1,len(bank)-1))
    ends=[edge for edge,n in use.items() if n==1]
    if (len(ends)!=2 or tip not in ends or max(use.values())!=2 or
            min(y[list(next(k for k in ends if k!=tip))])<b-2.):
        raise ValueError("An occlusion must reach the existing silhouette")
    # The last edge belongs to one original triangle. Stopping in a
    # complete cell would leave a T junction on the far side of the slit.
    u,w=next(k for k in ends if k!=tip)
    if np.count_nonzero(np.any(faces==u,axis=1)&np.any(faces==w,axis=1))!=1:
        raise ValueError("Occlusion stopped inside the silhouette")
    keep=np.ones(len(faces),bool)
    keep[above]=False
    keep[selected]=False
    t=np.vstack([faces[keep],np.asarray(after,dtype=faces.dtype)])
    pairs=np.array([value for key,value in edges.items() if key!=tip])
    return np.vstack([xyz,extra]),t,np.asarray(owners),pairs,mid


def stencil(view,mesh,track,*,cut=True,radius=30):
    """One local finite-element system. No links across a visible depth step."""
    from scipy.spatial import cKDTree
    xy=view.camera.project(mesh.xyz)[:,:2]
    k=int(view.foreground.sum())
    xy[:k]=np.rint(xy[:k])
    if cut:
        points,t,parents,pairs,tip=split_faces(mesh.xyz,mesh.faces,xy,track)
        # Each pair starts in the same column at identical projected XY.
        xy=np.vstack([xy,view.camera.project(points[len(xy):])[:,:2]])
    else:
        points,t=mesh.xyz,mesh.faces
        parents=np.empty(0,dtype=int)
        pairs=np.empty((0,2),dtype=int)
        tip=None
    x,y=xy.T
    distance=track.distance(x,y)
    local=distance<radius
    affected=t[local[t].any(axis=1)]
    subset,indices=np.unique(affected.ravel(),return_inverse=True)
    faces=indices.reshape(-1,3)
    q=xy[subset]
    own=local[subset]
    near=distance[subset]
    seen=np.zeros(len(subset),bool)
    supplied=view.valid[view.foreground]
    seen[subset<k]=supplied[subset[subset<k]]
    # Identify the nearest measured support on each side independently.
    # This is only a target for direction. It never grants range support.
    side=track.signed(*q.T)>0
    side[subset>=len(mesh.xyz)]=track.signed(*xy[parents].T)>0
    src=np.arange(len(subset))
    for value in (True,False):
        bank=side==value
        observed=src[seen&bank]
        if not len(observed):
            raise ValueError("Missing surface on one side of occlusion")
        missing=~seen&bank
        tree=cKDTree(q[observed])
        _,nn=tree.query(q[missing])
        src[missing]=observed[nn]
    # Two projected gradients per triangle. All old grid coordinates
    # are exact. The same barycentric derivatives apply to trial heights.
    p=q[faces]
    r=p[:,1]-p[:,0]
    s=p[:,2]-p[:,0]
    det=r[:,0]*s[:,1]-s[:,0]*r[:,1]
    if not np.all(det<-1.e-7):
        raise ValueError("Degenerate projected patch")
    grad=np.stack([np.column_stack([r[:,1]-s[:,1],s[:,1],-r[:,1]]),
                   np.column_stack([s[:,0]-r[:,0],-s[:,0],r[:,0]])],axis=1)/det[:,None,None]
    ii=np.repeat(np.arange(len(faces)*2),3)
    jj=np.broadcast_to(faces[:,None,:],grad.shape).ravel()
    op=sparse.coo_matrix((grad.ravel(),(ii,jj)),shape=(2*len(faces),len(q))).tocsr()
    grid=np.rint(q[src]).astype(int)
    return dict(points=points,t=t,ids=subset,faces=faces,positions=q,free=own,seen=seen,
                near=near,grid=grid,op=op,area=-.5*det,pairs=pairs,tip=tip)


def solve(view,field,n,track,data,*,length=.012,confidence=.1,turn=1.,
          exponent=0.,power=2.,scale_slope=.16,scale_depth=.006):
    """Fit actual heights on a fixed projected triangulation with a fixed exterior."""
    q=data["positions"]
    faces=data["faces"]
    i,j=data["grid"].T
    values=n[j,i].astype(float)
    axes=unit(values[faces].sum(axis=1))
    cos=axes[:,2]
    if np.min(cos)<=0.:
        raise ValueError("Expected front-facing measurements")
    scale=view.camera.scale
    slope=axes[:,:2]*[-1.,1.]/np.maximum(.10,cos[:,None])
    mass=data["area"]*np.power(cos,power)
    dist=data["near"]
    seen=data["seen"]
    free=data["free"]
    before=data["points"][data["ids"],2].astype(float)*scale
    target=turn*field[j,i]*scale+(1.-turn)*before
    risk=np.clip(dist/7.,0.,1.)
    screen=seen*(confidence+(1.-confidence)*risk)/(length*scale)**2
    # The outer annulus ties us to the unchanged front. No force
    # crosses a cut and no pressure term fills a gap in the image.
    blend=np.clip((dist/dist[free].max()-.48)/.45,0.,1.)**4*5.
    bind=blend+1.e-10
    op=data["op"]
    constant=op[:,~free]@before[~free]
    goal=slope.ravel()-constant
    a=op[:,free]
    current=before[free]
    for step in range(1 if not exponent else 4):
        weight=mass
        terms=screen[free]
        if step:
            err=(a@current-goal).reshape(-1,2)*cos[:,None]/scale_slope
            weight=mass*(1.+np.sum(err*err,axis=1))**(-.5*exponent)
            terms=terms*(1.+((current-target[free])/(scale_depth*scale))**2)**(-.6*exponent)
        left=a.T@sparse.diags(np.repeat(weight,2))
        rhs=left@goal+terms*target[free]+bind[free]*before[free]
        mat=left@a+sparse.diags(terms+bind[free])
        current=spsolve(mat.tocsr(),rhs,permc_spec="MMD_AT_PLUS_A")
    vertices=data["points"].copy()
    vertices[data["ids"][free],2]=(current/scale).astype("f")
    model=Surface(vertices,data["t"],np.zeros(len(vertices),"f"))
    q,r=data["pairs"].T
    dz=track.side*(vertices[r,2]-vertices[q,2])*1000
    return model,dz


def occlude(view,mesh,support,z4,n,*,cut=True,joint=False,**kw):
    """Build both patches independently. Require clearance and fixed projection."""
    paths=tracks(view,z4,n)
    if not paths:
        raise ValueError("No supported occlusion trace")
    current=mesh
    details=[]
    for path in paths:
        if joint:
            path=joint_trace(path,n,z4)
        local=stencil(view,current,path,cut=cut)
        current,gap=solve(view,z4,n,path,local,**kw)
        item=dict(start=path.start,end=path.end,x=path.curve.round(4).tolist(),
                  nearSide=path.side,vertices=int(local["free"].sum()))
        if cut:
            if not np.all(gap>.0):
                raise ValueError("Occlusion order reversed")
            a,b=local["pairs"].T
            if not np.array_equal(current.xyz[a,:2],current.xyz[b,:2]):
                raise ValueError("The paired rim drifted")
            item.update(pairs=len(a),gapMm=np.percentile(gap,[0,50,100]).round(4).tolist())
        details.append(item)
    xyz=current.xyz.astype("f").astype(float)
    current=Surface(xyz,current.faces,current.prior)
    extra=np.zeros(len(current.xyz)-len(support),dtype="f")
    heights=np.zeros(view.valid.shape,"f")
    heights[view.foreground]=xyz[:int(view.foreground.sum()),2]
    return current,np.r_[support,extra],heights,details
