"""Visible depth steps on a single frontal exposure.

Fit the directions of the triangles themselves, taking account of the
change in sensitivity at grazing angles. Find a second family of possible
overlaps where a sharp colour edge agrees with a sustained depth drop.
A cut represents two visible boundaries. It supplies no hidden triangles.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from depth.camera import Camera
from sculpt.surface import Surface, unit
import h3_front_occlusion as fold


@dataclass(frozen=True)
class Crossing:
    # Screen coordinates before a right or left quarter turn.
    x: np.ndarray
    y: np.ndarray
    sign: int

    def __post_init__(self):
        if (self.sign not in (-1,1) or self.x.ndim!=1 or self.x.shape!=self.y.shape or
                len(self.x)<2 or not (np.diff(self.x)==self.sign).all() or
                not np.isfinite(self.y).all()):
            raise ValueError("Invalid horizontal junction")

    def track(self,shape):
        h,w=shape
        u,v=(h-1-self.y,self.x) if self.sign>0 else (self.y,w-1-self.x)
        return fold.Track(int(v[0]),int(v[-1]),u,self.sign)

    def distance(self,x,y):
        return np.hypot(y-np.interp(x*self.sign,self.x*self.sign,self.y),
                        np.maximum(0,np.maximum((self.x[0]-x)*self.sign,(x-self.x[-1])*self.sign)))


def crossings(view,rgb,z):
    """Follow long coincident range and luminance edges to the silhouette.

    Thresholds use the current 1,364 × 2,046 registered front in metres.
    The wider torso prediction and any later cameras stay out of this fit.
    """
    if (z.shape!=view.valid.shape or rgb.shape!=z.shape+(3,) or
            not np.isfinite(z[view.valid]).all() or rgb.dtype!=np.uint8):
        raise ValueError("Check registered chart and colour")
    step=z[:-1]-z[1:]
    g=rgb[:,:,1].astype(float)
    contrast=g[:-1]-g[1:]
    candidates=(step>.002)&(contrast>9)&view.valid[:-1]&view.valid[1:]
    labels,_=ndimage.label(candidates,np.ones((3,3)))
    hits=[]
    for i,(rows,cols) in enumerate(ndimage.find_objects(labels),1):
        if cols.stop-cols.start<40:
            continue
        y,x=np.nonzero(labels[rows,cols]==i)
        y+=rows.start
        x+=cols.start
        strong=step[y,x]>=.004
        if not strong.any():
            continue
        # The larger jump should be towards the end that meets open air.
        sign=1 if step[y[x==x.max()],x.max()].mean()>step[y[x==x.min()],x.min()].mean() else -1
        u=sign*x
        line=np.polynomial.Polynomial.fit(u,y+.5,4,w=np.sqrt(contrast[y,x]))
        if np.percentile(abs(line(u)-y-.5),90)>1.5:
            continue
        coords=np.arange(u[strong].min(),u.max()+15)
        yy=line(coords)
        x=coords*sign
        if x.min()<0 or x.max()>=z.shape[1] or yy.min()<0 or yy.max()>=z.shape[0]-1:
            continue
        exits=np.flatnonzero(~view.foreground[yy.round().astype(int),x])
        if not len(exits) or exits[0]<32:
            continue
        length=exits[0]+1
        hits.append(Crossing(x[:length],yy[:length],sign))
    return hits


def turn(view,z,n,edge):
    """Reindex the *same* rays for the existing vertical cut solver.

    Only the screen axes turn. The mesh remains in world coordinates and
    the support flags keep the stamped vertex order. The stencil uses the
    flags only as valid[foreground], never to look up a turned coordinate.
    """
    h,w=z.shape
    x,y,d=view.camera.offset
    s=edge.sign
    rot=np.array([[0,s,0],[-s,0,0],[0,0,1]])
    offset=[h-1-y,x,d] if s>0 else [y,w-1-x,d]
    cam=Camera(rot@view.camera.R,view.camera.scale,offset)
    chart=SimpleNamespace(camera=cam,foreground=view.foreground,valid=view.valid)
    axes=np.rot90(n,-s)@rot.astype(n.dtype).T
    return chart,np.rot90(z,-s),axes,edge.track(z.shape)


def direction_terms(g,axes,*,strength=100.,regularisation=.1):
    """Cost, gradient and positive Gauss-Newton approximation per triangle.

    Slopes g=(dz/dx,dz/dy) in image coordinates give the unit direction
    (-gx,gy,1)/sqrt(1+|g|²). A small slope penalty keeps an almost vertical
    triangle from accepting arbitrarily large heights for the same angle.
    """
    c=axes[:,2]
    if np.min(c)<=0 or g.shape!=(len(axes),2) or not np.isfinite(g).all():
        raise ValueError("Expected finite slopes and front-facing targets")
    target=axes[:,:2]*[-1.,1.]
    desired=target/np.maximum(.1,c[:,None])
    residual=g-desired
    reg=regularisation*c*c
    inv=1/np.sqrt(1.+np.sum(g*g,axis=1))
    v=g*inv[:,None]
    dot=(v*target).sum(axis=1)+c*inv
    delta=1.-dot
    energy=delta+.5*strength*delta**2+.5*reg*np.sum(residual**2,axis=1)
    grad=(v*dot[:,None]-target)*inv[:,None]
    weight=1.+strength*delta
    first=grad*weight[:,None]+reg[:,None]*residual
    diagonal=(weight*inv**2)[:,None]*(1.-v*v)+reg[:,None]+strength*grad**2
    cross=-weight*inv**2*v[:,0]*v[:,1]+strength*grad[:,0]*grad[:,1]
    return energy,first,diagonal,cross


def angular(view,z,n,path,stencil,*,length=.020):
    """Minimise actual direction errors on the cut, anchored to whole-frame depth."""
    model,_=fold.solve(view,z,n,path,stencil,length=length)
    i,j=stencil["grid"].T
    axes=unit(n[j,i].astype(float)[stencil["faces"]].sum(axis=1))
    ids,free=stencil["ids"],stencil["free"]
    scale=view.camera.scale
    before=stencil["points"][ids,2].astype(float)*scale
    op=stencil["op"]
    constant=op[:,~free]@before[~free]
    a=op[:,free]
    target=z[j,i][free].astype(float)*scale
    dist=stencil["near"][free]
    screen=stencil["seen"][free]*(.1+.9*np.minimum(dist/7.,1.))/(length*scale)**2
    bind=np.clip((dist/dist.max()-.48)/.45,0.,1.)**4*5.+1.e-10
    area=stencil["area"]
    u=np.arange(len(area))*2
    coords=np.r_[u,u+1,u,u+1],np.r_[u,u+1,u+1,u]

    def evaluate(x):
        terms,grad,diag,cross=direction_terms((a@x+constant).reshape(-1,2),axes)
        value=area@terms+.5*(screen@((x-target)**2)+bind@((x-before[free])**2))
        return value,grad,diag*area[:,None],cross*area

    x=model.xyz[ids[free],2].astype(float)*scale
    state=evaluate(x)
    costs=[float(state[0])]
    for _ in range(8):
        value,grad,diag,cross=state
        rhs=a.T@(grad*area[:,None]).ravel()+screen*(x-target)+bind*(x-before[free])
        b=sparse.coo_matrix((np.r_[diag[:,0],diag[:,1],cross,cross],coords)).tocsr()
        h=a.T@b@a+sparse.diags(screen+bind)
        move=spsolve(h.tocsr(),rhs,permc_spec="MMD_AT_PLUS_A")
        for power in range(12):
            trial=x-move*(.5**power)
            result=evaluate(trial)
            if result[0]<value:
                break
        if value-result[0]<1.e-8*value:
            break
        state=result
        costs.append(float(result[0]))
        x=trial
    xyz=model.xyz.copy()
    xyz[ids[free],2]=(x/scale).astype("f")
    if len(costs)<2 or not np.isfinite(x).all():
        raise ValueError("Direction optimisation stalled")
    return Surface(xyz,model.faces,model.prior),np.round(costs,6).tolist()


def separation(mesh,pairs,side):
    if side not in (-1,1) or not len(pairs):
        raise ValueError("Check overlap")
    a,b=pairs.T
    gap=side*(mesh.xyz[b,2]-mesh.xyz[a,2])*1000
    if not (gap>0.).all() or not np.array_equal(mesh.xyz[a,:2],mesh.xyz[b,:2]):
        raise ValueError("Lost front order or projection")
    return dict(pairs=len(a),gapMm=np.percentile(gap,[0,50,100]).round(5).tolist())


def anchor_faces(faces,count,uncut):
    """Cyclically order cut faces with stamped grid vertices first.

    The rasteriser evaluates barycentric offsets from the first vertex.
    Starting on a fractional cut can create a rounding residual on an exact
    lattice sample. Keep the existing vertices, winding and triangle IDs.
    """
    fixed=faces<count
    rows=np.flatnonzero(fixed.any(axis=1)&(faces>=uncut).any(axis=1))
    start=(fixed[rows]&~np.roll(fixed[rows],1,axis=1)).argmax(axis=1)
    out=faces.copy()
    out[rows]=faces[rows[:,None],(start[:,None]+np.arange(3))%3]
    return out


def fit(photo,mesh,support,z,n,*,angular_fit,lower,separate):
    """Start from the pre-cut chart. Keep every observed coordinate and ray."""
    v=photo.view
    constraints=[]
    records=[]
    paths=[fold.joint_trace(t,n,z) for t in fold.tracks(v,z,n)]
    if not paths or separate and not lower:
        raise ValueError("Check overlap schedule")
    for path in paths:
        data=fold.stencil(v,mesh,path)
        if angular_fit:
            mesh,energy=angular(v,z,n,path,data)
        else:
            mesh,_=fold.solve(v,z,n,path,data)
            energy=[]
        constraints.append((data["pairs"],path.side))
        records.append(dict(kind="vertical",begin=path.start,end=path.end,energy=energy))
    if lower:
        spans=crossings(v,photo.rgb,z)
        if not spans:
            raise ValueError("No matching image and range edges")
        for edge in spans:
            chart,depth,axes,path=turn(v,z,n,edge)
            data=fold.stencil(chart,mesh,path,cut=separate,radius=16)
            mesh,_=fold.solve(chart,depth,axes,path,data,length=.016,power=1.,confidence=1.)
            if separate:
                constraints.append((data["pairs"],path.side))
            records.append(dict(kind="horizontal",begin=int(edge.x[0]),end=int(edge.x[-1]),
                                rows=edge.y.round(4).tolist(),cut=separate))
    xyz=mesh.xyz.astype("f").astype(float)
    mesh=Surface(xyz,anchor_faces(mesh.faces,int(v.foreground.sum()),len(support)),mesh.prior)
    detail=dict(paths=records,banks=[separation(mesh,pairs,side) for pairs,side in constraints])
    extra=np.zeros(len(mesh.xyz)-len(support),"f")
    observation=np.r_[support,extra]
    return mesh,observation,detail
