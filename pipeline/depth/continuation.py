"""Calibrated range continuation with independent camera descent constraints.

A camera owns its own reference rays and denominators. A stiffness matrix
acts on increments. Its coefficient is the worst bounded measurement loss,
so a consistent solution can shed the regulariser continuously. This module
has no mesh-specific, landmark, unit or capture-source assumptions.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.linalg import solve_triangular
from scipy.optimize import minimize,nnls
from scipy.sparse.linalg import splu
from . import fusion
from .relative import Filter
from .rays import face_geometry


@dataclass(frozen=True)
class Channels:
    """Search lengths in world units. The final score has no sampling floor."""
    depth: float = 0.
    relief: tuple = ()

    def __post_init__(self):
        if not np.isfinite(self.depth) or self.depth<0 or any(
                len(b)!=2 or not np.isfinite(b).all() or min(b)<=0 for b in self.relief):
            raise ValueError('Need a nonnegative range size and positive relief scales')


def _residuals(error,support,channels,pitch):
    # The Jacobian of the normalised Gaussian is not self-adjoint at holes.
    # Mask after the forward pass and before the reverse pass.
    floor=2./pitch
    yield error,max(floor,channels.depth),None
    if channels.relief:
        full=np.zeros(support.shape,float)
        full[support]=error
        for radius,limit in channels.relief:
            op=Filter(support.astype(float),radius*pitch)
            yield op.apply(full)[support],max(floor,limit),op


def risk(v,t,view,channels,*,derivatives=None,occluder=None):
    """Bounded losses and negative control gradients at fixed first hits.

    Fixed inserts affect values and neighbourhood means, but cannot provide
    a derivative with respect to the skin behind them. Missing samples add
    one unit of loss per channel and have no first-hit derivative.
    """
    hit,b,z=view.render(v,t)
    if occluder is not None:
        e,_,d=view.render(*occluder)
        solid=(e>=0)&((hit<0)|(d>z))
        z[solid]=d[solid]
        hit[solid]=-2
    valid=view.valid&(hit!=-1)
    n=int(view.valid.sum())
    missing=n-int(valid.sum())
    error=view.z[valid].astype(float)-z[valid]
    values,gradients=[],[]
    if derivatives is not None:
        normals,planes=derivatives
        index=hit[valid]
        supported=index>=0
        index=index[supported]
        uv=b[valid][supported].astype(float)
        bary=np.c_[1.-uv.sum(axis=1),uv]
        projected=normals@view.camera.R[2]
        cosine=projected[index]
        inv=np.divide(1.,cosine,out=np.zeros_like(cosine),where=cosine!=0.)
    for residual,width,op in _residuals(error,valid,channels,view.camera.scale):
        r2=(residual/width)**2
        values.append(float((missing+np.sum(r2/(1.+r2)))/n))
        if derivatives is None:
            continue
        rate=2.*residual/(n*width**2*(1.+r2)**2)
        if op is not None:
            image=np.zeros(valid.shape,float)
            image[valid]=rate
            rate=op.adjoint(image)[valid]
        load=rate[supported]*inv
        rhs=np.column_stack([np.bincount(index,weights=w*load,minlength=len(t)) for w in bary.T])
        gradients.append(planes.T@rhs.ravel())
    return values,gradients


def _system(A,rhs,goals):
    factor=splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A')
    original=factor.solve(np.asarray(rhs,dtype=float))
    G=np.column_stack(goals)
    if G.shape[0]!=len(rhs) or not np.isfinite(G).all() or not np.isfinite(original).all():
        raise ValueError('Nonfinite direction or incompatible channel gradients')
    first=G.T@original
    return factor,original,G,first


def project(A,rhs,goals):
    """Metric projection onto all half-spaces g_i^T x >= 0.

    For H=A and unconstrained x0, write x=x0+H^-1 G λ. The nonnegative
    dual variables minimise 0.5 λ^T S λ + λ^T G^T x0 where S=G^T H^-1 G.
    Only this small dense Gram matrix scales with the channel count.
    Normalising columns makes the constraint independent of risk units.
    """
    factor,original,G,first=_system(A,rhs,goals)
    x=original
    if np.any(first<0.):
        Y=factor.solve(G)
        length=np.sqrt(np.maximum(0.,np.einsum('ij,ij->j',G,Y)))
        active=length>0.
        G0=G[:,active]/length[active]
        Y0=Y[:,active]/length[active]
        gram=G0.T@Y0
        gram=.5*(gram+gram.T)
        # Duplicate cameras and opposite pressures can make the dual
        # singular. The primal is unique. This is purely numerical damping.
        eps=np.finfo(float).eps*max(1,len(gram))**2
        L=np.linalg.cholesky(gram+eps*np.eye(len(gram)))
        right=solve_triangular(L,-(G0.T@original),lower=True)
        weights,_=nnls(L.T,right,maxiter=max(30,10*len(gram)))
        x=original+Y0@weights
    return x,dict(unconstrained=first.tolist(),projected=(G.T@x).tolist())


def joint(A,rhs,goals):
    """Maximise the smallest cosine to a protected descent direction.

    Use the data-plus-stiffness metric. In its whitened coordinates, let
    p be the point of minimum norm in the convex hull of normalised descent
    directions. For every unit input direction u the projection inequality
    gives u.p >= p.p. The unit vector along p therefore attains the largest
    possible minimum directional cosine, ||p||. If p vanishes there is no
    strictly positive choice. Keep the original non-worsening projection.
    """
    factor,original,G,first=_system(A,rhs,goals)
    record=dict(unconstrained=first.tolist(),projected=first.tolist())
    if not (first<0.).any():
        return original,record
    Y=factor.solve(G)
    norm2=np.einsum('ij,ij->j',G,Y)
    active=norm2>0.
    if not active.any():
        return project(A,rhs,goals)
    length=np.sqrt(norm2[active])
    Y0=Y[:,active]/length
    S=(G[:,active]/length).T@Y0
    S=.5*(S+S.T)
    n=len(S)
    guess=np.full(n,1./n)
    def energy(x):
        y=S@x
        return float(x@y)*.5,y
    result=minimize(energy,guess,jac=True,bounds=[(0.,1.)]*n,method='SLSQP',
        constraints=dict(type='eq',fun=lambda x: x.sum()-1.,jac=lambda x: np.ones_like(x)),
        options=dict(ftol=1.e-14,maxiter=10*n))
    alpha=result.x
    height=S@alpha
    radius2=float(alpha@height)
    if not result.success or height.min()<=0. or radius2<=np.finfo(float).eps*n**2:
        x,record=project(A,rhs,goals)
        record['fallback']=str(result.message)
        return x,record
    scale=np.sqrt(float(original@rhs)/radius2)
    x=(Y0@alpha)*scale
    record.update(projected=(G.T@x).tolist(),weights=alpha.tolist(),minimumCosine=float(height.min()/np.sqrt(radius2)),
                  upperCosine=float(np.sqrt(radius2)),active=np.flatnonzero(active).tolist())
    return x,record


def _variables(v,t,views,maps,channels,protected,strength,damping,prior,occluder,direction):
    n,_=face_geometry(v,t)
    planes=fusion.plane_rows(maps,t,n)
    H=np.zeros((len(t),3,3))
    force=np.zeros((len(t),3))
    stats,goals={},[]
    for o in views:
        width=max(channels.depth,2./o.camera.scale)
        h,g,stats[o.name]=fusion.moments(v,t,n,o,fusion.Settings(width=width),occluder)
        H+=h
        force+=g
        if o.name in protected:
            _,directions=risk(v,t,o,channels,derivatives=(n,planes),occluder=occluder)
            goals.extend(directions)
    W=sparse.bsr_matrix((H,np.arange(len(t)),np.arange(len(t)+1)),shape=(3*len(t),)*2)
    A=(planes.T@(W@planes)).tocsc()
    rhs=planes.T@force.ravel()
    peak=A.diagonal().max()
    if not np.isfinite(peak) or peak<=0:
        raise ValueError('No movable, observed surface')
    if prior is not None:
        A=A+strength*prior
    A.setdiag(A.diagonal()+damping*peak)
    x,record=direction(A,rhs,goals)
    record.update(views=stats,regularisation=strength,damping=damping)
    return x,record


def solve(v,t,views,maps,*,channels=Channels(),prior=None,iterations=24,protected=None,
          occluder=None,check=None,joint_descent=False):
    """Return a trial surface and auditable costs, including every rejection.

    The reference for the camera ceilings is the input surface. Every
    accepted iterate improves the summed risk and remains within *each*
    input ceiling. This allows temporary changes while crossing a visibility
    boundary. With joint_descent, a threatened channel triggers a direction
    with the largest common cosine. The caller still checks the final export.
    """
    direction=joint if joint_descent else project
    views=tuple(views)
    names=tuple(o.name for o in views)
    required=set(names if protected is None else protected)
    if not required or not required.issubset(names) or len(set(names))!=len(names):
        raise ValueError('Expected distinct views and a nonempty protected subset')
    if not isinstance(iterations,int) or iterations<=0:
        raise ValueError('Expected a positive iteration count')
    if prior is not None and prior.shape!=(maps[0].shape[1],)*2:
        raise ValueError('Prior must act on the control basis')
    def losses(vertices):
        byview={o.name:risk(vertices,t,o,channels,occluder=occluder)[0]
                for o in views if o.name in required}
        return byview,np.asarray(list(byview.values()))
    points=np.array(v,dtype=float,copy=True)
    byview,initial=losses(points)
    current=initial
    history=[]
    damping=1./16.
    for _ in range(iterations):
        record=dict(before=byview,trials=[])
        history.append(record)
        strength=float(current.max())
        if not strength:
            break
        x,system=_variables(points,t,views,maps,channels,required,strength,damping,prior,occluder,direction)
        delta=fusion.apply(maps,x)
        peak=float(np.linalg.norm(delta,axis=1).max())
        record.update(system=system,peak=peak)
        if not peak:
            break
        radius=max(channels.depth,max(2./o.camera.scale for o in views),
                   max(s['rangeP95'] for s in system['views'].values()))
        gain=min(1.,radius/peak)
        for _ in range(7):
            trial=points+gain*delta
            trace=dict(gain=gain)
            record['trials'].append(trace)
            if check is None or check(points,trial):
                observed,value=losses(trial)
                trace['loss']=observed
                if np.all(value<=initial) and value.sum()<current.sum():
                    points,byview,current=trial,observed,value
                    damping=max(fusion.Settings().ridge,damping/4.)
                    record.update(after=observed,accepted=gain)
                    break
            else:
                trace['blocked']=True
            gain*=.5
        else:
            if damping>=1.:
                break
            damping*=4.
    return points,history
