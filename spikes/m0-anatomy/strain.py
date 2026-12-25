"""Bound the deformation gradient of trial poses. Gate execution is independent."""
from functools import lru_cache
import ctypes as C
import numpy as np
from trial import HERE,OUT
import hashlib,subprocess,sys,os

@lru_cache(maxsize=1)
def _load():
    source=HERE/'strain.cpp'
    target=OUT/'bin'/('strain-'+hashlib.sha256(source.read_bytes()).hexdigest()[:16]+'.dylib')
    target.parent.mkdir(exist_ok=True,parents=True)
    if not target.is_file():
        temp=target.with_suffix('.'+str(os.getpid())+'.tmp')
        flags=[]
        if sys.platform=="darwin":
            sdk=subprocess.check_output(['xcrun','--show-sdk-path'],text=True).strip()
            flags=['-isystem',sdk+'/usr/include/c++/v1']
        subprocess.run(['clang++',*flags,'-std=c++17','-O3','-fPIC','-shared',str(source),'-o',str(temp)],check=True)
        temp.replace(target)
    dll=C.CDLL(str(target))
    fn=dll.correct
    d=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS')
    fn.argtypes=[d,d,i,C.c_int,d,C.c_int,i,d,C.c_int,d,C.c_int]
    fn.restype=C.c_double
    fn.interleave=dll.interleave
    fn.interleave.argtypes=[d,d,i,C.c_int,C.c_int,C.c_int,d,C.c_int]
    fn.interleave.restype=C.c_int
    return fn


def temporal(rest,tri,sequence,mass):
    """Keep projected endpoints safe under linear time interpolation."""
    dst=np.array(sequence,dtype=float,order='C',copy=True)
    if dst.shape[1:]!=rest.shape or dst.shape[:2]!=mass.shape:
        raise ValueError('Bad temporal coordinates')
    if np.min(mass)<0 or tri.min()<0 or tri.max()>=len(rest):
        raise ValueError('Bad temporal weights or topology')
    count=_load().interleave(np.ascontiguousarray(rest,float),dst,np.ascontiguousarray(tri,'i'),
        len(tri),len(rest),len(dst),np.ascontiguousarray(mass,float),56)
    if not np.isfinite(dst).all():raise ValueError('Non-finite temporal response')
    return dst,count

def limit(v,p,t,steps=96,mass=None,pairs=(),eyes=(),polish=0):
    """Position projection, in mm. Mass is inverse mass, low for contact anchors."""
    if v.shape!=p.shape or v.shape[1]!=3 or t.shape[1]!=3 or t.min()<0 or t.max()>=len(v):
        raise ValueError('Bad geometry')
    if mass is None:
        mass=np.ones(len(p))
    if mass.shape!=(len(v),) or mass.min()<0:
        raise ValueError('Bad weights')
    y=np.array(p,dtype=float,order='C',copy=True)
    active=np.any(np.any(np.abs(p-v)>.000001,axis=1)[t],axis=1)
    if not active.any():
        return y
    # A two-ring collar allows local pressure to propagate across the
    # otherwise unanimated boundary. Audit the whole mesh afterwards.
    for _ in range(2):
        hit=np.zeros(len(v),bool)
        hit[t[active]]=True
        active=hit[t].any(1)
    sel=np.ascontiguousarray(t[active],'i')
    rows=np.ascontiguousarray(pairs,float).reshape(-1,4)
    ix=np.ascontiguousarray(rows[:,:3],'i')
    if ix.size and (ix.min()<0 or ix.max()>=len(v)):
        raise ValueError('Contact index out of bounds')
    spheres=np.ascontiguousarray(eyes,float).reshape(-1,3)
    residual=_load()(np.ascontiguousarray(v,float),y,sel,len(sel),np.ascontiguousarray(mass,float),steps,
            ix,np.ascontiguousarray(rows[:,3]),len(rows),spheres,len(spheres))
    if polish and (residual>.002 or len(rows)):
        y=refine(v,y,t,pairs,eyes,mass,iterations=polish)
    if not np.isfinite(y).all():raise ValueError('Non-finite corrective')
    return y


def refine(rest,seed,tri,pairs=(),eyes=(),mass=None,iterations=32,depth=()):
    """Polish the few stiff corners remaining after local projection.

    Solve the active singular value, area, signed area and sphere constraints
    together. Eliminate wet-edge dependents so anchors may slide in unison.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    n=len(rest)
    src=seed.copy()
    rows=np.asarray(pairs,float).reshape(-1,4)
    a,b,c=rows[:,:3].T.astype(int)
    w=rows[:,3,None]
    guard=np.asarray(depth,float).reshape(-1,5)
    inner,first,last=guard[:,:3].T.astype(int)
    ratio,pad=guard[:,3:].T
    if np.isin(a,np.r_[b,c]).any():
        raise ValueError('Nested rim interpolation')
    def mate():
        src[a]=w*src[b]+(1-w)*src[c]
    mate()
    free=np.setdiff1d(np.arange(n),a)
    mass=np.ones(n) if mass is None else np.asarray(mass)
    scatter=sparse.csr_matrix((np.r_[np.ones(len(free)),w[:,0],1-w[:,0]],
                             (np.r_[free,a,a],np.r_[free,b,c])),shape=(n,n))
    scatter=scatter@sparse.diags(np.sqrt(mass))
    mask=np.linalg.norm(src-rest,axis=1)>1.e-7
    changed=tri[mask[tri].any(1)]
    active=np.zeros(n,bool);active[changed]=True
    region=tri[active[tri].any(1)]
    if not len(region):
        return src
    # T maps the three vertex positions to two unit material tangents.
    p,q,r=rest[region].transpose(1,0,2)
    e=q-p
    f=r-p
    length=np.linalg.norm(e,axis=1)
    normal=np.cross(e,f)
    area=np.linalg.norm(normal,axis=1)
    normal/=area[:,None]
    g=(e*f).sum(1)/length**2
    T=np.empty((len(region),2,3))
    T[:,0,:]=np.array([-1.,1.,0.])/length[:,None]
    T[:,1,:]=np.stack((g-1,-g,np.ones(len(region))),1)*(length/area)[:,None]

    sphere=[]
    for eye in eyes:
        ii=np.flatnonzero(np.linalg.norm(rest-eye,axis=1)<17)
        sphere.append((ii,eye))
    # Work in the one-ring neighbourhood of each first-pass near miss.
    def metrics(p):
        return (np.linalg.svd(p,compute_uv=False),np.einsum('ij,ij->i',np.cross(p[:,0],p[:,1]),normal))
    tangent=T@src[region]
    s,signed=metrics(tangent)
    mask=(s[:,0]>1.765)|(s[:,1]<.37)|(s.prod(1)<.27)|(signed<.045*s.prod(1))
    touched=region[mask].ravel()
    if not len(touched) and not sphere and not len(guard):
        return src
    active=np.zeros(n,bool)
    active[touched]=True
    active[np.r_[inner,first,last]]=True
    for ii,eye in sphere:
        active[ii[np.linalg.norm(src[ii]-eye,axis=1)<12.48]]=True
    for _ in range(5):
        active[region[active[region].any(1)]]=True
        affected=active[a]|active[b]|active[c]
        active[np.r_[a[affected],b[affected],c[affected]]]=True
    sel=active[region].any(1)
    if not sel.any():
        return src
    region,T,normal=region[sel],T[sel],normal[sel]
    gradmap=sparse.kron(scatter,sparse.eye(3),format='csr')
    local=sparse.csr_matrix((T.ravel(),np.repeat(region,2,axis=0).ravel(),np.arange(2*len(T)+1)*3),shape=(2*len(T),n))
    deriv=sparse.kron(local,sparse.eye(3),format='csr')@gradmap
    columns=np.unique(deriv.indices)
    columns=columns[active[columns//3]]
    if not len(columns):
        return src
    deriv=deriv[:,columns]
    prior=deriv.T@deriv+.14*sparse.eye(len(columns),format='csc')
    gradmap=gradmap[:,columns]
    eye3=np.arange(3)
    for it in range(iterations):
        B=T@src[region]
        left,s,right=np.linalg.svd(B,full_matrices=False)
        high,low=s.T
        area=high*low
        cross=np.cross(B[:,0],B[:,1])
        signed=(cross*normal).sum(1)
        rhs=[];ids=[];vals=[]
        def add(coeff,loss):
            j=loss>1.e-7
            if not j.any():
                return
            values=np.swapaxes(T[j],1,2)@coeff[j]
            rhs.append(loss[j])
            ids.append((3*region[j,:,None]+eye3).reshape(-1,9))
            vals.append(values.reshape(-1,9))
        # Differentiate the two singular values, then their product.
        d_hi=left[:,:,0,None]*right[:,None,0]
        d_lo=left[:,:,1,None]*right[:,None,1]
        d_area=d_hi*low[:,None,None]+d_lo*high[:,None,None]
        d_signed=np.stack((np.cross(B[:,1],normal),np.cross(normal,B[:,0])),1)
        add(-d_hi,high-1.756)
        add(d_lo,.379-low)
        add(d_area,.271-area)
        add(d_signed-.080*d_area,.080*area-signed)
        if len(guard):
            # Keep the underside of a rolled lid behind the wet edge. End
            # points on that edge slide together with their opposing row.
            loss=pad+ratio*src[first,1]+(1-ratio)*src[last,1]-src[inner,1]
            take=loss>1.e-7
            if take.any():
                rhs.append(loss[take]*2)
                cols=np.stack((inner,first,last),axis=1)[take]
                ids.append(np.tile(cols*3+1,(1,3)))
                grad=np.stack((np.ones(len(ratio)),-ratio,ratio-1),axis=1)
                vals.append(np.tile(grad[take]*(2/3),(1,3)))
        for ii,eye in sphere:
            d=src[ii]-eye
            radii=np.linalg.norm(d,axis=1)
            bad=radii<12.48-1e-7
            if bad.any():
                rhs.append(12.48-radii[bad])
                ids.append(np.tile(3*ii[bad,None]+eye3,(1,3)))
                vals.append(np.tile(d[bad]/radii[bad,None]/3,(1,3)))
        if not rhs:
            break
        loss=np.concatenate(rhs)
        J=sparse.csr_matrix((np.concatenate(vals).ravel(),np.concatenate(ids).ravel(),np.arange(len(loss)+1)*9),
                            shape=(len(loss),3*n)) @ gradmap
        delta=np.zeros((n,3))
        delta.ravel()[columns]=spsolve(J.T@J+.046*prior,J.T@loss)
        peak=np.linalg.norm(delta,axis=1).max()
        src+=delta*np.sqrt(mass[:,None])*min(.89,.18/max(peak,1.e-10))
        mate()
    return src
