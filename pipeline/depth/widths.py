"""Slide a range surface only along its own rays to match transverse outlines."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import cv2


def contacts(v,axis,camera,domain):
    # Transverse views see motion along the primary ray as horizontal motion.
    # Work in the actual camera frame including its pitch and roll.
    dx,dy,_=camera.R@axis
    if abs(dx)<.2:
        raise ValueError('Insufficient horizontal separation for width constraints')
    sign=np.sign(dx)
    h,w=domain.shape
    obs=domain.any(axis=1)
    target=(w-1-np.argmax(domain[:,::-1],axis=1) if dx>0 else np.argmax(domain,axis=1))
    u=camera.project(v)
    y=np.rint(u[:,1]).astype(int).clip(0,h-1)
    x=sign*u[:,0]
    best=np.full(h,-np.inf)
    np.maximum.at(best,y,x)
    ids=np.full(h,-1)
    ok=x==best[y]
    ids[y[ok]]=np.flatnonzero(ok)
    rows=np.flatnonzero(obs&(ids>=0)&(target>0)&(target<w-1)&(np.arange(h)>0)&(np.arange(h)<h-1))
    slope=np.gradient(cv2.GaussianBlur(target.astype(float)[:,None],(1,0),camera.scale*.5).ravel())
    derivative=dx+dy*slope[rows]
    delta=(target[rows]-u[ids[rows],0])/camera.scale
    weight=1/np.sqrt(1+slope[rows]**2)
    return ids[rows],delta,derivative,weight


def laplace(n):
    D=sparse.diags([-1.,1.],[0,1],shape=(n-1,n))
    return D.T@D


def adjust(z,mask,camera,peers,length,uncertainty):
    """Solve for smooth depth corrections on a physical grid. No lateral warp."""
    axis=camera.R[2]
    h,w=mask.shape
    y,x=np.nonzero(mask)
    pitch=camera.scale
    v=camera.unproject(np.c_[x,y,z[mask]])
    out=z.copy()
    history=[]
    for step in (length, length/2):
        distance=step*pitch
        m,n=max(4,round(h/distance)),max(4,round(w/distance))
        M=sparse.kron(laplace(m),sparse.eye(n))+sparse.kron(sparse.eye(m),laplace(n))
        # Elastic penalty and thin-plate penalty on the change, never on relief.
        lhs=(.004*sparse.eye(m*n)+.16*M+1.6*(M@M)).tocsc()
        rhs=np.zeros(n*m)
        stats=[]
        for c,domain in peers:
            ids,d,g,r=contacts(v,axis,c,domain)
            i=(x[ids]+.5)*n/w-.5
            j=(y[ids]+.5)*m/h-.5
            a=i.astype(int).clip(0,n-2)
            b=j.astype(int).clip(0,m-2)
            p,q=i-a,j-b
            A=sparse.coo_matrix(((g[:,None]*np.column_stack([(1-p)*(1-q),p*(1-q),(1-p)*q,p*q])).ravel(),
                (np.repeat(np.arange(len(ids)),4),((a+b*n)[:,None]+[0,1,n,n+1]).ravel())),shape=(len(ids),m*n)).tocsr()
            mass=6*r/(step*c.scale*(1+(d/(step+uncertainty))**2))
            lhs+=A.T@sparse.diags(mass)@A
            rhs+=A.T@(mass*d)
            stats.append(dict(rows=len(ids),absoluteMedian=float(np.median(abs(d)))))
        control=spsolve(lhs,rhs).reshape(m,n)
        change=cv2.resize(control,(w,h),interpolation=cv2.INTER_CUBIC)[mask]
        v+=change[:,None]*axis
        out[mask]+=change
        history.append(dict(step=step,maxMotion=float(abs(change).max()),views=stats))
    return out,history
