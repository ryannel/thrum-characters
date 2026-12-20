"""Restore projected contours on a fitted surface with frozen camera measurements.

Every iteration re-renders the current surface. Boundary evidence needs
two opposing cameras. Normal residuals provide a screen-space translation
estimate on the primary high-detail observations. The unknowns are 3-D
control point displacements. Source pixels and camera poses never move.
"""
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from base import unit,normals,ramp
from conform import neighbor
from depth import silhouette,retention
from raster import interp,raster,sample
from clay import balance,depth_fit,strain,margins
from .fields import measurement


class Detector:
    def __init__(self,view,domain,pitch,weight):
        self.weight=weight
        ratio=pitch/view.camera.scale
        self.camera=view.camera.resample(ratio)
        self.shape=tuple(np.round(np.array(view.z.shape)*ratio).astype(int))
        grid=np.dstack(np.meshgrid(np.arange(self.shape[1]),np.arange(self.shape[0]))).astype('f')
        xy=(grid+.5)/np.float32(ratio)-.5
        def shrink(a):
            z=cv2.GaussianBlur(a,(0,0),.5/ratio)
            return cv2.remap(z,xy,None,cv2.INTER_LINEAR)
        n=shrink(view.normal)
        self.ok=(shrink(view.valid.astype('f'))>.98)&(np.linalg.norm(n,axis=2)>.65)
        self.n=np.float32(unit(n))
        self.mask=shrink(domain.astype('f'))>=.5
        a=self.mask.astype('uint8')
        signed=cv2.distanceTransform(a,cv2.DIST_L2,5)-cv2.distanceTransform(1-a,cv2.DIST_L2,5)
        self.sdf=cv2.GaussianBlur(signed,(0,0),1.)/pitch
        self.grad=np.dstack(np.gradient(self.sdf)[::-1])*pitch
        self.axes=self.camera.R[:2]*np.array([[1],[-1]])

    def edge(self,peer,v,t,hit,bar,length,limit,fine,tolerance):
        curves,_=cv2.findContours((hit>=0).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        if not curves:
            return
        xy=np.vstack([q[:,0] for q in curves])
        x,y=xy.T
        ok=(x>1)&(y>1)&(x<self.shape[1]-2)&(y<self.shape[0]-2)
        x,y=xy[ok].T
        pitch=self.camera.scale
        excess=(.5/pitch-self.sdf[y,x]).astype(float)
        g=unit(self.grad[y,x])@self.axes
        w=length/pitch/np.sqrt(1+(excess/(limit*2))**2)
        xyz=interp(v,t,hit[y,x],bar[y,x])
        behind=peer.camera.project(xyz)[:,:2]
        px,py=behind.T
        inside=(px>1)&(py>1)&(px<peer.shape[1]-2)&(py<peer.shape[0]-2)
        other=-sample(peer.sdf,behind)
        w*=np.clip((np.minimum(other,excess)-tolerance)/fine,0,1)*inside
        return y,x,g,np.maximum(0,excess-tolerance),w


def increment(v,t,skin,frames,opposite,limits,weights,stencil,active,base,tri,reach,penalty,outline,normal):
    # Lump the per-ray quadratic forms onto their three barycentric sites
    # before projecting through the two subdivision levels.
    D=np.zeros((len(v),3,3))
    P=np.zeros_like(v)
    vn=normals(v,skin)
    def scatter(i,b,H,L,w):
        for j in range(3):
            mass=b[:,j]*w
            ids=i[:,j]
            for a in range(3):
                P[:,a]+=np.bincount(ids,mass*L[:,a],minlength=len(v))
                for f in range(a+1):
                    D[:,a,f]+=np.bincount(ids,mass*H[:,a,f],minlength=len(v))
    for key,o in frames.items():
        h,bar,_=raster(o.camera.project(v),t,*o.shape[::-1])
        pitch=o.camera.scale
        if key in opposite:
            rows=o.edge(frames[opposite[key]],v,t,h,bar,reach,*limits)
            if rows is not None:
                y,x,g,d,w=rows
                b=bar[y,x].astype(float)
                scatter(t[h[y,x]],np.c_[1.-b.sum(1),b],g[:,None,:]*g[:,:,None],
                        d[:,None]*g,w*outline*o.weight)
        if normal and key in ('front','atlasFront'):
            good=h>=0
            pred=np.zeros_like(o.n)
            pred[good]=np.float32(unit(interp(vn,t,h[good],bar[good]))@o.camera.R.T)
            def smooth(f):
                return cv2.GaussianBlur(f,(0,0),reach*.5*pitch)
            valid=o.ok&good
            y,x=np.nonzero(valid&(smooth(valid.astype('f'))>.80))
            b=bar[y,x]
            # Differentiate only the rendered normal field. A step that
            # translates the model to the right shifts the image by +du.
            aa=smooth(pred)
            gx,gy=(cv2.Sobel(aa,-1,dx,dy,ksize=3,scale=pitch/8)[y,x] for dx,dy in [(1,0),(0,1)])
            M=np.stack((gx,gy),axis=2)@o.axes
            diff=(aa-smooth(o.n))[y,x]
            wt=limits[0]**2/(1.+np.sum(diff**2,axis=1))
            H=np.einsum('nki,nkj,n->nij',M,M,wt)
            L=np.einsum('nki,nk,n->ni',M,diff,wt)
            scatter(t[h[y,x]],np.c_[1.-b.sum(1),b],H,L,np.full(len(y),o.weight/pitch**2))
    op,_=retention.operator(base,tri,reach)
    rhs=stencil.T@(P*weights[:,None])
    prior=op[active][:,active]
    blocks=[[None]*3 for _ in range(3)]
    for i in range(3):
        for j in range(i+1):
            a=stencil.T@(sparse.diags(D[:,i,j]*weights)@stencil)
            blocks[i][j]=blocks[j][i]=a+prior*penalty if i==j else a
    matrix=sparse.bmat(blocks,format='csc')
    x=splu(matrix,permc_spec='MMD_AT_PLUS_A').solve(rhs.T.ravel())
    step=np.zeros_like(base)
    step[active]=x.reshape(3,-1).T
    step,info=strain.limit(base,tri,step,~active,bound=.48)
    return stencil@step[active],info


def proposal(body,v,skin,cut,native,raw,span,limits):
    base,tri,active,_,stencil,_=balance.basis(body,skin,span,depth_fit.Recipe())
    stencil=stencil[:,active].tocsr()
    length=span*limits['local']['sigmaSpan']
    fine=span*limits['fine']['sigmaSpan']
    scales=(span*limits['depth']['toleranceSpan'],fine,span*limits['fine']['toleranceSpan'])
    frames={}
    primary=('atlasFront' if 'atlasFront' in raw['views'] else 'front','left','rear','right')
    for key in dict.fromkeys((*primary,'front')):
        o=measurement(native,key,raw,normals=True)
        with np.load(native/(key+'.npz'),allow_pickle=False) as rec:
            domain=rec['domain']
        split='atlasFront' in primary and key in ('front','atlasFront')
        frames[key]=Detector(o,domain,2.5*62.5/span,.5 if split else 1.)
    pairs=silhouette.pairs({k:frames[k] for k in primary})
    opposite={a:b for i,j in pairs for a,b in ((i,j),(j,i))}
    w=ramp(-2.2,-1.7,v[:,1]/span)
    estimate=v.copy()
    steps=[]
    for r,penalty,gain,weight,use_normals in [(2*length,1.,1.,12.,False),(length,1.,1.,6.,False),
                                              (length,.025,.75,.5,True),(length/2,.025,.75,.5,True)]:
        dv,stats=increment(estimate,cut,skin,frames,opposite,scales,w,stencil,active,base,tri,
                           r,penalty,weight,use_normals)
        estimate+=gain*dv
        steps.append(dict(reach=r,normal=use_normals,strain=stats,peak=np.linalg.norm(dv,axis=1).max()))
    step,stats=strain.limit(v,skin,estimate-v,np.all(estimate==v,axis=1),bound=.72)
    x,contacts=margins.backtrack(v,v+step,sparse.eye(len(v),format='csr'),cut,neighbor(len(v),skin),expand=True)
    return x,dict(pairs=pairs,steps=steps,strain=stats,contacts=contacts)

