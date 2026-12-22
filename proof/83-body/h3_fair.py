"""Filter proposed updates on the editable triangles in physical units."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from h3_advance import free_patch,retreat
from h3_closure import surface,normal_fit
from depth.shell import condition


class Screen:
    """One head finite-element operator shared by all three coordinates."""
    def __init__(self,v,faces,fixed,radius):
        if not 0<radius<.1 or not fixed.any() or fixed.all():
            raise ValueError('Require a finite radius and a partial lock')
        ids,t=free_patch(faces,fixed)
        self.ids=ids
        self.t=t
        self.free=~fixed[ids]
        self.active=ids[self.free]
        p=v[ids].astype(float)
        normal=surface.normals(p,t)
        system,_,mass=normal_fit.elements(p,t,normal,normal,radius)
        self.mass=mass[self.free].astype('d')
        a=system.astype('d')[self.free,:]
        self.diff=a-sparse.diags(mass,format='csr')[self.free,:]
        # A mass screen on a triangle stiffness matrix is positive
        # definite. Preserve the symmetric sparsity pattern at the boundary.
        self.lu=splu(a[:,self.free].tocsc(),permc_spec='MMD_AT_PLUS_A',
                     diag_pivot_thresh=0,options={'SymmetricMode':True,'Equil':False})
        self.radius=radius

    def apply(self,field):
        values=np.asarray(field,float)
        return self.lu.solve(self.mass[:,None]*values)

    def smooth(self,v,motion,bend):
        x=self.apply(motion[self.active])
        # Filter displacement a second time near a hard boundary. The
        # curvature term suppresses bumps from the applied steps themselves.
        x=self.apply(.5*motion[self.active]+.5*x)
        if bend:
            x-=(bend/self.radius)**2*self.lu.solve(self.diff@v[self.ids])
        return x


def advance(mesh,kept,views,image,*,steps=6,radius=.010,bend=.002,
            depth=.7,rim=9.,along=False,step=.009,scale=0.):
    v=mesh.xyz.astype('f')
    t=mesh.faces
    fixed=np.zeros(len(v),bool)
    fixed[kept[0]]=1
    if np.all(fixed):
        return mesh,dict(moved=0)
    screen=Screen(v,t,fixed,radius)
    ids=screen.ids
    log=[]
    total=np.zeros((len(ids),3),'f')
    for _ in range(steps):
        move,info=condition.fit_extent(v,t,[image],.38,pitch=.005,depth=depth,rim=rim,
                                 reach=.08,iterations=9,rigidity=0.,floor=.1)
        if along:
            move[:,:2]=0.
        delta=screen.smooth(v,move,bend)
        if along:
            delta[:,:2]=0.
        norm=np.linalg.norm(delta,axis=1)
        delta*=np.minimum(1.,step/np.maximum(norm,1.e-12))[:,None]
        total[screen.free]=delta
        v[ids]=normal_fit.guarded_update(v[ids],screen.t,total)
        log.append(info)
    sensors=[(o.name,o.camera,o.z.shape) for o in views]
    changed,history=retreat(mesh,v.astype(float),sensors,fixed,scale=scale)
    dist=np.linalg.norm(changed.xyz-mesh.xyz,axis=1)
    return changed,dict(moved=int(np.count_nonzero(dist)),retreat=history,
                        limitsMm=np.percentile(dist*1e3,[50,90,99,100]).tolist(),votes=log)
