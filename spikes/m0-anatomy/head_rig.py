"""Nine ordinary deform bones. Blendable local shape keys before linear skinning."""
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from trial import CHANNELS, gaze, jaw, jaw_space, neutral
from thrum_pipeline.export.reduction import reduced,skin

JOINTS=['Head','Jaw','Gaze.L','Gaze.R']+[f'Tongue.{k+1:02}' for k in range(5)]
PARENTS=[-1,0,0,0,1,4,5,6,7]


def rigid_fit(v,p,w):
    """Fit only the articulated blade. The jaw and arches never come from a fit."""
    a=w@v
    b=w@p
    u,_,vt=np.linalg.svd((v-a).T@(w[:,None]*(p-b)))
    r=vt.T@u.T
    if np.linalg.det(r)<0:
        vt[-1]*=-1
        r=vt.T@u.T
    return r,b-r@a


class HeadRig:
    def __init__(self,trial):
        self.trial=trial
        m=trial.model
        p=trial.parts['Tongue'][0]
        along=(p[:,1].max()-p[:,1])/np.ptp(p[:,1])
        w=np.exp(-((along[:,None]-np.linspace(0,1,5))/.19)**2)
        w/=w.sum(1,keepdims=True)
        self.fit=w.T/w.sum(0)[:,None]
        self.pivots=np.vstack(([0.,52.,0.],m.pivot,*m.eyes.values(),self.fit@p))
        self.weights={}
        for k,(v,t) in trial.parts.items():
            W=np.zeros((len(v),len(JOINTS)))
            if k.startswith('Eye'):
                W[:,2 if k=='EyeLeft' else 3]=1
            elif k=='Tongue':
                W[:,4:]=w
                # No take samples enter this four-weight reduction. The tongue
                # uses the identity stencil and its rest-space lever arms.
                W=reduced(sparse.eye(len(p),format='csr'),p*.001,W,p*.001,self.pivots*.001,PARENTS)
            else:
                W[:,1]=m.jaw_weights[k]
                W[:,0]=1-W[:,1]
            if not np.allclose(W.sum(1),1) or W.min()<-1.e-10 or np.count_nonzero(W>0,axis=1).max()>4:
                raise ValueError(f'Bad weights on {k}')
            self.weights[k]=W

    def matrices(self,c,pos):
        """Absolute bind-to-pose operators in the study's millimetre space."""
        m=self.trial.model
        mat=np.repeat(np.eye(4)[None],len(JOINTS),axis=0)
        r,t=jaw(c,m.pivot)
        mat[1,:3,:3]=r
        mat[1,:3,3]=t
        for j,eye in enumerate(m.eyes.values(),2):
            mat[j,:3,:3]=gaze(c)
            mat[j,:3,3]=eye-gaze(c)@eye
        v=self.trial.parts['Tongue'][0]
        p=(pos['Tongue']-t)@r
        for j,w in enumerate(self.fit,4):
            q,d=rigid_fit(v,p,w)
            mat[j,:3,:3]=r@q
            mat[j,:3,3]=r@d+t
        return mat

    def local(self,k,mat,p):
        v=self.trial.parts[k][0]
        if k=='Tongue':
            affine=(self.weights[k]@mat[:,:3].reshape(-1,12)).reshape(-1,3,4)
            lhs=affine[:,:,:3]
            d=np.linalg.solve(lhs,(p-affine[:,:,3])[:,:,None])[:,:,0]-v
        else:
            d=jaw_space(p,self.weights[k][:,1],(mat[1,:3,:3],mat[1,:3,3]),True)-v
        if not np.allclose(skin(v+d,self.weights[k],mat[:,:3]),p,atol=1.e-8,rtol=0):
            raise ValueError('Inverse skin failed')
        return d

    def controls(self):
        # Rest-referenced native channels with the gross jaw rotation already
        # removed. Secondary curves below carry only non-linear interactions.
        m=self.trial.model
        result={}
        for key in CHANNELS:
            c=neutral(**{key:1.})
            # At full seal all other channels are idle. Make that key the
            # solved wet line itself so a grazing ray cannot pass through
            # the rounding error of hundreds of signed interactions.
            p=(self.trial.solve(c) if key=='seal' else m.pose(c))['Body']
            w=m.jaw_weights['Body']
            d=jaw_space(p,w,jaw(c,m.pivot),True)-self.trial.parts['Body'][0]
            if abs(d).max()>1e-6:
                result['Local.'+key]=d
        return result


def factor(delta,controls=None,score=None,tolerance=.00012):
    """Separate semantic shapes from a compact set of exact sampled residuals.

    Find the temporal eigenvectors only on vertices which move. Normalise
    coefficients for ordinary signed Blender sliders. Reject any measurable
    loss before writing a key. The GLB probe uses its own small control set.
    """
    controls=controls or {}
    n,f,_=delta.shape
    residual=delta.reshape(n,-1)
    if controls:
        C=np.stack([score[:,CHANNELS.index(k[6:])] for k in controls],1)
        basis=np.asarray(list(controls.values())).reshape(len(controls),-1)
        residual-=C@basis
        for k,c in zip(controls,C.T):
            yield k,controls[k],c
    ids=np.flatnonzero(abs(residual).max(0)>1.e-8)
    if not len(ids):return
    values=np.ascontiguousarray(residual[:,ids])
    lam,vec=np.linalg.eigh(values@values.T)
    keep=np.flatnonzero(lam>tolerance**2*.001)[::-1]
    codes=vec[:,keep]
    codes/=np.max(abs(codes),axis=0)
    ranges=np.einsum("ij,ij->j",codes,codes)
    vectors=(codes.T@values)/ranges[:,None]
    error=np.abs(values-codes@vectors).max()
    if error>tolerance:
        raise ValueError(f'Lost {error:g} mm while factoring morphs')
    for j,(d,c) in enumerate(zip(vectors,codes.T)):
        change=np.zeros(f*3)
        change[ids]=d
        yield f'Interaction.{j+1:03d}',change.reshape(f,3),c


def pose_curves(arm,world,parents=PARENTS,names=JOINTS,label='Head performance'):
    from body.build import action,fcurve
    bag=action(arm,label)
    for i,name in enumerate(names):
        base=np.asarray(arm.data.bones[name].matrix_local)
        parent=parents[i]
        relative=world[:,i]
        if parent!=-1:
            relative=np.linalg.inv(world[:,parent])@relative
        basis=np.linalg.inv(base)@relative@base
        quat=Rotation.from_matrix(basis[:,:3,:3]).as_quat(scalar_first=True)
        quat[1:]*=np.cumprod(np.where((quat[1:]*quat[:-1]).sum(1)<0,-1.,1.))[:,None]
        bone=arm.pose.bones[name]
        bone.rotation_mode='QUATERNION'
        for prop,values in [('rotation_quaternion',quat),('location',basis[:,:3,3])]:
            for j,y in enumerate(values.T):
                if np.max(abs(y-y[0]))>1.e-10 or abs(y[0]-(prop.startswith("r") and j==0))>1.e-10:
                    fcurve(bag,bone.path_from_id(prop),y,j)

