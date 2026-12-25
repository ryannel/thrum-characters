"""One temporary neck graft, driven by two independent Blender evaluations.

All exported poses use the same material-point map. Body and head correctives
are captured in isolation. No combined performance enters the basis fit.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from trial import OUT
from body.replay import Replay, Y_TO_Z, regions
from body.clay import modesty
from clay import eye_value
from playback import Playback
from collar import adapter
from head_rig import JOINTS, PARENTS
from study import RIGID, digest
from thrum_pipeline.export.reduction import reduced,skin

DEST=OUT/'portable'
ORIGIN=np.array([0.,-.106,1.529])
AXIS=np.eye(4)
AXIS[:3,:3]=Y_TO_Z.T
# Input study frame ranges (inclusive). These are four independent libraries.
CATALOG={'Reach':(62,122),'Twist':(123,183),'Vowel':(1,61),'Blink':(184,244)}
TRACKS={'Reach_AA':('Reach','Vowel'),'Twist_Blink':('Twist','Blink')}
CLIP_LENGTH=61


def affine(mat,p):
    return p@mat[:3,:3].T+mat[:3,3]


def unit(v):
    lengths=np.linalg.norm(v,axis=-1,keepdims=True)
    if lengths.min()<1.e-14:raise ValueError('Undefined normal')
    return v/lengths


def normals(v,t):
    x=v[t]
    ab=np.roll(x,-1,axis=1)-x
    ac=np.roll(x,1,axis=1)-x
    cross=np.cross(ab[:,0],ac[:,0])
    angle=np.arctan2(np.linalg.norm(cross,axis=1)[:,None],(ab*ac).sum(-1))
    values=(unit(cross)[:,None,:]*angle[...,None]).reshape(-1,3)
    return unit(np.column_stack([np.bincount(t.ravel(),val,minlength=len(v)) for val in values.T]))


def inverse_skin(v,w,m,p):
    a=(w@m[:,:3].reshape(-1,12)).reshape(-1,3,4)
    d=np.linalg.solve(a[:,:,:3],(p-a[:,:,3])[:,:,None])[:,:,0]-v
    return d,a[:,:,:3]


def closest_rot(transforms):
    out=transforms.copy()
    out[:,:3,:3]=Rotation.from_matrix(transforms[:,:3,:3]).as_matrix()
    if abs(out-transforms).max()>1.e-5:raise ValueError('Unexpected scale')
    return out


@dataclass
class Part:
    v:np.ndarray
    t:np.ndarray
    uv:np.ndarray
    w:np.ndarray
    light:np.ndarray
    labels:np.ndarray

    def __post_init__(self):
        if not (np.allclose(self.w.sum(1),1) and self.w.min()>=0 and np.count_nonzero(self.w,1).max()<=4):
            raise ValueError('Four-weight invariant failed')
        self.w/=self.w.sum(1,keepdims=True)
        if self.uv.min()<0 or self.uv.max()>1 or not np.isfinite(self.uv).all():
            raise ValueError('Out of tile UV')
        # Retain exact material IDs at every loop split. Numpy rows sort by
        # source ID then UV. No spatial matching in the verification path.
        rows,inv=np.unique(np.c_[self.t.ravel(),self.uv.reshape(-1,2).astype('f')],axis=0,return_inverse=True)
        self.ids=rows[:,0].astype('i')
        if not np.array_equal(np.unique(self.ids),np.arange(len(self.v))):
            raise ValueError('Unused material point')
        self.atlas=rows[:,1:]
        self.indices=inv.reshape(-1,3).astype('i')
        self.n=normals(self.v,self.t)
        self.groups={str(k):np.flatnonzero(self.labels==k) for k in np.unique(self.labels)}

    def inventory(self):
        return dict(vertices=len(self.v),post_split=len(self.ids),triangles=len(self.t),
          triangle_sha256=digest(self.t.astype('<i4')),uv_sha256=digest(self.uv.astype('<f4')),
          uv_bounds=[self.atlas.min(0),self.atlas.max(0)],
          max_weights=np.count_nonzero(self.w,1).max(),
          region_triangles={k:len(v) for k,v in self.groups.items()})


class Bridge:
    def __init__(self):
        h=self.head=Playback('ict','mara')
        r=self.replay=Replay('soma_small')
        s=r.rig
        self.names=list(s.names)+JOINTS[1:]
        self.hid=self.names.index('Head')
        self.n=len(self.names)
        where=np.array([self.names.index(k) for k in JOINTS])
        self.parents=np.array([self.names.index(s.parents[k]) if s.parents[k] else -1 for k in s.names]+
                              [where[k] for k in PARENTS[1:]],int)
        if self.parents[0]!=-1 or (self.parents[1:]>=np.arange(1,self.n)).any():
            raise ValueError('Non hierarchical bind')
        bind=np.tile(np.eye(4),(self.n,1,1))
        bind[:len(s.names)]=np.stack([r.arm.data.bones[k].matrix_local[:] for k in s.names])
        bind[len(s.names):,:3,3]=np.asarray(h.info['pivots_mm'][1:])*.001+ORIGIN
        self.bind=closest_rot(bind)
        bv=s.source.v@Y_TO_Z.T
        chart=s.source.uv[np.array([p.loops[:] for p in r.body.data.loop_triangles])]
        hv,ht=h.parts['Body']
        j=self.join=adapter(bv,r.tri,chart,hv*.001,ht,h.uv['Body'],ORIGIN)
        self.bi,self.hi=j['from_body'],j['from_head']
        self.template=(bv,hv*.001+ORIGIN)
        self.parts={}
        self.body_pose={}
        with np.load(h.folder/'mesh.npz') as data:
            t=np.eye(4);t[:3,3]=ORIGIN
            mat=data['matrices']
            mat[:,:,:3,3]*=.001
            self.face_motion=t@mat[:,1:]@np.linalg.inv(t)
            br={tuple(x):k for k,tri in regions(s,r.tri).items() for x in tri}
            bnames=np.array([br[tuple(x)] for x in r.tri[j['body_tri']]])
            for name,(v,tr) in h.parts.items():
                w=np.zeros((len(v),self.n))
                w[:,where]=data[name+'_weights']
                labels=np.full(len(tr),'',dtype='<U10')
                for code,ix in h.groups[name].items():labels[ix]=code
                if (labels=='').any():raise ValueError('Unlabelled material triangle')
                if name!='Body':
                    gray=np.full(len(v),.34 if name in ('UpperGums','LowerGums','Tongue','OralFloor') else .52)
                    if name in h.eyes:gray=.74*eye_value(v-h.eyes[name])
                    self.parts[name]=Part(v*.001+ORIGIN,tr,h.uv[name],w,gray,labels)
                    continue
                labels=np.r_[bnames,labels[j['head_tri']],np.array(['neck']*j['meta']['new_triangles'])]
                bweights=np.pad(s.weights[self.bi],((0,0),(0,self.n-len(s.names))))
                pre=np.vstack([bweights,w[self.hi]])
                pre/=pre.sum(1,keepdims=True)
                w=j['op']@pre
                over=np.flatnonzero(np.count_nonzero(w,axis=1)>4)
                self.reduced=len(over)
                if self.reduced:
                    original=np.vstack([bv[self.bi],hv[self.hi]*.001+ORIGIN])
                    w[over]=reduced(j['op'][over],original,pre,j['v'][over],self.bind[:,:3,3],self.parents)
                suit=np.clip(modesty(s)[self.bi],0.,1.)
                gray=j['op']@np.r_[.46-.31*suit,np.full(len(self.hi),.46)]
                self.parts[name]=Part(j['v'],j['t'],j['uv'],w,gray,labels)

    def evaluate_body(self,frame):
        if frame not in self.body_pose:
            r=self.replay
            if frame:
                v=r.evaluate(frame)@Y_TO_Z.T
                matrices=np.stack([r.arm.pose.bones[k].matrix[:] for k in r.rig.names])
                delta=closest_rot(matrices@np.linalg.inv(self.bind[:len(matrices)]))
            else:
                v=self.template[0]
                delta=np.tile(np.eye(4),(len(r.rig.names),1,1))
            self.body_pose[frame]=v,delta
        return self.body_pose[frame]

    def sample(self,bframe,hframe):
        """Actual target vertices, before any inverse skin or factorisation."""
        b,body=self.evaluate_body(bframe)
        root=body[self.hid]
        transforms=np.concatenate([body,root@self.face_motion[hframe]])
        dst={}
        for name,part in self.parts.items():
            hv=(self.head.data[name][hframe].astype(float)*.001+ORIGIN if hframe
                else self.head.parts[name][0]*.001+ORIGIN)
            if name=='Body':
                dst[name]=self.join['op']@np.vstack([b[self.bi],affine(root,hv[self.hi])])
            else:dst[name]=affine(root,hv)
        return transforms,dst

    def isolated(self,library):
        is_body=library in ('Reach','Twist')
        a,b=CATALOG[library]
        samples=[self.sample(i,0) if is_body else self.sample(0,i) for i in range(a,b+1)]
        for name,part in self.parts.items():
            if is_body and name!='Body':continue
            if name in RIGID:continue
            values=[]
            for transform,target in samples:
                posed=target[name]
                d,A=inverse_skin(part.v,part.w,transform,posed)
                # For glTF's linear normal skin, carry a pre-skin normal
                # residual as well. Split UV corners share material normals.
                n=normals(posed,part.t)
                n=unit(np.linalg.solve(A,n[...,None])[...,0])-part.n
                values.append(np.c_[d,n])
            yield name,np.stack(values)

    def inventory(self):
        return dict(actor='mara',head='ict',body='soma_small',origin_m=ORIGIN,collar=self.join['meta'],
           reduced_vertices=self.reduced,joint_names=self.names,parents=self.parents,
           pivots_m=self.bind[:,:3,3],bind_sha256=digest(self.bind.astype('<f4')),
           parts={k:p.inventory() for k,p in self.parts.items()})

    def test_rigid(self):
        for bf,hf in [(62,1),(122,61),(153,214)]:
            mat,target=self.sample(bf,hf)
            for name in RIGID:
                p=self.parts[name]
                if not np.allclose(skin(p.v,p.w,mat[:,:3]),target[name],rtol=0,atol=2.e-7):
                    raise ValueError(f'Non-rigid {name} at {bf}')

