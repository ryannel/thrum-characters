"""Register existing front and reverse observations of a hand.

Operate on the unlocked, closed prefix only. The front controls outline.
Move the opposing normal field by the observed hand joints. Do not equate
the point map origins of two crops or count them as extra cameras.
"""
import argparse
from dataclasses import replace
import cv2
import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.interpolate import RBFInterpolator
from scipy.sparse.linalg import cg

from h3_closure import HERE, read, Camera, surface, normal_fit, digest, on_grid
from h3_cameras import DIM, RAW
from h3_local_relief import extra
from h3_motion import ease
from sculpt.surface import unit


def pairs(first,other,*,smoothing=7.,mirror=True):
    """Match landmarks, reserving each one in turn to estimate transfer error.

    Coordinates are millimetres in the respective image planes. The local
    orientation is given by the nearest rigid map. A nonrigid deformation
    corrects small changes in finger posture but never changes normal length.
    """
    if (first.shape!=other.shape or first.ndim!=2 or first.shape[1]!=2
            or len(first)<8 or not np.isfinite([first,other]).all()):
        raise ValueError("Missing or unequal landmarks")
    def centre(a):
        return a-a.mean(0)
    u,d,vt=np.linalg.svd(centre(first).T@centre(other))
    r=u@vt
    if (np.linalg.det(r)<0)!=mirror or d[1]<.04*d[0] or d[1]<=0.:
        raise ValueError("Wrong orientation or foreshortened landmarks")
    before=np.linalg.norm(centre(first)@r-centre(other),axis=1)
    def smooth(a,b):
        return RBFInterpolator(a,b,smoothing=smoothing)
    leave=[]
    for i in range(len(first)):
        use=np.arange(len(first))!=i
        guess=smooth(first[use],other[use])(first[i:i+1])
        leave.append(float(np.linalg.norm(guess-other[i])))
    stats=dict(rigidMm=float(np.median(before)),medianMm=float(np.median(leave)),
               p90Mm=float(np.percentile(leave,90)),worstMm=max(leave))
    if stats['p90Mm']>12. or stats['worstMm']>24.:
        raise ValueError("Unreliable landmark transfer "+str(stats))
    return smooth(first,other),r,stats


class Sensor:
    def __init__(self,row):
        if not row['used']:
            raise ValueError("Cannot fit to a check image")
        self.job=row['job']
        self.camera=Camera(**row['camera'])
        self.shape=np.array(row['shape'][::-1])
        self.folder=RAW/self.job
        pins=read(HERE/'h3-sensors.json')[self.job]
        self.extra=extra(self.job,pins)
        self.fields=read(self.folder/'fields.json')['regions']
        self.size=np.array(self.fields['full']['box'][2:])
        with np.load(self.folder/'fields.npz',allow_pickle=False) as t:
            p=t['pose']
        self.xy=(p[:,:2]*DIM+.5)*(self.shape/DIM)-.5
        self.confidence=p[:,2]

    def mm(self,xy):
        return (xy-self.camera.offset[:2])*(1000./self.camera.scale)

    def pixels(self,mm):
        return mm*(self.camera.scale*.001)+self.camera.offset[:2]

    def field(self,region):
        base=region in self.fields
        cfg=(self.fields if base else self.extra)[region]
        box=np.array(cfg['box'])
        with np.load(self.folder/('fields.npz' if base else 'tiles.npz'),allow_pickle=False) as t:
            n=unit(t['normal'+region].astype('f'))
            z=t['pointmap'+region][:,:,2].astype('f')
        if list(z.shape[::-1])!=cfg['size'] or n.shape!=z.shape+(3,):
            raise ValueError("Mismatched sensor")
        mask=(n[:,:,2]>.1)&(z>0)&np.isfinite(z)
        if not mask.any():
            raise ValueError("Missing normal prediction")
        mask&=abs(z-np.median(z[mask]))<.85
        strength=cv2.GaussianBlur(mask.astype('f'),(0,0),2.1)
        signal=unit(cv2.GaussianBlur(n*mask[:,:,None],(0,0),1.25))
        def sample(xy):
            uv=((xy+.5)*self.size/self.shape-box[:2])*cfg['size']/(box[2:]-box[:2])-.5
            edge=np.minimum(uv,np.array(cfg['size'])-1.-uv).min(1)
            def lookup(a):
                return ndi.map_coordinates(a,uv[:,::-1].T,order=1,mode='constant')
            normal=unit(np.column_stack([lookup(c) for c in signal.transpose(2,0,1)]))
            weight=ease((lookup(strength)-.48)/.50)*ease(edge/30.)
            return normal,weight
        return sample


def counter(front,back,region,ids):
    good=(front.confidence[ids]>.5)&(back.confidence[ids]>.5)
    valid=np.array(ids)[good]
    if len(valid)<.8*len(ids):
        raise ValueError("Check finger confidence")
    warp,r,info=pairs(front.mm(front.xy[valid]),back.mm(back.xy[valid]))
    reverse=back.field(region)
    def target(xy):
        mapped=back.pixels(warp(front.mm(xy)))
        n,w=reverse(mapped)
        n[:,:2]=(n[:,:2]*[1,-1])@r.T*[1,-1]
        n[:,2]*=-1
        return n,w
    return target,info


def patch(tri,weight):
    """Include the full one-ring at every moving vertex, with a fixed rim."""
    local=np.any(weight[tri]>0,axis=1)
    ids,subset=np.unique(tri[local],return_inverse=True)
    if not len(ids):
        raise ValueError("No matching vertices")
    return ids,subset.reshape(-1,3).astype('i')


def metric(actual,target,valid,area):
    if valid.sum()<100:
        raise ValueError("Insufficient surface")
    a=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',actual[valid],target[valid]),-1.,1.)))
    weights=area[valid]
    order=np.argsort(a)
    cut=np.cumsum(weights[order])/weights.sum()
    return dict(median=float(a[order[np.searchsorted(cut,.5)]]),
                agree=float(weights[a<25].sum()/weights.sum()))


def solve(v,t,fade,near,far,*,length=.012,iterations=3,fair=15,mode='joint',protect='outline',keep=None):
    """Use the original head FEM and step guard on an isolated body region.

    The same vertices and area weights are used for both measurements. An
    estimated silhouette section must not be interpreted as measured depth.
    """
    if (not .001<=length<=.05 or not 1<=iterations<=8 or not 0<=fair<=50 or
            mode not in ('front','joint') or np.any((fade<0)|(fade>1))):
        raise ValueError("Check integration scale, selection and iterations")
    average=surface.average(t,len(v))
    a,b,c=v[t.T]
    cross=np.cross(b-a,c-a)
    areas=np.bincount(t.ravel(),np.repeat(np.linalg.norm(cross,axis=1),3))
    def smooth(a,count):
        for _ in range(count):
            a=average@a
        return unit(a)
    base=surface.normals(v,t)
    sign=smooth(base,10)[:,2]
    n,q=near
    back,w=far
    target=np.where((sign>0)[:,None],n,back)
    confidence=np.where(sign>0,q,w)
    if mode=='front':
        confidence*=sign>0
    region=(fade>.9)&(abs(sign)>.38)&(np.where(sign>0,q,w)>.94)
    groups={'front':region&(sign>0),'rear':region&(sign<0)}
    def scores(current):
        return {key:metric(current,target,mask,areas) for key,mask in groups.items() if mask.any()}
    info=dict(before=scores(base))
    start=v.copy()
    if protect=='surface':
        fixed=np.zeros(len(v),bool)
        fixed[t[cross[:,2]>=0].ravel()]=1
        if keep is not None:
            fixed|=keep
        weight=(~fixed).astype(float)
        for _ in range(7):
            weight=np.minimum(weight,average@weight)
        fade=fade*weight
    elif protect not in ('outline','none'):
        raise ValueError("Invalid protection")
    # Relax the cap's sharp transitions where no sensor is reliable. All
    # changes stay inside the local selection, including the wrist taper.
    prop=v.copy()
    for _ in range(fair):
        step=.49*fade[:,None]*(average@prop-prop)
        if protect!='none':
            step[:,:2]=0.
        prop+=step
    v=normal_fit.guarded_update(v,t,prop-v)
    for _ in range(iterations):
        actual=surface.normals(v,t)
        guide=smooth(actual,18)
        dot=np.einsum('ij,ij->i',guide,target)
        trust=confidence*ease((abs(sign)-.04)/.28)*ease((dot+.26)/.72)
        goal=unit(guide+trust[:,None]*(target-guide))
        mat,rhs,_=normal_fit.elements(v.astype('f'),t,guide.astype('f'),goal.astype('f'),length)
        mat=mat.astype(float)
        step,code=cg(mat,rhs,M=sparse.diags(1./mat.diagonal(),format='csr'),rtol=.0003,maxiter=320)
        if code<0 or not np.isfinite(step).all():
            raise ValueError("Failed normal integration")
        # Limit the in-plane component to avoid pinching finger gaps.
        limit=guide.copy()
        limit[:,:2]*=.32 if protect=='none' else 0.
        bound=.009
        delta=bound*np.tanh(step/bound)*fade
        v=normal_fit.guarded_update(v,t,limit*delta[:,None])
    v=v.astype('f').astype(float)
    if (not np.array_equal(v[fade==0],start[fade==0])
            or protect!='none' and not np.array_equal(v[:,:2],start[:,:2])):
        raise ValueError("Changed patch boundary")
    info.update(after=scores(surface.normals(v,t)),
                movementMm=np.percentile(np.linalg.norm(v-start,axis=1)*1e3,[50,95,100]).tolist())
    return v,info


def hands(source,record,**cfg):
    first=Sensor(record['frames'][0])
    rear=Sensor(next(f for f in record['frames'] if f['name']=='Rear'))
    if not np.array_equal(first.camera.R,np.eye(3)):
        raise ValueError("Require the original front plane")
    xyz=source.xyz.copy()
    xy=first.camera.project(xyz)[:,:2]
    reports={}
    used=np.zeros(len(xyz),bool)
    locked=np.zeros(len(xyz),bool)
    if cfg.get('protect')=='surface':
        # A folded wrist can expose a reversed triangle. Winding alone
        # cannot establish which vertices supplied an accepted ray.
        for scale in (1,2):
            hit,_=on_grid(first.camera,source,record['frames'][0]['shape'],scale)
            locked[source.faces[np.unique(hit[hit>=0])].ravel()]=1
    for elbow,base,name in ((8,21,'_hand'),(7,42,'_other')):
        ids=list(range(base,base+21))
        wrist=first.xy[ids[-1]]
        arm=wrist-first.xy[elbow]
        extent=arm@arm
        if extent<(.08*first.camera.scale)**2:
            raise ValueError("Check forearm foreshortening")
        a=(xy-wrist)@arm/extent
        b=(xy-wrist)@np.array([-arm[1],arm[0]])/extent
        fade=ease((a+.51)/.39)*ease((1.25-a)/.19)*ease((.58-abs(b))/.2)
        selected,t=patch(source.faces,fade)
        if used[selected].any():
            raise ValueError("Overlapping hands")
        used[selected]=True
        p=xy[selected]
        opposite,registration=counter(first,rear,name,ids)
        updated,result=solve(xyz[selected],t,fade[selected],first.field(name)(p),opposite(p),
                             keep=locked[selected],**cfg)
        xyz[selected]=updated
        reports[name]=dict(registration=registration,vertices=len(selected),**result)
    return replace(source,xyz=xyz),reports


def build(token,**config):
    from h3_patch import publish
    if config.get('protect')=='surface':
        label='Rear smoothing control' if config.get('mode')=='front' else 'Rear hand normals'
    elif config.get("mode")=="front":
        label="Front hand gradients"
    else:
        label="Both hand gradients"
    if config.get('protect','outline')=='outline':
        label+=' · Fixed outline'
    cfg=dict(code={p:digest(HERE/(p+'.py')) for p in ('h3_palm','h3_patch','h3_motion')},options=config)
    def operation(model,record):
        if not record['settings'].get('wrist'):
            raise ValueError("Use a closed prefix with local hands")
        out,report=hands(model,record,**config)
        if config.get('protect')=='surface':
            from h3_verify import rays
            frame=record['frames'][0]
            for scale in (1,2):
                if rays(model,frame,scale)!=rays(out,frame,scale):
                    raise ValueError("Changed an existing front ray")
        return out,report
    return publish(token,'handsFit',label,
                   "Matched by hand landmarks. The distance between the surfaces remains an estimate.",
                   cfg,operation)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source')
    cli.add_argument('--mode',choices=('joint','front'),default='joint')
    cli.add_argument('--protect',choices=('outline','surface','none'),default='outline')
    cli.add_argument('--length',type=float,default=.012)
    cli.add_argument('--iterations',type=int,default=3)
    cli.add_argument('--fair',type=int,default=15)
    args=vars(cli.parse_args())
    token=args.pop("source")
    build(token,**args)
