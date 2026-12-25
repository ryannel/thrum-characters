"""A common trial clock, constraints, region assignment and measurement loop."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from trial import ACTORS, OUT, CHANNELS, controls, dev, gaze, jaw, mesh_parts, neutral, target, with_eyes
from strain import limit
from thrum_pipeline.verify import evaluate_deformation_gate, evaluate_reload_gate

CANDIDATES={"incumbent":"HM08 • 94 + 96","mhr0":"MHR • LOD 0","mhr1":"MHR • LOD 1","ict":"ICT • Light"}
HEAD=OUT/"heads"
# Each range is inclusive. At 60 Hz the clip endpoints are one or two seconds apart.
CLOCK=((1,61),(62,122),(123,183),(184,244),(245,365))
RIGID=("UpperGums","LowerGums","UpperTeeth","LowerTeeth","EyeLeft","EyeRight")


def build(name,actor):
    dev(actor)
    if name=="incumbent":
        import incumbent
        return incumbent.build(actor)
    if name in ("mhr0","mhr1"):
        import mhr
        return mhr.build(actor,int(name[-1]))
    if name=="ict":
        import ict
        return ict.build(actor)
    raise ValueError(f"No candidate {name}")


def samples(actor):
    yield 0,0,0.,neutral()
    for i,(start,end) in enumerate(CLOCK,1):
        for frame in range(start,end+1):
            t=(frame-start)/(end-start)
            yield frame,i,t,controls(actor,i,t)


def path_for(name,actor):
    if name not in CANDIDATES: raise ValueError(name)
    return HEAD / f"{dev(actor)}-{name}"


def dump(path,report):
    def serial(item):
        if isinstance(item,Path):return str(item)
        if isinstance(item,np.ndarray):return item.tolist()
        if isinstance(item,np.generic):return item.item()
        raise TypeError(type(item).__name__)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,default=serial,allow_nan=False)+"\n")


def digest(array):
    a=np.asarray(array)
    return sha256(np.ascontiguousarray(a,a.dtype.newbyteorder("<")).tobytes()).hexdigest()


def oral_seams(parts):
    """Actual seam copies, detected from the neutral coordinates, never proximity in a pose."""
    if "OralFloor" not in parts: return {}
    floor=parts['OralFloor'][0]
    seams={}
    for part in ('UpperGums','LowerGums','Tongue'):
        d,idx=cKDTree(parts[part][0]).query(floor)
        pin=np.flatnonzero(d<1e-7)
        if len(pin):
            seams[part]=(pin,idx[pin])
    return seams


def region_map(parts,landmarks,eyes):
    # Assign all triangles, once. Classify oral inserts by part. On the outer
    # shell use the same anatomical windows and strict facial class throughout.
    groups={}
    for name,(v,t) in parts.items():
        if name=='Body':
            mid=v[t].mean(axis=1)
            label=np.full(len(t),'face',dtype='<U6')
            mouth=landmarks['stomion']
            x,y,z=(mid-mouth).T
            width=np.linalg.norm(landmarks['left_chelion']-landmarks['right_chelion'])
            label[(abs(x)<.76*width)&(y<80)&(abs(z)<30)]='mouth'
            label[(x/(.63*width))**2+(z/15)**2+((y-3)/20)**2<1.6]='lip'
            for center in eyes.values():
                label[np.linalg.norm((mid-center)/[24,21,17],axis=1)<1]='lid'
            groups[name]={key:np.flatnonzero(label==key) for key in np.unique(label).tolist()}
        else:
            code="lid" if name.startswith('Eye') else "mouth" if name=="Tongue" else "oral"
            groups[name]={code:np.arange(len(t))}
    return groups


def reports(parts,groups,pos,stage,rotations=None):
    """Full triangles in metre units. Rigid transforms come from the rig, never the pose fit."""
    for name,(v,tri) in parts.items():
        for region,idx in groups[name].items():
            kw={}
            if rotations and name in rotations:
                R=rotations[name]
                if R.ndim==2:
                    kw['rigid_rotation']=R
                else:
                    kw['local_rotations']=R[idx]
            g=evaluate_deformation_gate(v*.001,pos[name]*.001,tri[idx],region=region,stage=stage,**kw)
            yield dict(part=name,triangles=len(idx),**asdict(g))


def rigid(c):
    rotations={k:jaw(c,np.zeros(3))[0] for k in RIGID if k.startswith('Lower')}
    rotations.update({k:gaze(c) for k in RIGID if k.startswith('Eye')})
    return rotations


def aggregate(rows):
    if not rows: raise ValueError('No measurements')
    out=dict(passed=all(r['passed'] for r in rows),failed=sum(not r['passed'] for r in rows),checks=len(rows))
    for k in ('max_stretch','min_stretch','min_area_ratio','min_normal_dot','inverted_triangles'):
        worst=(max if k in ('max_stretch','inverted_triangles') else min)(rows,key=lambda r:r[k])
        out[k]=worst[k]
        out[k+'_at']=[worst.get(j) for j in ('frame','part','region')]
    return out


class Trial:
    def __init__(self,name,actor):
        from registration import Registered
        m=build(name,actor)
        if name!="incumbent":
            m=Registered(m)
        self.model=m
        self.name=name
        self.actor=actor
        self.parts=mesh_parts(m)
        self.seams=oral_seams(self.parts)
        self.landmarks=target(actor)['landmarks']
        self.groups=region_map(self.parts,self.landmarks,m.eyes)
        self.free={k:np.ones(len(self.parts[k][0])) for k in ('Tongue','OralFloor') if k in self.parts}
        for part,(i,j) in self.seams.items():
            self.free['OralFloor'][i]=0
            if part=='Tongue':self.free[part][j]=0
        self.site={}
        for mark in ('left_chelion','right_chelion','labiale_superius','labiale_inferius','pogonion','pronasale'):
            self.site[mark]=int(np.linalg.norm(self.parts['Body'][0]-self.landmarks[mark],axis=1).argmin())
        self.uv=dict(m.uv)
        from trial import eye_mesh
        for eye in m.eyes:self.uv[eye]=eye_mesh()[2]
        for k,(v,t) in self.parts.items():
            if k not in self.uv:
                # The incumbent ornamental parts lacked usable UVs. Keep an
                # explicit diagnostic triangle atlas, never a texture claim.
                n=int(np.ceil(np.sqrt(len(t))))
                i,j=np.divmod(np.arange(len(t)),n)
                self.uv[k]=(np.stack((i,j),1)[:,None]+[[.06,.06],[.94,.06],[.06,.94]])/n
            chart=self.uv[k]
            if chart.shape!=(*t.shape,2) or not np.isfinite(chart).all() or chart.min()<0 or chart.max()>1:
                raise ValueError(f'Bad chart on {k}')
        rest=with_eyes(m,neutral())
        for k,(v,t) in self.parts.items():
            if not np.allclose(v,rest[k],rtol=0,atol=1.e-6):
                raise ValueError(f'Drifting bind {k}')
            if (len(np.unique(t))!=len(v)) or not np.isfinite(v).all():
                raise ValueError(f'Unused or nonfinite bind {k}')

    def solve(self,c,raw=None):
        """One pose-space strain corrector with the same settings for each head.
        Rigid arches never enter the solve. Paired cut vertices are locked on
        the analytic sleeve, including all of the tongue root on ICT.
        """
        raw=with_eyes(self.model,c) if raw is None else raw
        pos=raw.copy()
        pairs,mass=self.model.contact(c)
        for k in ['Body',*self.free]:
            v,t=self.parts[k]
            kw=dict(pairs=pairs,mass=mass) if k=='Body' else dict(mass=self.free[k])
            pos[k]=limit(v,raw[k],t,steps=260,polish=18,**kw)
        return pos

    def audit(self,c,pos):
        """Mechanical witnesses in mm, independent of the stretch reports."""
        R,T=jaw(c,self.model.pivot)
        errors=[]
        for k in RIGID:
            want=self.parts[k][0]
            if k.startswith('Eye'):
                eye=self.model.eyes[k]
                want=(want-eye)@gaze(c).T+eye
            elif k.startswith('Lower'):
                want=want@R.T+T
            errors.append(np.linalg.norm(want-pos[k],axis=1).max())
        seam=[np.linalg.norm(pos['OralFloor'][i]-pos[k][j],axis=1).max() for k,(i,j) in self.seams.items()]
        pairs,_=self.model.contact(c)
        x=pos['Body']
        match=[np.linalg.norm(x[int(i)]-x[int(j)]*a-x[int(k)]*(1-a)) for i,j,k,a in pairs]
        delta=x-self.parts['Body'][0]
        return dict(rigid_mm=max(errors),seam_mm=max(seam,default=None),wet_match_mm=max(match,default=None),
                    marks_mm={k:delta[i] for k,i in self.site.items()})


def dense(parts,ref,playback):
    return evaluate_reload_gate(np.concatenate([ref[k] for k in parts])*.001,
                                np.concatenate([playback[k] for k in parts])*.001)

