"""Rest-frame pose-space deformation. No action, time, or performance input.

Sample isolated swing, bend, lift and paired hip flexion. Project a rotated
edge solution back toward rest volume using a smooth pressure field, then
fit compact polynomials in the parent-relative quaternion components. These
become ordinary editable shape keys with native Blender drivers.
"""
from functools import lru_cache
import itertools, json
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.stats import qmc
from foundation import CACHE, OUT, PARENT, NAMES, Z, norm, unit, adj, volume, smooth, dump, Rotation
from kinematics import bind,restpose,distribute,transforms,locrot,rotate,rx,ry,rz
from body.differential import EdgeResponse
from body.inputs import Source
from body.rig import Skeleton
from body.integrity import triangles

X,Y,D=np.eye(3)
def component(bone,axis,angle):
    return int(bone),unit(np.asarray(axis)).tolist(),float(np.sin(np.radians(angle)/2))

def values(T,terms):
    q=Rotation.from_matrix(locrot(T)).as_quat(canonical=True)
    def hat(_,k,s,a,b,c):
        x=q[k,2]*s
        return max(0,min((x-a)/(b-a),(c-x)/(c-b)))
    return np.array([hat(*factors) if factors[0]=='hat' else np.prod([q[b,:3]@d/s for b,d,s in factors]) for factors in terms])

def driver(term):
    """Equivalent Blender drivers. The joint basis is the GLB bind in Z-up axes."""
    if term[0]=='hat':
        _,k,s,a,b,c=term
        return f'max(0,min(({-s}*q-{a})/{b-a},({c}-{-s}*q)/{c-b}))',{'q':(k,2)}
    factors=[]
    props={}
    for b,d,s in term:
        coeff=Z[:3,:3]@bind()[b,:3,:3].T@d/s
        parts=[]
        for i,c in enumerate(coeff):
            if abs(c)<1.e-7: continue
            key=f'b{b}{"xyz"[i]}'
            props[key]=(b,i+1)
            parts.append(f'{c:+.8g}*{key}')
        # Canonical half-sphere, including user-edited mirrored quaternions.
        name=f'b{b}w'
        props[name]=(b,0)
        factors.append('(' + ''.join(parts) + ')')
    expr='*'.join('pow('+key+','+str(factors.count(key))+')' if factors.count(key)>1 else key
                  for key in dict.fromkeys(factors))
    assert len(expr)<256,(expr,len(expr))
    return expr,props

class Model:
    def __init__(self,src="response"):
        cfg=json.loads((CACHE/(src+'.json')).read_text())
        self.keys=list(cfg)
        self.terms=list(cfg.values())
        self.shapes=np.load(CACHE/(src+'.npy'))
    def weights(self,T):
        return values(T,self.terms)
    def delta(self,T):
        return (self.weights(T)@self.shapes.reshape(len(self.keys),-1)).reshape(-1,3)
model=lru_cache(None)(Model)

def gradient(p,t):
    # Derivative of signed volume of a closed mesh wrt each material point.
    a,b,c=p[t].transpose(1,0,2)
    face=np.cross(b-a,c-a)/6
    return np.column_stack([np.bincount(t.ravel(),val.repeat(3),minlength=len(p)) for val in face.T])

class Teacher:
    def __init__(self):
        a=dict(np.load(CACHE/'source.npz'))
        v=a['v'][:31750]
        q=a['Body.q']
        # Cut well beyond each supported zone to avoid solving rigid face and fingers.
        self.bi,q=np.unique(q[(v[q,1].mean(1)<1.405)&(abs(v[q,0]).mean(1)<.47)],return_inverse=True)
        self.v=v[self.bi]
        self.count=len(v)
        names=tuple(n.replace('arm','Arm').replace('elbow','ForeArm').replace('hand','Hand').replace('shoulder','Shoulder').replace('foot','Foot').replace('neck','Neck') for n in NAMES)
        parents={k:(names[PARENT[i]] if i else None) for i,k in enumerate(names)}
        src=Source('gnm','small',self.v,q.reshape(-1,4).tolist(),None,{}, {})
        self.rig=Skeleton(src,{},{},parents,a['w'][self.bi],names)
        self.solve=EdgeResponse(self.rig)
        self.solve.active=smooth(1.40,1.34,self.v[:,1])*smooth(.47,.39,abs(self.v[:,0]))
        self.t=triangles(src)
        self.mass=norm(gradient(self.v,self.t))
        L=self.solve.back@self.solve.incidence
        self.press=splu((sparse.diags(self.mass)+.031**2*L).tocsc())
        self.terms={}
        self.shapes=[]
        self.training={}
        self.full=v
        self.full_t=a['Body.q'][:,[0,1,2,0,2,3]].reshape(-1,3)
        self.vol=volume(v,self.full_t)
        self.w=a['w'][:31750]
    def support(self,zone,side=0):
        x,y,z=self.v.T
        s=1 if side==0 else -1
        mag=abs(x)
        if zone=='Hip':
            mask=smooth(.49,.69,y)*smooth(1.115,.96,y)*smooth(.33,.21,mag)
            # Direct pressure posteriorly and laterally, not across the cleft.
            pressure=mask*(.10+.90*smooth(.018,.075,mag))*(1-.79*smooth(.02,.088,z))
        elif zone=='Knee':
            mask=smooth(.075,.21,y)*smooth(.84,.70,y)*smooth(.004,.045,s*x)
            pressure=mask*smooth(-.04,.015,z)*smooth(.74,.59,y)*smooth(.10,.25,y)
        elif zone=='Shoulder':
            mask=smooth(-.145,.052,s*x)*smooth(1.40,1.35,y)*smooth(.84,1.015,y)
            pressure=mask*smooth(1.19,1.27,y)*smooth(.36,.14,mag)*smooth(-.02,.08,mag)
        elif zone=='Elbow':
            mask=smooth(.11,.237,s*x)*smooth(.74,.9,y)
            pressure=mask*smooth(.12,.27,mag)*smooth(.5,.4,mag)
        elif zone=='Ankle':
            mask=smooth(.035,.075,y)*smooth(.39,.20,y)*(x*s>0)
            pressure=mask
        return mask,pressure

    def residual(self,T,zone,side):
        p,d,M=self.solve.evaluate(T[:,:3])
        mask,pressure=self.support(zone,side)
        d*=mask[:,None]
        # Preserve local fullness while leaving the weighted joint response
        # and protected areas (armpit, toes, face, medial contact) intact.
        rate={'Hip':.95,'Knee':.94,'Shoulder':.44,'Elbow':.56,'Ankle':.4}[zone]
        from kinematics import skin
        full=skin(self.full,self.w,T)
        full[self.bi]+=d
        target=(self.vol-volume(full,self.full_t))*rate
        if abs(target)>1e-8:
            g=gradient(p+d,self.t)
            direction=self.press.solve(g)*pressure[:,None]
            strength=target/(g*direction).sum()
            shift=direction*strength
            for _ in range(2):
                change=volume(p+d+shift,self.t)-volume(p+d,self.t)
                if abs(change)>1.e-9: shift*=target/change
            d+=shift
        return np.linalg.solve(M,d[...,None])[...,0]

    def append(self,name,factors,v):
        assert name not in self.terms
        self.terms[name]=factors
        driver(factors)
        m=np.zeros((self.count,3),'f')
        m[self.bi]=v
        m[norm(m)<.000003]=0
        self.shapes.append(m)

    def fit(self,zone,side,features,samples):
        B=[]
        D=[]
        label=zone+('' if zone=='Hip' else '.L' if not side else '.R')
        for local in samples:
            T=transforms(distribute(local),bind()[0,:3,3])
            B.append(values(T,features.values()))
            D.append(self.residual(T,zone,side).ravel())
        B=np.array(B)
        D=np.array(D)
        coefs=np.linalg.solve(B.T@B+np.eye(B.shape[1])*1.e-5,B.T@D)
        err=norm((D-B@coefs).reshape(len(B),-1,3))*1000
        self.training[label]=dict(samples=len(B),keys=B.shape[1],residual_peak_mm=err.max(),
                                  residual_p99_mm=np.percentile(err,99))
        print(label,self.training[label],flush=True)
        for (k,term),row in zip(features.items(),coefs):
            self.append(label+'.'+k,term,row.reshape(-1,3))

    def train(self):
        def polynomial(comps,order=2):
            return {''.join(a):[comps[k] for k in a] for n in range(1,order+1)
                    for a in itertools.combinations_with_replacement(comps,n)}
        features=polynomial(dict(L=component(60,-X,115),R=component(56,-X,115)),3)
        samples=[]
        for l,r in itertools.product((-44,-18,0,26,51,78,100),repeat=2):
            if abs(l-r)>107 or l==r==0:continue
            local=restpose()
            local[60]=rx(-l)
            local[56]=rx(-r)
            samples.append(local)
        self.fit('Hip',0,features,samples)
        for side,leg,arm in ((0,60,33),(32,56,9)):
            s=1 if side==0 else -1
            j=bind()[:,:3,3]
            hinge=unit(np.cross(j[leg+1]-j[leg],j[leg+2]-j[leg+1]))
            for zone,k,axis,span,angles,order in [
                ('Knee',leg+1,hinge,120,[-19,15,34,52,70,88,105],3),
                ('Ankle',leg+2,X,54,[-42,-21,23,38],2)]:
                samples=[]
                for angle in angles:
                    local=restpose()
                    local[k]=rotate(axis,angle)
                    samples.append(local)
                self.fit(zone,side,polynomial(dict(F=component(k,axis,span)),order),samples)
            for zone,k,lim in [('Shoulder',arm,(70,65,154)),('Elbow',arm+1,(95,95,55))]:
                features=polynomial({a:component(k,b,c) for a,b,c in zip('XYZ',(X,Y*s,D*s),lim)})
                samples=[]
                if zone=='Shoulder':
                    features['Lift']=component(k-1,s*D,33),
                    features['ZZZ']=[features['Z'][0]]*3
                    for deg in (35,68,95,120,135,140):
                        local=restpose()
                        local[k]=rz(s*deg);local[k-1]=rz(s*deg*24/135)
                        samples.append(local)
                grid=qmc.Sobol(4,scramble=True,seed=1829).random_base2(5)*2-1
                for sample in grid:
                    local=restpose()
                    local[k]=Rotation.from_rotvec(np.radians(sample[:3]*([55,35,42] if zone=='Shoulder' else [65,62,28])*[1,s,s])).as_matrix()
                    if zone=='Shoulder':local[k-1]=rz(s*sample[3]*15)
                    samples.append(local)
                self.fit(zone,side,features,samples)
        dump(CACHE/'psd.json',self.terms)
        np.save(CACHE/'psd.npy',np.array(self.shapes))
        dump(OUT/'pose_samples.json',self.training)
if __name__=='__main__':Teacher().train()
