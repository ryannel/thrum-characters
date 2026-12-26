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
    return int(bone),unit(np.asarray(axis)).tolist(),float(np.tan(np.radians(angle)/2))

def values(T,terms):
    q=Rotation.from_matrix(locrot(T)).as_quat(canonical=True)
    return np.array([np.prod([q[b,:3]@d/s/max(q[b,3],.48) for b,d,s in factors]) for factors in terms])

def driver(term):
    """Equivalent Blender drivers. The joint basis is the GLB bind in Z-up axes."""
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
        factors.append('(' + ''.join(parts) + f')/(max(.48,{name}) if {name}>=0 else min(-.48,{name}))')
    expr='*'.join('pow('+key+','+str(factors.count(key))+')' if factors.count(key)>1 else key
                  for key in dict.fromkeys(factors))
    assert len(expr)<256,(expr,len(expr))
    return expr,props

class Model:
    def __init__(self):
        cfg=json.loads((CACHE/'psd.json').read_text())
        self.keys=list(cfg)
        self.terms=list(cfg.values())
        self.shapes=np.load(CACHE/'psd.npy')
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
        a=np.load(CACHE/'source.npz')
        c=np.load(CACHE/'cage.npz')
        self.bi=c['bi']
        self.v=a['bv'].copy()
        self.v[self.bi]=c['v'][:len(self.bi)]
        self.count=len(c['v'])
        self.relief=c['relief']
        names=tuple(NAMES[:70])
        j={k:bind()[i,:3,3] for i,k in enumerate(names)}
        parents={k:(names[PARENT[i]] if i else None) for i,k in enumerate(names)}
        src=Source('soma','small',self.v,a['bq'].tolist(),a['buv'],{}, {})
        self.rig=Skeleton(src,j,dict(zip(names,a['tails'])),parents,a['bw'][:,:70],names)
        self.solve=EdgeResponse(self.rig)
        self.t=triangles(src)
        self.vol=volume(self.v,self.t)
        self.mass=norm(gradient(self.v,self.t))
        # Smooth the pressure gradient at a physical scale (~4 cm).
        L=self.solve.back@self.solve.incidence
        self.press=splu((sparse.diags(self.mass)+.031**2*L).tocsc())
        self.terms={}
        self.shapes=[]
        self.training={}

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
            mask=smooth(-.145,.052,s*x)*smooth(1.37,1.30,y)*smooth(.84,1.015,y)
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
        rate={'Hip':.95,'Knee':.94,'Shoulder':.83,'Elbow':.56,'Ankle':.4}[zone]
        target=(self.vol-volume(p+d,self.t))*rate
        if abs(target)>1e-8:
            g=gradient(p+d,self.t)
            direction=self.press.solve(g)*pressure[:,None]
            strength=target/(g*direction).sum()
            shift=direction*strength
            for _ in range(2):
                change=volume(p+d+shift,self.t)-volume(p+d,self.t)
                if abs(change)>1.e-9: shift*=target/change
            d+=shift
        return np.linalg.solve(M,d[...,None])[...,0][self.bi]

    def append(self,name,factors,v):
        assert name not in self.terms
        self.terms[name]=factors
        driver(factors)
        m=np.zeros((self.count,3),'f')
        m[:len(v)]=v
        m[norm(m)<.000001]=0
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
        # Bilateral flexion includes both simultaneous and opposing motion.
        features=polynomial(dict(L=component(25,-X,105),R=component(57,-X,105)),4)
        samples=[]
        for l,r in itertools.product((-42,-20,0,22,47,68,88,105),repeat=2):
            if abs(l-r)>107 or l==r==0:continue
            local=restpose()
            local[25]=rx(-l)
            local[57]=rx(-r)
            samples.append(local)
        self.fit('Hip',0,features,samples)
        # Slanted knee planes change the gluteal fold during contralateral
        # strides. Learn material derivatives in abduction and external rotation.
        for side in (0,32):
            for axis,tag in [(Y,'Turn'),(D,'Open')]:
                local=restpose()
                k=25+side
                shifts=[]
                for angle in (-12,12):
                    local[k]=rotate(axis,angle)
                    T=transforms(distribute(local),bind()[0,:3,3])
                    shifts.append(self.residual(T,'Hip',side))
                self.append('Hip.'+tag+('.L' if not side else '.R'),[component(k,axis,12)],(shifts[1]-shifts[0])*.5)
        for side in (0,32):
            sign=1 if side==0 else -1
            j=bind()[side:,:3,3]
            hinge=unit(np.cross(j[26]-j[25],j[27]-j[26]))
            for zone,k,axis,span,angles,order in [
                ('Knee',26,hinge,100,[-19,15,34,52,70,88,105],3),
                ('Ankle',27,X,38,[-42,-21,23,38],2)]:
                samples=[]
                for angle in angles:
                    local=restpose()
                    local[side+k]=rotate(axis,angle)
                    samples.append(local)
                self.fit(zone,side,polynomial(dict(F=component(side+k,axis,span)),order),samples)
            def axes(k,lim):
                return {label:component(side+k,axis,deg)
                        for label,axis,deg in zip('XYZ',(X,Y*sign,D*sign),lim)}
            def basis(k,xyz,degrees):
                return Rotation.from_rotvec(np.radians(xyz*np.asarray(degrees)*[1,sign,sign])).as_matrix()
            for zone,k,lim in [('Shoulder',7,(57,34,37)),('Elbow',8,(58,61,24))]:
                features=polynomial(axes(k,lim))
                if zone=='Shoulder':
                    features['Lift']=component(side+6,sign*D,26),
                    features['Glide']=component(side+6,sign*Y,22),
                samples=[]
                grid=qmc.Sobol(5,scramble=True,seed=1829).random_base2(5)*2-1
                for sample in np.vstack((grid,np.eye(5),-np.eye(5))):
                    local=restpose()
                    local[side+k]=basis(k,sample[:3],lim)
                    if zone=='Shoulder':
                        local[side+6]=rz(sign*sample[3]*14)@ry(sign*sample[4]*12)
                    samples.append(local)
                self.fit(zone,side,features,samples)
            # Small additional anatomical relief for elevation / forward swing.
            x=self.v[self.bi,0]
            m=smooth(-.012,.03,x*sign)[:,None]
            for i,(tag,factor) in enumerate([('Clavicle',component(side+6,sign*D,18)),
                                              ('Scapula',component(side+7,-X,48))]):
                self.append(tag+('.L' if side==0 else '.R'),[factor],
                            .82*m*self.relief[i,:len(self.bi)])
        dump(CACHE/'psd.json',self.terms)
        np.save(CACHE/'psd.npy',np.array(self.shapes))
        dump(OUT/'pose_samples.json',self.training)

if __name__=='__main__':Teacher().train()
