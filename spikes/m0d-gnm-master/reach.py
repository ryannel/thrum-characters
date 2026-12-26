"""Nonlinear elevation keys beyond the shoulder's ordinary swing envelope."""
from posefield import *
from kinematics import skin
from testpose import rot
from thrum_pipeline.verify import principal_stretch,evaluate_deformation_gate
from body.differential import gradient_operator
def build():
    m=Model('psd')
    teacher=Teacher()
    v,w,t=teacher.full,teacher.w,teacher.full_t
    sel=(v[t,1].mean(1)<1.405)&(v[t,1].mean(1)>1.02)&(abs(v[t,0]).mean(1)<.38)
    ids,u=np.unique(t[sel],return_inverse=True)
    u=u.reshape(-1,3)
    G,size=gradient_operator(v[ids],u)
    back=G.T@sparse.diags(size.repeat(2))
    loc=v[ids]
    mass=np.bincount(u.ravel(),weights=(size/3).repeat(3))
    pin=mass/(.004+.052*smooth(.37,.23,abs(loc[:,0]))*smooth(1.40,1.35,loc[:,1]))**2
    solve=splu((back@G+sparse.diags(pin)).tocsc())
    terms=dict(zip(m.keys,m.terms));shapes=list(m.shapes)
    for key in list(terms):
        if 'Elbow' in key and key.endswith(('XZ','YZ','ZZ')):
            shapes.pop(list(terms).index(key))
            del terms[key]
    for leg,side in [(60,'L'),(56,'R')]:
        for axis,label in [(Y,'Turn'),(np.eye(3)[2],'Open')]:
            sample=[]
            for deg in [-12,12]:
                L=restpose()
                L[leg]=rotate(axis,deg)
                T=transforms(distribute(L),bind()[0,:3,3])
                sample.append(teacher.residual(T,'Hip',0))
            coef=np.zeros_like(v)
            coef[teacher.bi]=.5*(sample[1]-sample[0])*np.sin(np.radians(12))/np.sin(np.radians(6))
            coef[norm(coef)<.000003]=0
            terms['Hip.'+side+'.'+label]=[component(leg,axis,24)]
            shapes.append(coef.astype('f'))
    for s,k in [(1,33),(-1,9)]:
        for i,angle in enumerate([70,95,115,135]):
            L=restpose()
            L[k]=rz(s*angle);L[k-1]=rz(s*angle*24/135)
            T=transforms(distribute(L),bind()[0,:3,3])
            p=skin(v+m.delta(T),w,T)[ids]
            R=rot(w[ids],T,u)
            tangent=(G@loc).reshape(-1,2,3)
            goal=np.einsum('tij,tkj->tki',R,tangent).reshape(-1,3)
            a=p.copy()
            for _ in range(20):
                lo,hi,area=principal_stretch(loc,a,u).T
                gain=.42*np.maximum(smooth(1.82,2.4,hi),smooth(.51,.28,lo))
                a+=solve.solve(back@(gain.repeat(2)[:,None]*(goal-G@a)))
            D=np.zeros_like(v)
            M=(w[ids]@T[:,:3,:3].reshape(-1,9)).reshape(-1,3,3)
            D[ids]=np.linalg.solve(M,(a-p)[...,None])[...,0]
            D*=smooth(.015,.10,v[:,0]*s)[:,None]
            D[norm(D)<1e-6]=0
            points=np.sin(np.deg2rad([40,70,95,115,135,174])*.5)
            terms['Elevation.'+str(k)+'.'+str(angle)]=['hat',k,s,*points[i:i+3]]
            shapes.append(D.astype('f'))
            print(k,angle,lo.min(),hi.max(),norm(D).max())
    dump(CACHE/'response.json',terms)
    np.save(CACHE/'response.npy',np.array(shapes))
if __name__=='__main__':build()
