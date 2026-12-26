from posefield import *
from foundation import tri
from kinematics import skin
from score import frame
from thrum_pipeline.verify import evaluate_deformation_gate
from body.differential import transported
from body.integrity import crossings
def rot(w,T,t):
    q=Rotation.from_matrix(T[:,:3,:3]).as_quat()
    for i,r in enumerate(PARENT):
        if r>=0 and q[i]@q[r]<0:q[i]*=-1
    return transported(unit(w@q),t)
def poses():
    for name in ['Arrival','Signal']:
        for f in ([0,27,42,87,118,143,173,228] if name=='Arrival' else [44,66,95]):
            yield name+str(f),frame(name,f)
    for alpha in (65,105,135):
        L=restpose()
        for i,s in [(9,-1),(33,1)]:L[i]=rz(s*alpha);L[i-1]=rz(s*alpha*24/135)
        yield 'reach'+str(alpha),transforms(distribute(L),bind()[0,:3,3])
if __name__=='__main__':
    a=dict(np.load(CACHE/'source.npz'))
    v=a['v'][:31750];w=a['w'][:31750];t=tri(a['Body.q'])
    t1=t[v[t,1].mean(1)<1.405]
    for name,T in poses():
        p=skin(v+model().delta(T),w,T)
        test=evaluate_deformation_gate(v,p,t1,region='body',stage='post_corrective',local_rotations=rot(w,T,t1))
        h=crossings(p,t1)
        print(name,round(100*(1-volume(p,t)/volume(v,t)),3),len(h),test.reasons, 'peak',round(test.max_stretch,2), 'raw',round(evaluate_deformation_gate(v,skin(v,w,T),t1,region='body',stage='post_corrective',local_rotations=rot(w,T,t1)).max_stretch,2))
        if len(h):print((v[t1[h]].mean(2)[::max(1,len(h)//2)]*1000).round())
