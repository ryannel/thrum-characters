"""Early check of retargeted torso, arms and legs, before installing Blender keys."""
from foundation import *
from testpose import poses,model,rot,skin
from body.integrity import crossings
from thrum_pipeline.verify.geometry import evaluate_deformation_gate
a=dict(np.load(CACHE/'cage.npz'))
v,w,t=[a[k] for k in ('v','w','t')]
t=t[v[t,1].mean(1)<1.405]
for label,T in list(poses())[:11]:
    p=skin(v+model().delta(T),w,T)
    r=evaluate_deformation_gate(v,p,t,region='body',stage='post_corrective',local_rotations=rot(w,T,t))
    hits=crossings(p,t)
    print(label,r.reasons,len(hits),r.max_stretch,r.min_stretch)
    if len(hits): print(v[t[np.array(hits)[:,0]]].mean(1)[::10])
