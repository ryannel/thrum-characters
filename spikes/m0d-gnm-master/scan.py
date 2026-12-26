from deformation import *
a=Asset()
g=classify(a)
m=np.load(CACHE/'playback.npz')
parts={k:(p.v,p.t) for k,p in a.parts.items()}
for name,frames in [('Arrival',[0,26,37,93,125,165,222,305,317,389]),('Signal',[45,62,88,103])]:
    b=np.load(CACHE/(name+'.master.npy'),mmap_mode='r')
    T=m[name+'.world']@np.linalg.inv(m['bind'])
    from testpose import rot
    for f in frames:
        p=partition(b[f],[len(x.v) for x in a.parts.values()])
        print(name,f,contacts(p,parts),flush=True)
        for k,r in a.parts.items():
            for region,idx in g[k].items():
                t=r.t[idx]
                result=evaluate_deformation_gate(r.v,p[k],t,region=region,stage='post_corrective',local_rotations=rot(r.w,T[f],t))
                if not result.passed:print(k,result.reasons,flush=True)
