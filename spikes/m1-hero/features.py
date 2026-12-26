"""Additional measurements on the reimport. Frontal rays in head space, in mm."""
from foundation import *
from asset import PARTS,RUNTIME
from body.integrity import tree
from deformation import partition

def rim(folder):
    m=np.load(folder/'tmp/knit.npz')
    q=m['q'];v=m['v']
    e=adj(q,len(v))
    ring=abs(e-e.T).tocsr()
    angles=[]
    for i,(x,y,z) in enumerate(v):
        nbr=ring.indices[ring.indptr[i]:ring.indptr[i+1]]
        if len(nbr)!=2 or y<1.09 or abs(x)<.108:continue
        u,w=unit(v[nbr]-v[i])
        angles.append(np.degrees(np.arccos(np.clip(-u@w,-1,1))))
    return dict(count=len(angles),median_deg=np.median(angles),p95_deg=np.percentile(angles,95),max_deg=max(angles))

def apertures():
    data=dict(np.load(CACHE/'imported.npz'))
    runtime=np.load(CACHE/'Arrival.runtime.npy',mmap_mode='r')
    projected=data['Arrival.world']@np.linalg.inv(data['bind'])
    first=[len(data[k+'.v']) for k in PARTS]
    out={}
    for f in [211,226,248,268,283,305,387,420]:
        positions=partition(runtime[f],first)
        H=projected[f,5]
        obj={}
        for k in SCHEMA['parts']:
            v=(positions[k]-H[:3,3])@H[:3,:3]
            obj[k]=tree(v,data[k+'.t'])
        def visible(x,y,keys):
            def depth(k):
                p=obj[k].ray_cast((x,y,210),(0,0,-1))[0]
                return p[2] if p is not None else -1000
            return max(keys,key=depth)
        step=.25
        if f in (211,226):
            for name,sign in [('Left',1),('Right',-1)]:
                keys=['Body','Eye'+name,'Cornea'+name]
                rays=[visible(x*sign,y,keys)!='Body' for x in np.arange(15,48,step) for y in np.arange(1520,1540,step)]
                out[f'eye_{name}_{f}_mm2']=np.count_nonzero(rays)*step**2
        else:
            keys=['Body','Tongue','UpperTeethGums','LowerTeethGums']
            rays=[visible(x,y,keys) for x in np.arange(-33,33,step) for y in np.arange(1440,1483,step)]
            out[f'oral_{f}_mm2']={k:rays.count(k)*step**2 for k in keys[1:]}
    return out

if __name__=='__main__':
    assert json.loads((OUT/'readback.json').read_text())['glb']==sha(RUNTIME)
    rep=dict(glb=sha(RUNTIME),boundary_turns={'M0D':rim(BASELINE),'M1':rim(OUT)},visible=apertures())
    print(rep)
    dump(OUT/'features.json',rep)
