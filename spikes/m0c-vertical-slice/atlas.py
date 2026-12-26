"""One tile. Replace both horizontal UV cuts with longitudinal cuts to the armholes."""
from foundation import CACHE, OUT, edges, adj, dump, norm
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra, connected_components

def seams(q,uv):
    # Recover paired edge corners without a distance or overlap heuristic.
    n=int(q.max())+1
    i,j=edges(q).astype(np.int64).T
    key=i*n+j
    order=np.argsort(key)
    other=order[np.searchsorted(key[order],j*n+i)]
    assert np.array_equal(key[other],j*n+i)
    flat=uv.reshape(-1,2)
    nxt=np.roll(uv,-1,axis=1).reshape(-1,2)
    different=(abs(flat-nxt[other])>1.e-7).any(1)
    different|=different[other]
    idx=np.flatnonzero(different&(i<j))
    return np.c_[i[idx],j[idx]].astype('i')

def seam_plan(a):
    v,q,rows=a['v'],a['q'],a['rows']
    se=seams(q,a['orig_uv'])
    x,y,z=v[se].mean(1).T
    border=np.isin(se,rows[[0,-1]]).all(1)
    body=(se<len(a['bi'])).all(1)
    # Remove SOMA's scalp island and the spine slit that led into it.
    remove=body&(((y>1.283)&(abs(x)<.14))|((abs(x)<.0002)&(y>.96)))
    rem=se[~(border|remove)]
    deg=np.bincount(rem.ravel(),minlength=len(v))
    ends=np.flatnonzero((deg==1)&(v[:,1]>.95))
    assert set(ends)=={47,1618,21553,21754}
    i,j=edges(q).T
    g=sparse.csr_matrix((norm(v[i]-v[j]),(i,j)),shape=(len(v),)*2)
    for k,end in ((20,47),(44,1618)):
        chain=list(rows[::-1,k])
        _,prev=dijkstra(g,indices=end,return_predecessors=True)
        while chain[-1]!=end:
            chain.append(prev[chain[-1]])
        rem=np.vstack([rem,np.sort(np.c_[chain[:-1],chain[1:]],axis=1)])
    return rem

def uvtris(q,t,uv):
    k=np.argmax(t.reshape(-1,6,1)==q[:,None,:],axis=2)
    return uv[np.arange(len(q))[:,None],k].reshape(-1,3,2)

def signed_area(tr):
    u=tr[:,1]-tr[:,0]
    v=tr[:,2]-tr[:,0]
    return u[:,0]*v[:,1]-u[:,1]*v[:,0]

def overlaps(tr):
    """Sweep UV bounding boxes, then test six inward normals on each candidate."""
    lo,hi=tr.min(1),tr.max(1)
    order=np.argsort(lo[:,0])
    right=np.searchsorted(lo[order,0],hi[order,0])
    candidates=[]
    for i,k in enumerate(order):
        other=order[i+1:right[i]]
        match=other[(hi[other,1]>lo[k,1])&(lo[other,1]<hi[k,1])]
        if len(match):candidates.extend((k,j) for j in match)
    def inside(a,b):
        u=np.roll(a,-1,1)-a
        d=b[:,None]-a[:,:,None]
        det=u[:,:,None,0]*d[:,:,:,1]-u[:,:,None,1]*d[:,:,:,0]
        return det.max(2).min(1)>1.e-14
    pair=np.array(candidates)
    a,b=tr[pair.T].astype(float)
    return pair[inside(a,b)&inside(b,a)]

def check(a,uv):
    v,q,t,rows=a['v'],a['q'],a['t'],a['rows']
    actual=seams(q,uv)
    area=signed_area(uvtris(q,t,uv))
    print('area',area.min(),(area<0).sum(),(area==0).sum(),area.sum()/2,'tile',uv.min(),uv.max())
    print('flips', np.round(v[t[area<=0]].mean(1)[:12],4))
    ids,inv=np.unique(np.c_[q.ravel(),uv.reshape(-1,2)],axis=0,return_inverse=True)
    split=inv.reshape(-1,4)
    cnt,labels=connected_components(adj(split,len(ids)),directed=False)
    print(cnt,'islands',len(ids),'vertices',len(actual),'seams')
    for l in np.argsort(-np.bincount(labels))[:8]:
        p=ids[labels==l,1:]
        x=v[ids[labels==l,0].astype(int)]
        print(l,len(p),np.round(1000*np.r_[x.min(0),x.max(0)]).astype(int),np.r_[p.min(0),p.max(0)].round(3))
    circum=np.sort(np.stack([rows,np.roll(rows,-1,1)],axis=-1).reshape(-1,2),1)
    breaks=len(set(map(tuple,circum))&set(map(tuple,actual)))
    overlap=overlaps(uvtris(q,t,uv))
    print('ring breaks',breaks,'overlaps',len(overlap),overlap[:4])
    assert np.min(uv)>=0 and np.max(uv)<=1 and not breaks and area.min()>0 and not len(overlap)
    return dict(uv_min=uv.min(),uv_max=uv.max(),uv_sets=1,charts=cnt,join_boundary_uv_breaks=breaks,
                nonpositive_triangles=(area<=0).sum(),overlap_pairs=len(overlap),coverage=area.sum()/2)

def unwrap(method='MINIMUM_STRETCH'):
    import bpy
    a=np.load(CACHE/'cage.npz')
    q,v=a['q'],a['v']
    seam=set(map(tuple,seam_plan(a)))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    m=bpy.data.meshes.new('Outer')
    m.from_pydata(v.tolist(),[],q.tolist())
    m.update()
    o=bpy.data.objects.new('Outer',m)
    bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active=o
    o.select_set(True)
    for e in m.edges:
        e.use_seam=e.key in seam
    print(len(seam),sum(e.use_seam for e in m.edges),flush=True)
    m.uv_layers.new(name='Surface')
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='SELECT')
    print(bpy.ops.uv.unwrap(method=method,fill_holes=True,margin=.002,no_flip=True,iterations=25),flush=True)
    bpy.ops.object.mode_set(mode='OBJECT')
    uv=np.empty((len(q),4,2),'f')
    m.uv_layers.active.data.foreach_get('uv',uv.ravel())
    report=check(a,uv)
    dump(OUT/'atlas.json',report)
    np.save(CACHE/'atlas.npy',uv)

if __name__=='__main__':
    import sys
    unwrap(*sys.argv[1:])
