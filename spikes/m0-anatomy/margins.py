"""Identify the incumbent's actual wet edges, using HM08 subdivision topology."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized

# Material paths on the template cage, from the HM08 lid and mouth charts
# recorded in pipeline/conform.py and pipeline/lip_rings.py. Subject's left first.
LIDS = (
 [6785,6784,6790,6793,6796,6799,6802,6805,6808,6811,11693,6814,6817,6820,6825,6828,6831,6834,11695,6837,6856,6853,6850,6847,6886,6844,6841,6838],
 [1,0,6,9,12,15,18,21,24,27,5078,30,33,36,41,44,47,50,5080,53,72,69,66,63,102,60,57,54])
LIPS = (
 [520,7267,7268,7261,7262,11962,7263,7181,7180,7196,10399,7194,7195,10376,7205,7206,7266,7265,7264,523],
 [520,521,522,514,515,5360,516,421,420,436,3731,434,435,3708,445,446,519,518,517,523])

def arcs(ids,t):
    # The midpoint of a specific cage edge is the one common edge-point.
    edges=np.sort(np.stack((t,np.roll(t,-1,axis=1)),2).reshape(-1,2),1)
    edges=edges[(ids[edges[:,0]]<13380)&(ids[edges[:,1]]>=13380)&(ids[edges[:,1]]<40136)]
    neighbours={}
    for i,j in edges.tolist():
        neighbours.setdefault(int(ids[i]),set()).add(j)
    def path(seq):
        chain=[]
        for a,b in zip(seq,seq[1:]):
            middle, = neighbours[a]&neighbours[b]
            chain.extend((np.searchsorted(ids,a),middle))
        chain.append(np.searchsorted(ids,seq[-1]))
        return np.array(chain)
    lids=[(path(k[22:]+k[:8]), path(k[7:23][::-1])) for k in LIDS]
    a,b=LIPS
    lips=(path(b[12:0:-1]+a[:13]),path(b[12:19]+a[:11:-1]))
    return lids,lips

def smoothfield(n,t,pins,reach=10):
    """Sparse screened harmonic extension, clamped outside the local chart."""
    adj=sparse.csr_matrix((np.ones(t.size),(t.ravel(),np.roll(t,-1,1).ravel())),shape=(n,n))
    adj=(adj+adj.T).astype(bool).astype(float)
    movable=np.zeros(n,bool)
    movable[pins]=True
    for _ in range(reach):
        movable |= (adj@movable)>0
    movable[pins]=False
    ids=np.flatnonzero(movable)
    L=sparse.diags(np.asarray(adj.sum(1)).ravel()+.36)-adj
    free=factorized(L[ids][:,ids].tocsc())
    act=adj[ids][:,pins]
    def solve(delta):
        out=np.zeros((n,3))
        out[pins]=delta
        out[ids]=free(act@delta)
        return out
    return solve


def cage_chart(ids,t):
    """True subdivision neighbours. Drop diagonals from temporary triangulation."""
    edge=(ids>=13380)&(ids<40136)
    i=t.ravel()
    j=np.roll(t,-1,1).ravel()
    keep=edge[i]!=edge[j]
    weights=sparse.csr_matrix((np.ones(int(keep.sum())),(i[keep],j[keep])),shape=(len(ids),len(ids)))
    weights=(weights+weights.T).astype(bool).astype(float)
    return sparse.diags(1/np.maximum(np.asarray(weights.sum(1)).ravel(),1))@weights


def pocket(chart,pins):
    free=~np.isin(np.arange(chart.shape[0]),pins)
    _,labels=sparse.csgraph.connected_components(chart[free][:,free],directed=False)
    mask=np.zeros(len(free),bool)
    mask[free]=labels!=np.bincount(labels).argmax()
    return mask


def lid_layers(chart,lids):
    """Track the original six subloops in the lid return, including the corners."""
    pins=np.sort(np.unique(np.hstack([i for h in lids for i in h])))
    inside=pocket(chart,pins)
    dist,_,nearest=sparse.csgraph.dijkstra(chart.astype(bool),directed=False,indices=pins,min_only=True,return_predecessors=True)
    def row(j):
        i=np.flatnonzero(inside&(dist==j))
        order=i[np.argsort(nearest[i])]
        if not np.array_equal(nearest[order],pins):raise ValueError('Broken lid flow')
        return order
    table=np.vstack([pins]+[row(h) for h in range(1,7)])
    hi,lo=(np.concatenate([arc[j][1:-1] for arc in lids]) for j in (0,1))
    side=np.isin(pins,hi)*1.-np.isin(pins,lo)*1.
    def seat(p,eyes,blink):
        q=p.copy()
        u=np.arange(1,6)[:,None,None]/6.
        q[table[1:6]]=p[pins]*(1-u)+p[table[6]]*u
        q[table[1:6],2]+=blink*.04*np.sin(u[:,:,0]*np.pi)*side
        for eye in eyes.values():
            delta=q-eye
            distance=np.linalg.norm(delta,axis=1)
            active=(distance<12.58)&inside
            q[active]=eye+delta[active]*(12.58/distance[active,None])
        return q
    return seat


def soften_lip(chart,arcs,v):
    hi,lo=arcs
    pins=np.unique(np.r_[hi,lo])
    d=sparse.csgraph.dijkstra(chart.astype(bool),directed=False,indices=pins,min_only=True)
    weight=(.6*np.clip(1.-(d-1)/5,0,1))[:,None]
    v=v.copy()
    for _ in range(2):
        v+=(chart@v-v)*weight
    return v

def closed_lid(v,t,ids,reference,eyes):
    # The historic pore/eyelid study made the visible rows orderly but left
    # a gap after subdivision. Mate actual rim edges at common 3D stations.
    lids,_=arcs(ids,t)
    p=reference.copy()
    for (hi,lo),eye in zip(lids,eyes.values()):
        u=np.arange(len(hi))
        # Two extra coarse spans on the inferior arc near the canthi.
        b=np.interp(np.arange(len(lo)),[0,4,26,30],[0,2,24,26])
        a=np.interp(u,b,np.arange(len(lo)))
        seam=.5*(p[hi]+p[lo[a.astype(int)]])
        seam[:,1]-=.12
        lower=np.stack([np.interp(b,u,val) for val in seam.T],axis=1)
        knots=np.r_[hi,lo[1:-1]]
        field=smoothfield(len(v),t,knots)
        # Keep central rows in front of the sphere. Distribute closure
        # through both lids instead of sinking the upper rim through it.
        q=np.vstack((seam,lower[1:-1]))
        p+=field(q-p[knots])
    return p

def wet_contact(v,t,ids):
    # The wet upper lip has 48 spans vs 28 below. Put the fine samples on
    # the exact line segments between lower stations, retaining both arcs.
    _,(hi,lo)=arcs(ids,t)
    x=v[hi,0];u=v[lo,0]
    # Match the coarse lower stations monotonically to the finer upper path.
    group=np.abs(x[:,None]-u).argmin(0)
    for i in range(1,len(group)):
        group[i]=min(len(x)-len(u)+i,max(group[i-1]+1,group[i]))
    q=(v[hi[group]]+v[lo])/2
    k=np.interp(np.arange(len(hi)),group,np.arange(len(lo)))
    upper=np.stack([np.interp(k,np.arange(len(lo)),col) for col in q.T],1)
    pins=np.r_[hi,lo[1:-1]]
    vals=np.vstack((upper,q[1:-1]))
    return smoothfield(len(v),t,pins,7)(vals-v[pins])

def mates(arcs,p,blink=False):
    pairs=[]
    for hi,lo in arcs:
        if blink:
            k=np.interp(np.arange(len(lo)),[0,4,26,30],[0,2,24,26])
            fine,coarse=lo,hi
        else:
            x=p[hi,0];u=p[lo,0]
            group=np.abs(x[:,None]-u).argmin(0)
            for i in range(1,len(group)):
                group[i]=min(len(x)-len(u)+i,max(group[i-1]+1,group[i]))
            k=np.interp(np.arange(len(hi)),group,np.arange(len(lo)))
            fine,coarse=hi,lo
        for i,j in zip(fine[1:-1],k[1:-1]):
            pairs.append((i,coarse[int(j)],coarse[int(j)+1],1-(j-int(j))))
    return pairs

def blink_pose(v,t,ids,reference,eyes):
    """Seat the incumbent's reconstructed wet margins over the new globes.

    Matching the arcs alone can leave a strip of the underside visible through
    the lower lid. Cut the adjacency at those arcs and constrain depth relative
    to the closed wet edge, allowing both layers to slide over the sphere.
    """
    from strain import limit,refine
    lids,_=arcs(ids,t)
    q=closed_lid(v,t,ids,reference,eyes)
    pairs=mates(lids,reference,True)
    pins=np.unique([x for k in lids for row in k for x in row])
    adj=sparse.csr_matrix((np.ones(t.size),(t.ravel(),np.roll(t,-1,1).ravel())),shape=(len(v),len(v)))
    free=~np.isin(np.arange(len(v)),pins)
    _,labels=sparse.csgraph.connected_components(adj[free][:,free],directed=False)
    inner=np.zeros(len(v),bool)
    inner[free]=labels!=np.bincount(labels).argmax()
    field=smoothfield(len(v),t,pins,reach=18)
    target=q[pins]-[0,.55,0]
    smooth=v+field(target-v[pins])
    historic=q+field(target-q[pins])
    y=.56*smooth+.44*historic
    for eye in eyes.values():
        delta=y-eye
        distance=np.linalg.norm(delta,axis=1)
        area=(distance<16)&(delta[:,1]<0)&inner
        soften=np.clip((16-distance)/2.4,0,1)*np.clip(-delta[:,1]/8,0,1)
        peak=12.59+np.minimum(1.,np.abs(delta[:,0])/12)*.15
        y[area]+=((peak[area]/distance[area]-1)*soften[area])[:,None]*delta[area]
        out=(distance<14.12)&(delta[:,1]<0)&~inner
        y[out]+=(14.12/distance[out]-1)[:,None]*delta[out]
    constraints=dict(pairs=pairs,eyes=list(eyes.values()))
    r=limit(v,y,t,steps=280,**constraints)
    depth=[]
    for hi,_ in lids:
        e=hi[np.argsort(r[hi,0])]
        x=r[e,0]
        indices=np.flatnonzero(inner&(r[:,0]>x[4])&(r[:,0]<x[-5])&(r[:,1]<0))
        ix=np.searchsorted(x,r[indices,0])
        j=e[ix]
        k=e[ix-1]
        a=(r[indices,0]-r[k,0])/(r[j,0]-r[k,0])
        ref=r[j]*a[:,None]+(1-a[:,None])*r[k]
        guard=(r[indices,1]-ref[:,1]<.5)&(abs(r[indices,2]-ref[:,2])<2)
        depth.extend(zip(indices[guard],j[guard],k[guard],a[guard],np.zeros(guard.sum())))
    r=refine(v,r,t,iterations=14,depth=depth,**constraints)
    return refine(v,r,t,iterations=8,**constraints),pairs,inner
