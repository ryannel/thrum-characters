"""One fitted short training suit. Reuse complete material rows and live PSD."""
import numpy as np
from scipy.sparse.csgraph import connected_components
from foundation import CACHE, OUT, adj, loops, norm, unit, smooth, normals, dump

def garment():
    a=np.load(CACHE/'cage.npz')
    q,t,v,w=[a[k] for k in ('q','t','v','w')]
    paths=list(loops(q,v))
    def ring(size,mid):
        return min((l for l in paths if len(l)==size),key=lambda l:norm(v[l].mean(0)-mid))
    collar=ring(64,[0,1.34,.001])
    sleeve=[ring(24,[sign*.239,1.172,-.010]) for sign in (-1,1)]
    shorts=[ring(24,[sign*.117,.664,.028]) for sign in (-1,1)]
    boundary=np.r_[collar,*sleeve,*shorts]
    G=adj(q,len(v))
    g=G.tolil()
    g[boundary,:]=0
    g[:,boundary]=0
    _,lab=connected_components(g.tocsr(),directed=False)
    keep=lab==lab[norm(v-[0,1.1,.10]).argmin()]
    keep[boundary]=True
    take=keep[q].all(1)
    ids=np.flatnonzero(keep)
    tri=t[take.repeat(2)]
    assert np.array_equal(np.unique(tri),ids)
    gc=adj(q[take],len(v))
    assert set((gc-gc.T).nonzero()[0])==set(boundary)
    n=normals(v,t)
    avg=G.multiply(1./np.diff(G.indptr)[:,None])
    nn=unit(.62*n+.38*(avg@n))
    x,y,z=v.T
    gap=.0046+.0015*smooth(.90,1.06,y)*smooth(1.25,1.16,y)
    # Less loft in the inguinal and axillary folds.
    axilla=smooth(.08,.14,abs(x))*smooth(.24,.16,abs(x))*smooth(1.11,1.19,y)*smooth(1.26,1.205,y)
    inside=smooth(.066,.008,abs(x))*smooth(.89,.79,y)
    gap*=(1-.59*axilla)*(1-.55*inside)
    gap[boundary]*=.72
    cloth=v+gap[:,None]*nn
    return dict(ids=ids,v=cloth[ids],q=np.searchsorted(ids,q[take]),t=np.searchsorted(ids,tri),
                w=w[ids],uv=np.load(CACHE/'atlas.npy')[take],faces=np.flatnonzero(take),
                collar=np.searchsorted(ids,collar),sleeves=np.searchsorted(ids,sleeve),
                shorts=np.searchsorted(ids,shorts),gap=gap[ids])

if __name__=='__main__':
    a=garment()
    print('Garment',len(a['ids']),len(a['q']),a['v'].min(0),a['v'].max(0),a['gap'].min())
    np.savez(CACHE/'garment.npz',**a)
