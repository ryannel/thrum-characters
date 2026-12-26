"""Rejoin original quad edge chains, then fair the transition in the rest cage."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from foundation import CACHE, adj, edges, loops, norm, unit, smooth, volume, normals, dump, OUT

# Pinned ICT Light topology, from submental midline around to C2. The two
# 32-edge paths pass between changes of valence on either side of the mastoid.
LEFT = [9013,9331,9330,9360,9266,9265,9263,9318,9353,9313,9308,9307,9306,9380,9381,9382,
        9383,9384,9385,9399,9109,11127,10985,11015,11226,11227,11228,11229,11025,11133,11026,11153,10850]
RIGHT = [9013,9015,9014,9048,8944,8943,8941,8998,9040,8993,8988,8987,8986,9069,9070,9071,
         9072,9073,9074,9088,8786,10826,10680,10710,10933,10934,10935,10936,10720,10832,10721,10857,10850]

def cut(v,q,chain,seed):
    """Flood faces on just one side of a closed edge walk."""
    n=len(v)
    graph=adj(q,n).tolil()
    graph[chain,:]=0
    graph[:,chain]=0
    _,lab=connected_components(graph.tocsr(),directed=False)
    keep=lab==lab[seed]
    keep[chain]=True
    idx=np.flatnonzero(keep)
    faces=keep[q].all(1)
    g=adj(q[faces],n)
    assert set((g-g.T).nonzero()[0])==set(chain)
    return idx,faces,np.searchsorted(idx,q[faces]),np.searchsorted(idx,chain)

def quads_to_tri(q):
    return q[:,[0,1,2,0,2,3]].reshape(-1,3)

def collar_relief(v,normal):
    """Draw the clavicular arc and the medial and inferior scapular borders."""
    x,y,z=v.T*1000
    u=abs(x)
    clav=1290.+.195*u-4*np.sin((u-20)*.048)
    front=smooth(2,25,u)*smooth(164,113,u)*smooth(10,45,z)
    bump=lambda a,w: np.exp(-.5*(a/w)**2)
    ridge=(4.2*bump(y-clav,9)-1.4*bump(y-clav-19,12)-.8*bump(y-clav+18,11))*front
    back=smooth(-50,-84,z)*smooth(1130,1192,y)*smooth(1312,1274,y)
    side=56+.18*(1240-y)
    blade=(3.1*bump(u-side,13)*bump(y-1225,62)+2.5*bump(u-86,31)*bump(y-1252-.35*(u-86),16)
           -1.6*bump(u-side+20,12)*bump(y-1210,60))*back
    return np.stack((ridge,blade))[:,:,None]*normal[None,:,:]*.001

def build():
    a=np.load(CACHE/'source.npz')
    bv,bq,hv,hq=[a[k] for k in ('bv','bq','hv','hq')]
    bpath=next(l for l in loops(bq,bv) if len(l)==64 and 4556 in l)
    bpath=np.roll(bpath,-np.where(bpath==4556)[0][0])
    if bv[bpath[1],0]<0:bpath=np.r_[bpath[0],bpath[:0:-1]]
    hpath=np.array(LEFT[:-1]+RIGHT[:0:-1])
    bi,bf,bot,low=cut(bv,bq,bpath,np.argmin(bv[:,1]))
    hi,hf,top,high=cut(hv,hq,hpath,np.argmax(hv[:,1]))
    top+=len(bi)
    high+=len(bi)
    assert abs(bv[bpath[0],0])<.001 and abs(bv[bpath[32],0])<.001
    v=np.r_[bv[bi],hv[hi]]
    w=np.r_[a['bw'][bi],a['hw'][hi]]
    # Material rows are shared vertices, including both end chains.
    count=6
    interior=len(v)+np.arange(64*count).reshape(count,64)
    rows=np.vstack([low,interior,high])
    neck=np.stack((rows[:-1],np.roll(rows[:-1],-1,axis=1),
                   np.roll(rows[1:],-1,axis=1),rows[1:]),axis=2).reshape(-1,4)
    q=np.vstack((bot,top,neck))
    u=(np.arange(1,count+1)/(count+1))[:,None,None]
    def bridge(x):
        return np.vstack([x,(x[low]*(1-u)+x[high]*u).reshape(-1,x.shape[1])])
    v=bridge(v)
    w=bridge(w)
    n=len(v)
    g=adj(q,n)
    assert g.nnz==4*len(q) and (g-g.T).nnz==0 and g.data.max()==1
    assert connected_components(g)[0]==1 and n-len(q)==2
    deg=np.diff(g.indptr)
    assert deg.min()>=3 and (deg[interior]==4).all()
    # Diffuse over the two boundary rings and a falloff to either side.
    # Tangential relaxation takes out the zigzag of the ICT cut. Preserve
    # radial volume by attenuating the normal component after the first pass.
    avg=sparse.diags(1./deg)@g
    relax=np.zeros(n)
    relax[rows.ravel()]=1.
    for f in (.83,.6,.36,.15,.045):
        relax=np.maximum(relax,((g@relax)>0)*f)
    for it in range(32):
        delta=avg@v-v
        if it>=6:
            radial=unit((v-[0,0,.011])*[1,0,1])
            delta-=.83*(delta*radial).sum(1,keepdims=True)*radial
        v+=relax[:,None]*delta*.77
    # The upper and lower strips blend into an anatomical neck station.
    # Jaw diffusion is retained up into the chin. Axial weights fade before
    # the oral cavity (no blending to neck on floor or gums).
    x,y,z=v.T
    near=relax.copy()
    for _ in range(4):near=np.maximum(near,((g@near)>0)*1.)
    sc=smooth(1.295,1.375,y)*near
    share=smooth(1.333,1.445,y+.31*(z-.016))
    axial=np.zeros_like(w)
    axial[:,4]=1-share
    axial[:,5]=share
    axial*=1-w[:,70:71]
    axial[:,70]=w[:,70]
    w+=(axial-w)*sc[:,None]
    for _ in range(12):w+=(avg@w-w)*(.52*relax[:,None])
    w=np.maximum(w-np.partition(w,-5,axis=1)[:,-5,None],0.)
    w[w<1e-7]=0
    w/=w.sum(1,keepdims=True)
    t=quads_to_tri(q)
    # Retain exactly the body diagonals and the ICT reference diagonal.
    t[:2*len(bot)]=np.searchsorted(bi,a['bt'].reshape(-1,2,3)[bf].reshape(-1,3))
    assert np.array_equal(np.sort(t[:2*len(bot)].reshape(-1,6),axis=1)[:,[0,-1]],
                          np.sort(bot,axis=1)[:,[0,-1]])
    nn=normals(v,t)
    relief=collar_relief(v,nn)
    v+=relief.sum(0)
    # Soft sternomastoid convergence toward the notch.
    scm=np.exp(-.5*((abs(x)-(.017+.27*(y-1.310)))/.0075)**2)
    v+=nn*(.0018*scm*smooth(1.292,1.35,y)*smooth(1.441,1.392,y)*smooth(.005,.037,z))[:,None]
    assert volume(v,t)>0
    # Carry per-corner chart boundaries for the rest of the atlas only.
    huv=np.concatenate([a['huv'][:len(hq)],a['huv'][len(hq):,2:]],axis=1)
    olduv=np.concatenate([a['buv'][bf],huv[hf],np.zeros((len(neck),4,2))])
    face_q=np.arange(len(bot),len(bot)+len(top))
    neck_q=np.arange(len(bot)+len(top),len(q))
    seam=quads_to_tri(neck)
    tri=v[seam]
    a1,a2=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
    facing=np.einsum('ij,ij->i',unit(np.cross(a1,a2)),unit(nn[seam].mean(1)))
    print('Join',len(bi),len(hi),n,len(q),float(facing.min()),'edge mm',
          np.percentile(norm(v[neck]-v[np.roll(neck,-1,axis=1)])*1000,[0,50,100]),
          'valence',np.unique(deg[high],return_counts=True),'volume',volume(v,t))
    np.savez(CACHE/'cage.npz',v=v,w=w,q=q,t=t,rows=rows,orig_uv=olduv,bi=bi,hi=hi,face_q=face_q,
             neck_q=neck_q,relief=relief,head_fade=1-relax[len(bi):len(bi)+len(hi)])
    dump(OUT/'cage.json',dict(vertices=n,quads=len(q),edges=g.nnz//2,connected_components=1,
         boundary_edges=0,nonmanifold_edges=0,euler=n-g.nnz//2+len(q),volume_m3=volume(v,t),
         join_quads=len(neck),circumference_edges=64,interior_rings=count,
         min_join_normal_dot=facing.min(),max_weights=np.count_nonzero(w,axis=1).max(),
         rest_clavicle_scapula_peak_mm=1000*norm(relief).max(1)))

if __name__=='__main__':build()
