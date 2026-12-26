"""Short, side-parted coiled cards. Canonical pins reference the unsplit outer cage."""
from foundation import SCALE,HAIR,CACHE, OUT, norm, unit, smooth, normals, np, dump, sha
from cage import quads_to_tri
from body.integrity import tree

CENTER=np.array([0.,1.535,.027])
def hairline(v):
    x,h,z=(v-CENTER).T
    deg=np.degrees(np.arctan2(x,z))
    lat=np.interp(abs(deg),[0,12,25,40,50,59,65,70,75,82,94,105,114,124,138,159,180],
                       [54,57,57,52,40,32,14,-4,1,10,12,9,-2,-25,-45,-56,-58])
    lat+=2*np.sin(.22*deg)+.78*np.sin(.39*deg)+.45*np.cos(.91*deg)
    return 1000*h-lat

def coil(seed,roots,no,baby):
    rng=seed
    num=len(roots)
    N=8 if baby else 16
    def rand(lo=0.,hi=1.):
        return rng.uniform(lo,hi,(num,1,1))
    u=np.linspace(0,1,N)[None,:,None]
    p=roots[:,None,:]
    n=no[:,None,:]
    x,y,z=(p-CENTER).transpose(2,0,1)[:,:,:,None]
    side=np.where(x<.023,-1,1)
    side=np.where((z<.045)&(abs(x-.023)<.037),np.where(rand()<.52,1,-1),side)
    up=smooth(.008,.068,y)
    # Part to subject left with the larger bank swept over the right temple.
    flow=np.concatenate([(.28+.7*up)*side, .12-.86*(1-up)+.87*smooth(.031,.084,z),
                         -.58-.35*up+.5*smooth(.022,-.027,z)],axis=2)
    flow+=rng.normal(0,.3,flow.shape)
    axis=unit(flow-n*(n*flow).sum(2,keepdims=True))
    width=unit(np.cross(n,axis))
    phase=rand(0,2*np.pi)
    winding=np.sign(rand(-1,1))
    if baby:
        L=rand(.010,.026)
        H=rand(.002,.006)
        radius=rand(.001,.0035)
        turns=rand(.38,.93)
        scale=rand(.00065,.00175)
    else:
        L=rand(.013,.029)
        H=rand(.014,.028)+.013*up+.010*smooth(.014,-.026,x)*up
        radius=rand(.003,.0078)
        turns=rand(1.02,1.97)
        scale=rand(.0048,.0087)
    if HAIR['style']!='curls':
        swept=HAIR['style']=='swept_short'
        length=1. if swept else .57
        L=rand(.024,.046)*length*(.55+.45*up)
        H=rand(.006,.013)*length*(1+1.25*up)
        radius=rand(.0006,.002)
        turns=rand(.12,.37)
        scale=rand(.0035,.0067)
        if baby:L*=.46;H*=.48;scale*=.30
    wave=phase+2*np.pi*turns*winding*u
    r=radius*smooth(0,.42,u)*(1-.24*u)
    # Cylindrical loops around the local sweep. The first millimetres lift
    # directly off the pinned root. Tips arc back into neighbouring clumps.
    height=.0016+H*(1-(1-u)**2.4)-u**4*.27*H
    if baby:height+=.0006
    ridge=p+height*n+axis*(L*u+r*np.sin(wave))+width*r*np.cos(wave)
    tangent=unit(np.gradient(ridge,axis=1))
    # Rotation-minimising frames prevent flips at the crest of a loop.
    lateral=np.zeros_like(ridge)
    lateral[:,0]=unit(np.cross(tangent[:,0],axis[:,0]))
    for j in range(1,N):
        previous=lateral[:,j-1]
        lateral[:,j]=unit(previous-tangent[:,j]*(tangent[:,j]*previous).sum(1,keepdims=True))
    twist=rand(-1.45,1.45)+.45*np.sin(phase+u*5)
    lateral=lateral*np.cos(twist)+np.cross(tangent,lateral)*np.sin(twist)
    thick=scale*(.21+.79*smooth(0,.23,u))*(1-.88*smooth(.51,1,u))
    return np.stack([ridge-.5*thick*lateral,ridge+.5*thick*lateral],axis=2),N

def build():
    a=dict(np.load(CACHE/'cage.npz'))
    v,t,w,q=a['v'],a['t'],a['w'],a['q']
    n=normals(v,t)
    edge=hairline(v)
    # Ears are excluded by the growth boundary. Avoid animated jaw and lid sites.
    outside=(n*unit(v-CENTER)).sum(1)>.34
    valid=outside&(w[:,5]>.995)&(v[:,1]>1.469)
    use=valid[t].all(1)&(edge[t].mean(1)>-5)
    scalp=np.flatnonzero(use)
    assert len(scalp)>500
    pts=v[t[scalp]]
    size=norm(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]))
    rng=np.random.default_rng(51562)
    skin=tree(v,t)
    pins=[];bar=[];vv=[];faces=[];chart=[];cols=[];pin_id=[]
    def add(ids,bary,points,quads,uv,color,attach):
        attach=np.asarray(attach)+sum(len(row) for row in pins)
        pin_id.append(attach)
        pins.append(ids)
        bar.append(bary)
        faces.append(quads+sum(map(len,vv)))
        vv.append(points)
        chart.append(uv)
        cols.append(color)
    # Soft underlayer. Each point has a material-triangle corner pin.
    mask=(valid[q].all(1)&(edge[q].mean(1)>4))
    cap_id,cap_q=np.unique(q[mask],return_inverse=True)
    cap_q=cap_q.reshape(-1,4)
    corner=np.unique(t.ravel(),return_index=True)[1][cap_id]
    reach=smooth(1,35,edge[cap_id])
    cap=v[cap_id]+n[cap_id]*(.00145+(.012 if HAIR['style']=='curls' else .003)*reach)[:,None]
    cap_uv=np.broadcast_to(np.array([[.005,.005],[.065,.005],[.065,.065],[.005,.065]]),
                          (len(cap_q),4,2))
    add(corner//3,np.eye(3)[corner%3],cap,cap_q,cap_uv,
        np.full((len(cap_id),3),np.array(HAIR['color'])*.60),np.arange(len(cap)))
    counts=[]
    for baby,count in ((False,2560 if HAIR['style']=='curls' else 3050),(True,1050)):
        sel=rng.choice(len(scalp),size=count*16,p=size/size.sum())
        ids=scalp[sel]
        b=rng.exponential(1.,(len(ids),3));b/=b.sum(1,keepdims=True)
        pos=np.einsum('ij,ijk->ik',b,v[t[ids]])
        inside=hairline(pos)
        good= (inside>=-6)&(inside<11) if baby else (inside>3)
        ix=np.flatnonzero(good)[:count]
        ids,b,pos=ids[ix],b[ix],pos[ix]
        normal=unit(np.einsum('ij,ijk->ik',b,n[t[ids]]))
        cards,N=coil(rng,pos,normal,baby)
        idx=np.arange(len(cards)*N*2).reshape(len(cards),N,2)
        quads=np.stack((idx[:,:-1,0],idx[:,:-1,1],idx[:,1:,1],idx[:,1:,0]),axis=-1)
        # Reject the complete card if a tip would enter an ear or the forehead.
        tri=quads_to_tri(quads.reshape(-1,4))
        hair=tree(cards.reshape(-1,3),tri)
        reject=np.unique([j//(2*(N-1)) for _,j in skin.overlap(hair)]).astype(int)
        accept=np.ones(len(cards),bool)
        accept[reject]=False
        # A tip that merely clears a resting helix can still enter the ear
        # during cheek lift. Reserve 0.7 mm at all vertices, in the bind.
        for i,pt in enumerate((cards.reshape(-1,3)*1000.).tolist()):
            if skin.find_nearest(pt,.7)[0] is not None:accept[i//(2*N)]=False
        cards=cards[accept]
        count=len(cards)
        counts.append(count)
        quads=quads[:count].reshape(-1,4)
        along=np.tile(np.repeat(np.linspace(0,1,N),2),count)
        u=np.tile([.093,.996],count*N)
        uv=np.c_[u,.005+.99*along]
        strand=rng.uniform(.52,1.42,(count,1))
        amber=rng.random(count)<.065
        strand[amber]*=1.62
        tint=np.array(HAIR['color'])*strand
        tint[amber]*=np.array([1.37,1.47,1.22])
        taper=.5+.68*along
        color=tint.repeat(2*N,axis=0)*taper[:,None]
        add(ids[accept],b[accept],cards.reshape(-1,3),quads,uv[quads],color,np.arange(count).repeat(N*2))
    points=np.vstack(vv)
    polys=np.vstack(faces)
    tri=quads_to_tri(polys)
    hair_w=np.zeros((len(points),89))
    hair_w[:,5]=1
    ids=np.concatenate(pins).astype('<u4')
    bary=np.vstack(bar).astype('<f4')
    mapping=np.concatenate(pin_id).astype('<u4')
    anchors=np.einsum('ij,ijk->ik',bary,v[t[ids]])
    off=points-anchors[mapping]
    canonical=OUT/'hair_roots.npz'
    np.savez_compressed(canonical,triangle=ids,barycentric=bary,pin=mapping,offset_m=(off*SCALE).astype('<f4'),
                        vertices=t[ids].astype('<u4'))
    np.savez(CACHE/'hair.npz',v=points,q=polys,t=tri,w=hair_w,uv=np.vstack(chart),color=np.vstack(cols).clip(0,1),pin=mapping)
    summary=dict(anchors=len(ids),pins_sha256=sha(canonical),card_counts=counts,
                 vertices=len(points),triangles=len(tri),cap_quads=len(cap_q),
                 attached_bone="head",index_type=str(ids.dtype),largest_triangle_id=ids.max(),
                 min_head_mass=w[t[ids],5].min(),rest_skin_hits=len(skin.overlap(tree(points,tri))))
    print(summary)
    dump(OUT/'hair.json',summary)

if __name__=='__main__':build()
