"""Tailor two open quad patterns from complete anatomical rings, relax normals, hang the trouser legs and ease the knit waist."""
from foundation import *
from scipy.sparse.csgraph import dijkstra
from body.integrity import tree,crossings
from testpose import poses,rot,model,skin
from thrum_pipeline.verify import evaluate_deformation_gate
def build(k):
    a=dict(np.load(CACHE/'cage.npz'))
    q,t,v,w=[a[b] for b in ('q','t','v','w')]
    canonical=np.load(BASELINE/'tmp/source.npz')['v'][:len(v)]
    crew=STYLE['cut']=='crew_tailored'
    paths=list(loops(q,canonical))
    def ring(size,mid):
        return min((l for l in paths if len(l)==size),key=lambda l:norm(canonical[l].mean(0)-mid))
    top=k=='Knit'
    if top:
        bands=[ring(110,[0,1.359,.003]),ring(62,[0,.942,.01])]+[ring(36,[s*.25,1.20,-.04]) for s in (-1,1)]
        seed=[0,1.1,.10]
    else:
        bands=[ring(62,[0,.965,.013])]+[ring(36,[s*.157,.106 if crew else .223,-.046]) for s in (-1,1)]
        seed=[.11,.60,.075]
    boundary=np.concatenate(bands)
    G=adj(q,len(v))
    g=G.tolil();g[boundary,:]=0;g[:,boundary]=0
    _,lab=connected_components(g.tocsr(),directed=False)
    keep=lab==lab[norm(canonical-seed).argmin()]
    keep[boundary]=True
    take=keep[q].all(1)
    if top and not crew:
        mid=canonical[q].mean(1); X,Y,Z=mid.T
        take&=(abs(X)<.144+.012*smooth(1.25,1.32,Y))|(Y<1.135)
    ids=np.unique(q[take])
    gc=adj(q[take],len(v))
    if top:boundary=np.unique((gc-gc.T).nonzero()[0])
    gc=adj(q[take],len(v))
    assert set((gc-gc.T).nonzero()[0])==set(boundary)
    n=normals(v,t)
    avg=sparse.diags(1./np.diff(G.indptr))@G
    nn=n.copy()
    for _ in range(5):nn=.25*nn+.75*(avg@nn)
    nn=unit(nn)
    x,y,z=canonical.T
    u=abs(x)
    ring_d=dijkstra(G,indices=boundary,min_only=True)
    band=smooth(2.4,.5,ring_d)
    if top:
        ax=smooth(.08,.14,u)*smooth(.24,.16,u)*smooth(1.11,1.19,y)*smooth(1.27,1.21,y)
        fold=np.sin(90*y+30*x+np.sin(35*z))*np.cos(21*x-9*y)
        gap=.006+.002*fold+.012*smooth(1.138,.979,y)+.002*band
        gap*=(1-.64*ax)
        if crew:
            pit=smooth(.098,.142,u)*smooth(.257,.201,u)*smooth(1.115,1.185,y)*smooth(1.304,1.266,y)
            # At the concave fold preserve true vertex normals. Filtering
            # across opposite sides of the crease sends the cuff through skin.
            nn=unit(nn+(n-nn)*pit[:,None])
            gap=gap*(1-pit)+.00042*pit
            gap+=.004*smooth(.222,.259,u)
        cloth=v+gap[:,None]*nn
        # Relax the stepped armhole boundary tangentially while preserving the original clearance.
        rim=abs(gc-gc.T)
        armhole=boundary[(v[boundary,1]>1.09)&(abs(v[boundary,0])>.108)]
        op=sparse.diags(1./np.maximum(1,np.asarray(rim.sum(1)).ravel()))@rim
        for _ in range(0 if crew else 7):
            change=(op@cloth-cloth)[armhole]
            normal=nn[armhole]
            cloth[armhole]+=.31*(change-normal*(change*normal).sum(1)[:,None])
        colors=np.tile(STYLE['top'],(len(v),1))
        colors*=1-.56*band[:,None]
        colors+=((ring_d==1)&((u<.1)|(y<1.09)))[:,None]*np.array(STYLE['trim'])
    else:
        center=np.interp(y,[.1,.31,.44,.55,.72],[.157,.145,.122,.11,.105])
        angle=np.arctan2(u-center,z-np.interp(y,[.1,.35,.44,.55,.72],[-.046,-.036,-.018,-.003,.003]))
        fold=.004*np.sin(7*angle+11*y+.64*np.sin(19*y+angle))+.002*np.cos(11*angle+10*y)
        fold+=.004*np.sin(110*y+4*angle)*np.exp(-((y-.42)/.10)**2)
        gap=.009+(.012+fold)*smooth(.84,.655,y)+.020*smooth(.34,.112,y)+.0015*band
        gap*=1-.69*smooth(.083,.012,u)*smooth(.89,.73,y)
        gap*=1-.30*smooth(.872,.94,y)
        knee=smooth(.31,.41,y)*smooth(.58,.48,y)*smooth(-.02,-.054,z)
        gap=gap*(1-knee)+.004*knee
        crease=smooth(.91,.82,y)*smooth(.66,.735,y)*np.maximum(smooth(.09,.029,u),smooth(.045,.082,z))
        gap=gap*(1-crease)+.00085*crease
        if crew:gap*=1-.24*smooth(.48,.195,y)
        ny=nn.copy()
        ny[:,1]*=smooth(.55,.79,y)
        cloth=v+gap[:,None]*ny
        colors=np.tile(STYLE['legs'],(len(v),1))
        colors*=1-.46*band[:,None]
        colors+=np.exp(-(angle-.023)**2/.013)[:,None]*[.02,.022,.027]
    Q=q[take].copy()
    uv=a['uv'][take].copy()
    if top:
        rim=np.isin(Q,boundary)
        flip=(rim.sum(1)==3)&rim[:,0]&rim[:,2]
        for table in (Q,uv):table[flip]=np.roll(table[flip],1,axis=1)
    Q=np.searchsorted(ids,Q)
    return dict(ids=ids,v=cloth[ids],q=Q,t=tri(Q),
                w=w[ids],uv=uv,color=colors[ids],pin_weights=np.maximum(0,1.-dijkstra(G,indices=bands[0],min_only=True)[ids]/4))
def test(parts):
    a=dict(np.load(CACHE/'cage.npz'))
    v=a['v']
    from score import frame
    span=[('Arrival'+str(f),frame('Arrival',f)) for f in range(170,195)]
    for label,T in [('rest',np.tile(np.eye(4),(89,1,1))),*list(poses())[:11],*span]:
        d=model().delta(T)
        body=skin(v+d,a['w'],T)
        skin_tree=tree(body,a['t'])
        other=None
        for k,m in parts.items():
            w,t,r=m['w'],m['t'],m['v']
            p=skin(r+d[m['ids']],w,T)
            obj=tree(p,t)
            h=np.array(obj.overlap(skin_tree),int).reshape(-1,2)
            c=crossings(p,t,obj)
            layer=[] if other is None else other.overlap(obj)
            other=obj
            result=evaluate_deformation_gate(r,p,t,region='body',stage='post_corrective',local_rotations=rot(w,T,t))
            if len(h) or len(c) or len(layer) or not result.passed:
                print(label,k,len(h),len(c),len(layer),result.reasons)
                for hits in (h,c):
                    if len(hits):
                        pts=r[t[hits[:,0]]].mean(1)
                        print('range',pts.min(0).round(3),pts.max(0).round(3))
def write(parts):
    data=[]
    for i,(k,m) in enumerate(parts.items()):
        np.savez(CACHE/(k.lower()+'.npz'),**m)
        rest=k+'_rest.obj'
        with (OUT/rest).open('w') as f:
            for p in m['v']*SCALE:print('v',*p,file=f)
            for q in m['q']:print('f',*(q+1),file=f)
        data.append(dict(name=k,mesh=k,layer_index=i+1,coupling_mode='loose_draped',density_kg_m2=[.285,.195][i],
                         stretch_stiffness=[1650.,480.][i],poisson_ratio=[.26,.34][i],bend_stiffness=[.000064,.000019][i],
                         thickness_mm=[1.25,1.6][i],friction=[.47,.56][i],pin_weights=m['pin_weights'].tolist(),rest_sim_cage=rest))
    dump(OUT/'garment_physics.json',dict(units='m, kg, s, Y up. Stretch N/m, bend N m. OBJ point order = _VID + 1.',garments=data))
    a=np.load(CACHE/'cage.npz')
    x,y,z=a['v'].T
    region=np.select([y>1.36,(abs(x)>.195)&(y>.83),y>1.11,y>.96,y>.73,y>.49,y>.105],
                     ['head','arm','thorax','abdomen','pelvis','thigh','calf'],'foot')
    props={'head':[.004,55,.33,.15],'arm':[.009,28,.32,.38],'thorax':[.015,21,.45,.36],
           'abdomen':[.022,13,.44,.46],'pelvis':[.026,17,.42,.31],'thigh':[.018,23,.39,.33],
           'calf':[.011,32,.32,.24],'foot':[.005,68,.49,.11]}
    dump(OUT/'soft_tissue.json',dict(mesh='Body',index='canonical _VID',units='thickness metres, stiffness kPa, damping ratio, sliding fraction',
        regions={k:dict(zip(['thickness','stiffness','damping','sliding'],p)) for k,p in props.items()},vertex_region=region.tolist()))
if __name__=='__main__':
    parts={k:build(k) for k in ['Trousers','Knit']}
    write(parts);test(parts)
