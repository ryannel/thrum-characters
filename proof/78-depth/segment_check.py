"""Independent first-surface envelope along selected continuous scan segments."""
from common import np,HERE,CACHE,read,sha,save
from itertools import combinations
from depth.rays import digest


def interval(vertices,t,p,q):
    # Independent batched solution for barycentric coordinates at both
    # endpoints. Intersect the interval with each affine half-space.
    P=vertices[t].astype(float)
    pick=((P[:,:,:2].max(axis=1)>=np.minimum(p,q))&
          (P[:,:,:2].min(axis=1)<=np.maximum(p,q))).all(axis=1)
    ids=np.flatnonzero(pick)
    faces=P[ids]
    a=np.concatenate((faces[:,:,:2],np.ones((*faces.shape[:2],1))),axis=2).transpose((0,2,1))
    use=np.abs(np.linalg.det(a))>=1.e-10
    ids=ids[use]
    coord=np.linalg.solve(a[use],np.array([[*p,1.],[*q,1.]]).T)
    z=np.einsum('ij,ijk->ik',faces[use,:,2],coord)
    result=[]
    for face,ends,(start,finish) in zip(ids,coord,z,strict=True):
        low,high=0.,1.
        for x,y in ends:
            if x<0. and y<0.:
                high=-1.
                break
            if x<0.:
                low=max(low,x/(x-y))
            if y<0.:
                high=min(high,x/(x-y))
        if high>low:
            result.append(dict(face=int(face),a=low,b=high,base=start,slope=finish-start))
    return result


def envelope(rows):
    # Include every triangle-interval endpoint and every depth ordering
    # change. Between consecutive events the topmost triangle is fixed.
    events={0.,1.}
    for r in rows:
        events.update([r['a'],r['b']])
    for u,v in combinations(rows,2):
        if u['slope']==v['slope']:
            continue
        x=(v['base']-u['base'])/(u['slope']-v['slope'])
        if max(u['a'],v['a'])<x<min(u['b'],v['b']):
            events.add(x)
    edges=sorted(events)
    result=[]
    for a,b in zip(edges,edges[1:]):
        if b-a<1.e-10:
            continue
        x=.5*(a+b)
        top=max((r for r in rows if r['a']<=x<=r['b']),key=lambda r:r['base']+x*r['slope'])
        u,v=[top['base']+t*top['slope'] for t in (a,b)]
        if result and result[-1]['face']==top['face']:
            result[-1].update(b=b,z1=v)
        else:
            result.append(dict(a=a,b=b,face=top['face'],z0=u,z1=v))
    return result


def check():
    source=HERE/'orla/saved-crossings.json'
    data=read(source)
    result=dict(source=sha(source),program=sha(HERE/'segment_check.py'),samples=[])
    for step in data['steps']:
        for k,r in step.get('examples',{}).items():
            if not k.endswith('/height'):
                continue
            path=CACHE/'segments'/r['archive']
            assert sha(path)==r['hash']
            with np.load(path,allow_pickle=False) as f:
                v,t=f['v'],f['t']
            p=np.array([r['x'],r['y']])
            q=np.array([r['x2'],r['y2']])
            rows=interval(v,t,p,q)
            top=envelope(rows)
            same=all(len(set(t[a['face']])&set(t[b['face']]))==2 for a,b in zip(top,top[1:]))
            jump=max((abs(a['z1']-b['z0']) for a,b in zip(top,top[1:])),default=0.)
            err=max(abs(top[0]['z0']-r['z0']),abs(top[-1]['z1']-r['z1']))
            assert (top[0]['face'],top[-1]['face'])==(r['near'],r['far'])
            print(step['order'],k,'triangle intervals',len(rows),'visible',len(top),'shared',same,
                  'largest jump',jump,'float32 error',err,flush=True)
            result['samples'].append(dict(step=step['order'],probe=k,source=r['key'],start=p,end=q,
              detectorJump=r['z0']-r['z1'],requestedPx=r['delta'],weight=r['weight'],influence=r['mm'],
              geometry=digest(v),triangles=digest(t),intervals=rows,visible=top,
              shared=same,maxJump=jump,rasterError=err))
    save(HERE/'orla/segments.json',result)


if __name__=='__main__':
    check()
