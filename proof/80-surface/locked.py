"""Front stamp plus measured oblique samples within its occlusion volume."""
from oblique import *
from align import tracks
from depth.authority import hidden_patch,assert_locked
from depth.locks import History
from publish_step import update
from hashlib import sha256
from profiles import quantiles


def unpack(card):
    from mesh_store import payload as read_payload
    payload=read_payload(WEB/(card['key']+'.bin'))
    assert sha256(payload).hexdigest()[:16]==card['key']
    q=np.frombuffer(payload,'f',3*card['count']).reshape(-1,3)
    t=np.frombuffer(payload,'uint32',3*card['triangles'],offset=q.nbytes).reshape(-1,3)
    n=np.frombuffer(payload,'uint8',offset=q.nbytes+t.nbytes).reshape(-1,3)
    return q,t,n


def run(s,key):
    card=read(CACHE/'corrected-card.json')
    q,t,n=unpack(card)
    front=s.camera('front')
    a,b,c,row=tracks(s,key)
    with np.load(directory(s)/(key+'-decoded.npz')) as x:
        z=x['z']
        raw=x['raw']
        assert x['pack']==s.raw['views'][key]['pack']
    domain,valid,_=s.domain(key)
    o=measurement(s.native,key,s.raw,normals=True)
    extra,faces,support,stats=hidden_patch(q,t,front,c,z,domain,s.fixture.span)
    print(stats,len(extra),len(faces))
    history=History(front)
    history.accept('front',front,q,t,s.domain('front')[0],complete=True)
    faces,removed=history.clip(extra,faces)
    print('pruned',removed)
    ids,inv=np.unique(faces.ravel(),return_inverse=True)
    extra=extra[ids]
    normals=o.normal[support][ids]@c.R@front.R.T
    colors=np.uint8(np.rint(np.clip((normals*[-1,1,1]+1)*127.5,0,255)))
    merged=np.vstack([q,extra])
    indices=np.vstack([t,(inv.reshape(-1,3)+len(q)).astype('uint32')])
    rgb=np.vstack([n,colors])
    payload=merged.tobytes()+indices.tobytes()+rgb.tobytes()
    code=sha256(payload).hexdigest()[:16]
    (WEB/(code+'.bin')).write_bytes(payload)
    rec=dict(key=code,count=len(merged),triangles=len(indices),stamp=True,title='Front + left ¾',
             description='Front locked pixel for pixel. Left ¾ adds hidden surfaces only. The rear is open.')
    merged,indices,rgb=unpack(rec)
    result=assert_locked(q,t,n,merged,indices,rgb,s.shape('front'))
    print(result)
    history.verify(merged,indices)
    history.accept(key,c,merged,indices,domain)
    print('frozen',history.verify(merged,indices))
    report=dict(front=result,prior=card,merged=rec,removed=removed,proposal=stats,
                yaw=row['yaw'],camera=c.record(),input=s.raw['views'][key]['pack'],views={})
    for k in (key,'left','right'):
        camera=c if k==key else s.camera(k)
        mask=s.domain(k)[0]
        def score(v,f):
            hit,_,d=raster(camera.project(front.unproject(v)),f,*s.shape(k))
            ok=hit>=0
            return ok,d,dict(domain=int(mask.sum()),coverage=float(ok[mask].mean()),spill=int((~mask&ok).sum()))
        h,d,before=score(q,t)
        ok,depth,after=score(merged,indices)
        new=mask&ok&~h
        out=dict(before=before,after=after,gained=int(new.sum()),lost=int((mask&h&~ok).sum()),
            replaced=int((mask&ok&h&(d!=depth)).sum()))
        if k==key:
            out.update(newDepthMm=quantiles((depth-raw)[new&valid]),measuredNew=int((new&valid).sum()))
        print(k,out)
        report['views'][k]=out
    report['locks']=[lock.record() for lock in history.locks]
    save(OUT/'locked.json',report)
    save(CACHE/'locked-card.json',rec)
    if '--publish-diagnostic' in sys.argv:
        doc=read(WEB/'steps.json')
        doc['steps']=[card,rec]
        save(WEB/'next.json',doc)
        (WEB/'next.json').replace(WEB/'steps.json')
        update('','',current='Front unchanged · Testing the next view constraints')


if __name__=='__main__':
    run(inputs(sys.argv[1]),'left45')

