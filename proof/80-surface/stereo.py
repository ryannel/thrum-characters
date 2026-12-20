"""Preserve front appearance. Resolve range before accepting the next lock."""
from locked import *
from depth.stereo import align,correspond
from depth.paired import correct
from depth.widths import adjust
from depth.stereo import refine,resolve_rays
from base import ramp
from align import FIT
from raster import interp
from depth.rays import digest


def resolve(s,key,q,c,a,b):
    from clean import integrated
    f,p=load(s,'front'),load(s,key)
    f.z=integrated(s,f,measurement(s.native,'front',s.raw,normals=True),.32)
    with np.load(directory(s)/(key+'-decoded.npz')) as x:
        if x['pack']!=s.raw['views'][key]['pack']:
            raise ValueError('Different oblique depth source')
        p.z=x['z']
    p.cam=c
    span=s.fixture.span
    constraints=np.empty((0,2))
    sites=np.ravel(list(FIT.values()))
    f.z,correction=correct(f.cam,c,f.z,f.mask,a[sites],b[sites],np.array(constraints),span*.22)
    frontz,sidez,history=align(f,p,span)
    frontz,steps=correspond(f,p,frontz,span)
    history.extend(steps)
    for fine in (False,True):
        frontz,steps=refine(f,p,frontz,span,fine=fine)
        history.extend(steps)
    # Reconcile the opposite silhouette presented in the oblique.
    adjusted,steps=adjust(frontz,f.mask,f.cam,[(p.cam,p.mask)],span*.16,span*.06)
    coord=np.sign(p.cam.R[0]@f.cam.R[2])*(np.arange(frontz.shape[1])-f.cam.offset[0])/f.cam.scale
    frontz+=ramp(.3,.57,coord/span)*(adjusted-frontz)
    history.extend(steps)
    frontz=integrate(frontz,f.n,f.mask,f.cam.scale,span*.03,edge_scale=3/f.cam.scale)
    frontz,trial=resolve_rays(f,p,frontz,sidez,span)
    history.append(trial)
    idx=ndi.distance_transform_edt(~f.mask,return_distances=False,return_indices=True)
    y,x=q[:,1].astype(int),q[:,0].astype(int)
    out=q.copy()
    out[:,2]=frontz[tuple(idx[:,y,x])]
    return out,sidez,dict(align=history,anchors=correction)


def compare(s,c,vertices,tri,n,key):
    cam=s.camera('front')
    hit,bar,d=raster(c.project(cam.unproject(vertices)),tri,*s.shape(key))
    dom=s.domain(key)[0]
    ref=measurement(s.native,key,s.raw,normals=True)
    got=(hit>=0)
    valid=np.any(ref.normal!=0,axis=2)
    ok=got&valid
    pred=np.zeros_like(ref.normal)
    for i in range(0,len(hit),128):
        r=slice(i,i+128)
        good=ok[r]
        if good.any():
            rgb=interp(n,tri,hit[r][good],bar[r][good])
            pred[r][good]=unit((rgb/127.5-1)*[-1,1,1])@cam.R@c.R.T
    angle=np.rad2deg(np.arccos(np.clip(np.einsum('ijk,ijk->ij',pred,ref.normal),-1,1)))
    from depth.stereo import deviations
    m=dom&ok
    return dict(all=dict(domain=int(dom.sum()),coverage=float(got[dom].mean()),spill=int((~dom&got).sum()),
            normalDeg=quantiles(angle[m]),largeNormalErrors=int((angle[m]>45.).sum()),
            missingNormal=int((dom&~ok).sum())),patches=deviations(angle,dom,got,valid))


def build(s,key):
    base=read(CACHE/'corrected-card.json')
    q,t,n=unpack(base)
    f=s.camera('front')
    a,b,c,row=tracks(s,key)
    domain=s.domain(key)[0]
    o=measurement(s.native,key,s.raw,normals=True)
    original=q
    original_t=t
    q,z,stats=resolve(s,key,q,c,a,b)
    from depth.stereo import envelope
    q,stats['outline']=envelope(q,f,c,domain,s.fixture.span)
    from depth.breaks import separate
    q,split=separate(q,t,n,f,c,s.shape('front'),o.normal)
    print('split',split.sum())
    extra,faces,support,info=hidden_patch(q,t,f,c,z,domain,s.fixture.span,
                                         frame=s.shape('front'),split=split,normal=o.normal)
    from depth.breaks import extend_far_edge
    q,t,n=extend_far_edge(q,t,n,split)
    stats['firstTriangles']=len(t)
    hist=History(f)
    hist.accept('front',f,q,t,s.domain('front')[0],complete=True)
    faces,removed=hist.clip(extra,faces)
    # Constrain the midpoints as well as native centres. The new surface
    # may not show through between two original measurements.
    mid=History(f)
    size=tuple(2*np.array(s.shape('front'))-1)
    scale=np.float32([2,2,1])
    mid.accept('half',f,q*scale,t,np.zeros(size[::-1],bool))
    faces,pruned=mid.clip(extra*scale,faces)
    removed.update(pruned)
    del mid
    ids,inv=np.unique(faces.ravel(),return_inverse=True)
    from depth.authority import continuation
    obs=continuation(q,t,n,f,c,o.normal,s.fixture.span)
    normals=obs[support][ids]@c.R@f.R.T
    colors=np.uint8(np.rint(np.clip((normals*[-1,1,1]+1)*127.5,0,255)))
    merged=np.vstack([q,extra[ids]])
    indices=np.vstack([t,(inv.reshape(-1,3)+len(q)).astype('uint32')])
    rgb=np.vstack([n,colors])
    payload=merged.tobytes()+indices.tobytes()+rgb.tobytes()
    code=sha256(payload).hexdigest()[:16]
    (WEB/(code+'.bin')).write_bytes(payload)
    rec=dict(key=code,count=len(merged),triangles=len(indices),stamp=True,title='Front + left ¾',
             description='Front widths and map normals stay fixed. Shared points move in depth. The rear remains open.')
    merged,indices,rgb=unpack(rec)
    result=dict(afterPlacement=assert_locked(q,t,n,merged,indices,rgb,s.shape('front')))
    assert np.array_equal(original[:,:2],merged[:len(original),:2])
    # Verify the exported normal field at original pixel centres and
    # their midpoints even when a different triangle owns the sample.
    for factor in (1,2):
        scale=np.float32([factor,factor,1])
        size=(np.array(s.shape('front'))-1)*factor+1
        h,bar,d=raster(original*scale,original_t,*size)
        j,w,zf=raster(merged*scale,indices,*size)
        if not np.array_equal(h>=0,j>=0):
            raise ValueError('Front coverage changed')
        for start in range(0,len(h),128):
            r=slice(start,start+128)
            ok=h[r]>=0
            if not ok.any():
                continue
            before=interp(n,original_t,h[r][ok],bar[r][ok])
            after=interp(rgb,indices,j[r][ok],w[r][ok])
            if not np.array_equal(before,after):
                raise ValueError('Front normal codes changed')
        if factor==1:
            result.update(normalMismatch=0,totalPixels=h.size,hits=int((h>=0).sum()),added=0,lost=0)
            result['rangeChangeMm']=quantiles((zf-d)[h>=0])
        else:
            result['includingMidpoints']=dict(hits=int((h>=0).sum()),coverageChanges=0,normalMismatch=0)
        del h,j,bar,w,zf,d
    result['normalBytes']=digest(n[:len(original)])
    result['originalXY']=digest(original[:,:2])
    print('front',result)
    hist.accept(key,c,merged,indices,domain)
    report=dict(front=result,prior=base,merged=rec,removed=removed,proposal=info,stats=stats,
                yaw=row['yaw'],camera=c.record(),input=s.raw['views'][key]['pack'],
                locks=[lock.record() for lock in hist.locks],comparison={})
    score=compare(s,c,merged,indices,rgb,key)
    report['comparison']['stereo']=score
    print(key,score['all'],score['patches']['errors']['45']['largest'][:3])
    save(OUT/'stereo.json',report)
    save(CACHE/'stereo-card.json',rec)


if __name__=='__main__':
    build(inputs(sys.argv[1]),'left45')

