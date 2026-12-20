"""Write one immutable two-view mesh and verify it before any viewer update."""
from hashlib import sha256
from pathlib import Path
import sys
sys.path.insert(1,str(Path(__file__).resolve().parents[1]/'78-depth'))
from stereo import unpack, interp
from front import inputs, read, save, np, CACHE
from publish_step import WEB
from publish_review import attach
from inspect_pair import review
from depth.section import Portrait, raster_camera
from depth.camera import Camera
from depth.locks import History
from depth.occlusion import Shadow
from raster import raster, sample
from align import FIT, tracks


def export(mesh):
    q,t,n=mesh
    if not np.isfinite(q).all() or t.min()<0 or t.max()>=len(q) or q.shape!=n.shape:
        raise ValueError('Invalid surface')
    data=np.float32(q).tobytes()+np.uint32(t).tobytes()+np.uint8(n).tobytes()
    code=sha256(data).hexdigest()[:16]
    path=WEB/(code+'.bin')
    from mesh_store import write_payload
    write_payload(path, data)
    return dict(key=code,count=len(q),triangles=len(t),stamp=True,title='Current merge',
                description='Front widths and map normals stay fixed. Depth can change. The rear remains open.')


def guard(first,mesh,nt,size):
    """Retain the same front samples even for readers using linear Z."""
    q,t,n=mesh
    parallel=Camera(first.R,first.scale,first.offset)
    new=t[nt:]
    for camera in (first,parallel):
        h=History(camera)
        shape=(np.array(size)-1)*2+1
        pix=q*np.float32([2,2,1])
        h.accept('front',camera,pix,t[:nt],np.zeros(shape[::-1],bool))
        new,_=h.clip(pix,new)
        del h
    return q,np.vstack((t[:nt],new)),n


def verify(first,original,merged,size):
    q,t,n=original
    p,v,m=merged
    if not np.array_equal(q[:,:2],p[:len(q),:2]) or not np.array_equal(n,m[:len(n)]):
        raise ValueError('Moved a portrait ray or changed a normal')
    # A thin triangle can be wholly invisible at the test lattice yet
    # cross the first surface when zoomed or antialiased.
    blocked=Shadow(first,size,p,v[:len(t)]).test(p,v[len(t):])
    if blocked.any():raise ValueError(f'{blocked.sum()} triangles cross the continuous front')
    record={'continuous':dict(addedFaces=len(blocked),intersections=0)}
    for factor in (1,2):
        scale=np.float32([factor,factor,1])
        shape=(np.array(size)-1)*factor+1
        h,bar,d=raster(q*scale,t,*shape)
        j,w,z=raster(p*scale,v,*shape)
        if not np.array_equal(h>=0,j>=0):raise ValueError('Front coverage changed')
        for start in range(0,len(h),160):
            r=slice(start,start+160)
            ok=h[r]>=0
            if not ok.any():continue
            if not np.array_equal(interp(n,t,h[r][ok],bar[r][ok]),interp(m,v,j[r][ok],w[r][ok])):
                raise ValueError('Front codes changed')
        name='native' if factor==1 else 'includingMidpoints'
        record[name]=dict(hits=int((h>=0).sum()),coverageChanges=0,normalMismatch=0)
        del h,j,w,bar,d,z
        a,_,za=raster_camera(first,p*scale,v[:len(t)],*shape)
        b,_,zb=raster_camera(first,p*scale,v,*shape)
        if not np.array_equal(a,b) or not np.array_equal(za,zb):raise ValueError('Left patch visible to portrait')
        del a,b,za,zb
    return record


def contribution(first,cam,prior,current,domain):
    """What was gained and what was lost, in the same fixed sensor window."""
    a,t,_=prior
    b,v,_=current
    size=domain.shape[::-1]
    h,_,_=raster_camera(cam,cam.project(first.unproject(a)),t,*size)
    j,_,_=raster_camera(cam,cam.project(first.unproject(b)),v,*size)
    before,after=h>=0,j>=0
    return dict(pixels=int(domain.sum()),covered=int((domain&after).sum()),
                added=int((domain&(j>=len(t))).sum()),
                newlyCovered=int((domain&~before&after).sum()),
                lost=int((domain&before&~after).sum()))


def first_card(tag):
    # Old comparisons continue to refer to the unmodified raw stamp.
    refined=CACHE/(tag+'-stamp.json')
    return read(refined if refined.exists() else CACHE/'corrected-card.json')


def separate_stamp(first,original,raw,size):
    """Check all measured front samples after splitting discontinuous faces."""
    from depth.range_layers import separate_samples
    proposed=separate_samples(first,raw)
    saved=export(proposed)
    actual=unpack(saved)
    if not np.array_equal(actual[0][:len(raw[0])],raw[0]):
        raise ValueError('Measured front vertex changed')
    if len(actual[1])!=len(raw[1]):
        raise ValueError('Sample grid no longer continuous in the first camera')
    lock=verify(first,raw,actual,size)
    # Native depth codes are also exact. The two sides of a discontinuity
    # can have different interpolated depth *between* their samples.
    _,_,za=raster_camera(first,*raw[:2],*size)
    _,_,zb=raster_camera(first,*actual[:2],*size)
    if not np.array_equal(za,zb):raise ValueError('Changed native front range')
    return dict({**original,**saved},title='1 image · Front',
             description='Each measured depth stays on its original ray. Depth breaks separate visible layers.',
             archive=original['key'],sampleCount=len(raw[0]),rawLock=lock,nativeDepthMismatch=0)


def check(s,first,other,mesh,tag):
    orig=read(CACHE/'corrected-card.json')
    before=unpack(orig)
    if s.target=='single':
        from depth.range_layers import restore_unshared
        orig=separate_stamp(first,orig,before,s.shape('front'))
        save(CACHE/(tag+'-stamp.json'),orig)
        views=[('front',first,s.domain('front')[0]),('left45',other,s.domain('left45')[0])]
        mesh=restore_unshared(first,mesh,before,views,s.fixture.span)
    card=export(guard(first,mesh,len(before[1]),s.shape('front')))
    merged=unpack(card)
    lock=verify(first,before,merged,s.shape('front'))
    print('front',lock,flush=True)
    review(s,other,merged,tag,first=first,geo=True)
    if s.target=='single':
        review(s,first,merged,tag+'-front',key='front',first=first,geo=True)
    save(CACHE/(tag+'-card.json'),card)
    save(CACHE/(tag+'-verified.json'),dict(key=card['key'],prior=orig['key'],lock=lock))
    return card


def publish(s,tag,*,active=True,progress='Reviewing the left ¾ merge'):
    """Only make a camera, markers, analysis and mesh visible as one version."""
    from datetime import datetime,timezone
    prior=first_card(tag)
    card=read(CACHE/(tag+'-card.json'))
    record=read(CACHE/(tag+'-report.json'))
    checks=read(CACHE/(tag+'-verified.json'))
    if (checks['key'],checks['prior'])!=(card['key'],prior['key']):
        raise ValueError('Unverified mesh')
    views=read(WEB/'views.json')
    old=read(WEB/'steps.json')
    key='left45'
    if s.target=='single':
        if old.get('sheet')!=s.raw['inputs']['sheet'] or prior.get('sheet')!=old['sheet']:
            raise ValueError('Different source for the live merge')
        card.update(stage=2,title='2 images · Front + left ¾',sheet=old['sheet'],used=['front',key],
                    description='Front widths and map normals stay fixed. Only the front and left ¾ have been merged.')
    a,b,_,_=tracks(s,key)
    sites=np.ravel(list(FIT.values()))
    first,other=[(Portrait if 'center' in k else Camera)(**k) for k in (record['portrait'],record['camera'])]
    previous=old['steps'][-1]
    if previous['key']==card['key']:
        previous=next((x for x in old['steps'] if x.get('previous')),None)
    if previous and previous['key']!=prior['key']:
        previous=dict(previous,previous=True,title='Previous attempt',description='Earlier version with the same views.')
        if 'cameras' not in previous:
            previous['cameras']={k:{field:views[k][field] for field in ('R','scale','offset','center','inverse_distance') if field in views[k]} for k in ('front',key)}
    else:previous=None
    card['baseTriangles']=prior['triangles']
    if s.target=='single':
        original,merged=unpack(prior),unpack(card)
        count=prior['triangles']
        if 'continuous' not in checks['lock']:
            block=Shadow(first,s.shape('front'),merged[0],merged[1][:count]).test(merged[0],merged[1][count:])
            if block.any():raise ValueError('Continuous front crossings')
            checks['lock']['continuous']=dict(addedFaces=len(block),intersections=0)
            save(CACHE/(tag+'-verified.json'),checks)
        card['changes']={key:contribution(first,other,original,merged,s.domain(key)[0])}
        card['frontFixed']=checks['lock']['native']['hits']
        del original,merged
    for name,lens in [('front',first),(key,other)]:
        for field in ('center','inverse_distance'):views[name].pop(field,None)
        views[name].update(lens.record())
        prior.setdefault('cameras',{})[name]=card.setdefault('cameras',{})[name]=lens.record()
        ids=[previous['key']] if previous else []
        views[name]['marks']={i:v for i,v in views[name].get('marks',{}).items() if i in ids}
    for st in (prior,card):
        q,t,_=unpack(st)
        d=raster_camera(first,q,t,*s.shape('front'))[2]
        world=first.unproject(np.c_[a[sites],sample(d,a[sites])])
        for name,expected,projected in [('front',a[sites],a[sites]),(key,b[sites],other.project(world)[:,:2])]:
            views[name]['marks'][st['key']]=dict(expected=expected,projected=projected)
    attach(s,views,card,record)
    if s.target=='single':
        attach(s,views,card,read(CACHE/(tag+'-front-report.json')))
        # A step is meaningful only in the same sensor frame as its successor.
        # Regenerate the first-step review if its mesh or either lens changed.
        for label,lens in [('front',first),(key,other)]:
            file=CACHE/('step1-'+label+'-report.json')
            before=read(file) if file.exists() else {}
            if (before.get('export')!=prior['key'] or before.get('camera')!=lens.record()
                    or before.get('portrait')!=first.record() or 'creases' not in before.get('rays',{})):
                review(s,lens,unpack(prior),'step1-'+label,key=label,first=first,geo=True)
                before=read(file)
            attach(s,views,prior,before)
    if s.target=='single':
        from stages import upsert
        steps=upsert([prior,*old['steps'][1:]],card)
    else:
        steps=[prior]+([previous] if previous else [])+[card]
    for step in steps:step['sky']=(WEB/(step['key']+'.ao')).exists()
    doc=dict(old,steps=steps,current=progress,active=active,updated=datetime.now(timezone.utc).isoformat())
    for name,values in [('views',views),('steps',doc)]:
        temp=WEB/('next-'+name+'.json')
        save(temp,values)
        temp.replace(WEB/(name+'.json'))
    print('Live',card['key'],progress)


if __name__=='__main__':
    publish(inputs(sys.argv[1]),sys.argv[2])

