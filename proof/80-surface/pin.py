"""Pin a matched pair for later comparison, with the original calibrated cameras."""
from pathlib import Path
import sys
from checkpoint import CACHE,WEB,inputs,read,save,attach,review,unpack,Portrait,raster_camera,tracks,FIT,np,sample
from record_pair import digest,HERE


def pin(s,tag,label):
    stamp=read(CACHE/'corrected-card.json')
    doc=read(WEB/'steps.json')
    views=read(WEB/'views.json')
    entry=read(HERE/'transfer'/s.name/(s.variant+'-'+tag+'-run.json'))
    uid=entry['sha256'][:16]
    if entry['source']['sheet']!=doc['sheet'] or entry['sha256']!=digest(WEB/(uid+'.bin')):
        raise ValueError('Different source or mesh')
    chosen=next(x for x in doc['steps'] if x['key']==uid)
    chosen.pop('previous',None)
    chosen.update(solver=entry['method'],title='2 images · Front + left ¾',description=label)
    stamp['cameras']=chosen['cameras']
    cameras={k:Portrait(**params) for k,params in chosen['cameras'].items()}
    first=cameras['front']
    a,b,_,_=tracks(s,'left45')
    ids=np.ravel(list(FIT.values()))
    q,t,n=unpack(stamp)
    box=s.shape('front')
    world=first.unproject(np.c_[a[ids],sample(raster_camera(first,q,t,*box)[2],a[ids])])
    for key,cam in cameras.items():
        one=views[key]
        one.update(cam.record())
        one['marks']={stamp['key']:dict(expected=(a if key=='front' else b)[ids],projected=cam.project(world)[:,:2]),
                      uid:one['marks'][uid]}
        src=read(CACHE/('step1-'+key+'-report.json'))
        if src['camera']!=cam.record() or src['portrait']!=first.record() or src['export']!=stamp['key']:
            file='pinned-'+tag+'-'+key
            review(s,cam,(q,t,n),file,key=key,first=first,geo=True)
            src=read(CACHE/(file+'-report.json'))
        attach(s,views,stamp,src)
        attach(s,views,chosen,read(CACHE/(tag+('-front' if key=='front' else '')+'-report.json')))
    stamp['sky']=(WEB/(stamp['key']+'.ao')).exists()
    doc.update(steps=[stamp,chosen],current=label,active=False)
    for name,value in [('views',views),('steps',doc)]:
        path=WEB/('control-'+name+'.json')
        if path.exists():raise ValueError('Already pinned')
        save(path,value)
    print('Pinned',uid)


if __name__=='__main__':pin(inputs(sys.argv[1]),'transfer','Original two-view fit')

