"""Audit what happened to the front and which pixels the new view added."""
from join import *
from clean import ranges
from hashlib import sha256
from profiles import profile_rows


def marks(s,geometry,a,b,cam):
    f=s.camera('front')
    v,t=geometry
    d=raster(f.project(v),t,*s.shape('front'))[2]
    ids=[*np.ravel(list(FIT.values())),*(i for group in CHECK.values() for i in group)]
    z=sample(d,a[ids])
    v=f.unproject(np.c_[a[ids],z])
    q=cam.project(v)
    depth=raster(cam.project(geometry[0]),t,*s.shape('left45'))[2]
    miss=sample(depth,q[:,:2])-q[:,2]
    row=dict(projected=q[:,:2],reference=b[ids],depthBehindMm=miss,groups={})
    r=(q[:,:2]-b[ids])/cam.scale
    for name,g in [('fit',FIT),('check',CHECK)]:
        k=[ids.index(i) for group in g.values() for i in group]
        row['groups'][name]=quantiles(np.linalg.norm(r[k],axis=1))
    row['front']=a[ids]
    row['noseMm']=r[-2:]
    return row


def verify(s,key,save_live):
    with np.load(directory(s)/'joined.npz') as data:
        v,t=data['v'],data['t']
    a,b,c,row=tracks(s,key)
    views=read(WEB/'views.json')
    views[key].update(c.record())
    views[key]['title']='Left ¾'
    report=dict(camera=c.record(),yaw=row['yaw'],motion=read(directory(s)/'motion.json'),stages={})
    start=load(s,'front')
    start.z=np.load(directory(s)/'c32.npy')
    old,tri=start.grid()
    with np.load(directory(s)/(key+'-decoded.npz')) as x:
        raw=x['raw']
    for title,geom in [('Fitted surface',(np.float32(old),tri)),('Added left ¾',(v,t))]:
        payload=np.float32(geom[0]).tobytes()+np.uint32(geom[1]).tobytes()
        code=sha256(payload).hexdigest()[:16]
        result=dict(key=code,sha=sha256(payload).hexdigest(),views={})
        report['stages'][title]=result
        result['anchors']=marks(s,geom,a,b,c)
        print(title,code,result['anchors']['groups'],result['anchors']['noseMm'])
        for k in ('front',key,'left','right'):
            dom=s.domain(k)[0]
            cam=c if k==key else s.camera(k)
            hit,bar,z=raster(cam.project(geom[0]),geom[1],*s.shape(k))
            ok=hit>=0
            stats=dict(domain=int(dom.sum()),missing=int((dom&~ok).sum()),spill=int((~dom&ok).sum()),
                       covered=float(ok[dom].mean()))
            if k in ('front',key):
                o=measurement(s.native,k,s.raw,normals=True)
                o=replace(o,camera=cam,z=raw if k==key else ranges(s,o))
                stats['valid']=int(o.valid.sum())
                stats['depthMm']=quantiles((z-o.z)[ok&o.valid])
                angle,valid=angular_error(o,geom,hit,bar)
                stats['normalDeg']=quantiles(angle[ok&valid])
                stats['normalValid']=int(valid.sum())
                stats['common']=int((ok&valid&o.valid).sum())
                if title=='Fitted surface':
                    np.savez(directory(s)/(k+'-prior.npz'),z=z,ok=ok)
                else:
                    with np.load(directory(s)/(k+'-prior.npz')) as before:
                        prior=before['ok']
                        stats['gained']=int((dom&ok&~prior).sum())
                        stats['lost']=int((dom&~ok&prior).sum())
                        stats['motion']=quantiles((z-before['z'])[dom&ok&prior])
            else:
                prof=profile_rows(cam,dom,ok,s.fixture.span,s.fixture.points)
                stats.update(line19=prof['line19'],sections=prof['sections'])
            result['views'][k]=stats
            print(k,round(stats['covered']*100,3),stats['spill'],[(q,round(stats[q]['median'],3)) for q in ['depthMm','normalDeg','motion'] if q in stats])
    save(OUT/'left45-fit.json',report)
    if save_live:
        for k in ('front',key):
            views[k]['marks']={}
            for rec in report['stages'].values():
                data=rec['anchors']
                views[k]['marks'][rec['key']]=dict(expected=data['front' if k=='front' else 'reference'][:10],
                    projected=data['front' if k=='front' else 'projected'][:10])
        save(WEB/'new.json',views)
        (WEB/'new.json').replace(WEB/'views.json')
        with Image.open(WEB/(key+'-corrected.png')) as im:
            im.save(WEB/(key+'-depth.jpg'),quality=99)
        shade(v,t)
        update('Added left ¾','Eye and mouth widths put the turn at 31°. The side scan adds the ear, jaw and scalp. The back is open.',
               v,t,current='Inspecting left ¾ and checking the front')


if __name__=='__main__':
    verify(inputs(sys.argv[1]),'left45','--live' in sys.argv)

