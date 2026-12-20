"""Audit exports on fixed cameras, including the actual triangles."""
from locked import *
from clay.score import angular_error
from dataclasses import replace
from clean import ranges

from raster import interp
from depth.stereo import deviations


def audit(s,rec,title):
    c=Camera(**read(OUT/'stereo.json')['camera'])
    q,t,n=unpack(rec)
    f=s.camera('front')
    v=f.unproject(q)
    result={'export':rec['key'],'views':{}}
    nfirst=read(CACHE/'corrected-card.json')['triangles']
    for k in ('front','left45'):
        o=measurement(s.native,k,s.raw,normals=True)
        if k=='left45':
            o=replace(o,camera=c,z=np.load(directory(s)/(k+'-decoded.npz'))['raw'])
        if k=='front':
            o=replace(o,z=ranges(s,o))
        hit,bar,d=o.render(v,t)
        ok=hit>=0
        dom=s.domain(k)[0]
        angle,measured=angular_error(o,(v,t),hit,bar)
        authored=np.full(d.shape,np.nan,'f')
        for i in range(0,len(d),128):
            roi=slice(i,i+128)
            m=ok[roi]&measured[roi]
            if not m.any():
                continue
            rgb=interp(n,t,hit[roi][m],bar[roi][m])
            normal=unit((rgb/127.5-1)*[-1,1,1])@f.R@o.camera.R.T
            authored[roi][m]=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',normal,o.normal[roi][m]),-1,1)))
        regions=dict(all=dom)
        stats={}
        for name,m in regions.items():
            mo=measured&m&ok
            stats[name]=dict(domain=int(m.sum()),missed=int((m&~ok).sum()),
                            depth=quantiles((d-o.z)[ok&o.valid&m]),mapDegrees=quantiles(authored[mo]),
                            triangleDegrees=quantiles(angle[mo]),large=int((authored[mo]>45.).sum()))
        seam=[]
        for axis in (0,1):
            both=np.take(ok,range(d.shape[axis]-1),axis=axis)&np.take(ok,range(1,d.shape[axis]),axis=axis)
            edge=np.diff((hit>=nfirst).astype('i'),axis=axis)!=0
            seam.extend(np.abs(np.diff(d,axis=axis))[both&edge])
        result['views'][k]=dict(regions=stats,spill=int((~dom&ok).sum()),depthStepAtJoin=quantiles(np.array(seam)),
                                 geometricPatches=deviations(angle,dom,ok,measured))
        print(k,'seam',result['views'][k]['depthStepAtJoin'])
        print({name:[q['missed'],*[round(q[v]['median'],1) if q[v] else None for v in ('depth','mapDegrees','triangleDegrees')]] for name,q in stats.items()})
    save(OUT/(title+'.json'),result)


if __name__=='__main__':
    audit(inputs(sys.argv[1]),read(CACHE/(sys.argv[2]+'-card.json')),sys.argv[2]+'-audit')

