"""Isolate the decoder. No spatial filters, pose changes or mesh fitting."""
from clean import *
from render import label,BG,MINT,TEXT,DIM
from multifit import depth_axis
from depth.rays import interior
from depth.palette import RGB,AXIS
from depth.rays import digest


def run(s):
    o=measurement(s.native,"front",s.raw,normals=True)
    mask=o.valid
    raw=ROOT/'sources'/s.name/'depth.png'
    assert sha(raw)==read(s.path/'source.json')['portrait']['inputs']['depth']
    rgb=np.array(Image.open(raw).convert('RGB'))
    c=s.reg['views']['front']['calibration']
    a=depth_axis(rgb)*c['scale']+c['bias']
    assert np.array_equal(a,o.z)
    b=ranges(s,o)
    lo,hi=np.percentile(a[mask],[.1,99.9])
    receipt=read(raw.with_suffix('.json'))
    assert receipt['sha256']==sha(raw)
    assert receipt['inputs']=={'front.png':sha(raw.with_name('front.png'))}
    report=dict(model=receipt['model'],inputs=receipt['inputs'],rgb=sha(raw),mask=digest(mask),scale=c['scale'],bias=c['bias'],display=[lo,hi])
    # Pixels whose closest branch of the red corner changes between neighbours.
    # Require positive progress on BOTH branches within a quarter interval.
    x=rgb[...,0].astype(int)-255
    y=rgb[...,1].astype(int)
    bend=mask&(x<0)&(x>-32)&(y>0)&(y<32)
    sides=(a>c['bias']-.8*c['scale'])
    crossing=bend[1:]&bend[:-1]&(sides[:-1]!=sides[1:])
    report['crossingPairs']=int(crossing.sum())
    page=Image.new('RGB',(1740,1120),BG)
    for i,(name,z) in enumerate([('Nearest colour segment',a),('Continuous conversion',b)]):
        diff=abs(np.diff(z,axis=0))[crossing]
        stats=np.percentile(diff,[50,95,100])
        print(name,len(diff),stats)
        report[name]=dict(median=stats[0],p95=stats[1],max=stats[2],normalErrorDeg=normal_error(z,o))
        d=np.uint8(np.where(mask,np.clip((z-lo)*218/(hi-lo)+24,24,242),14))
        cache=CACHE/'live'
        cache.mkdir(exist_ok=True)
        path=cache/('front-before.png' if i==0 else 'front-corrected.png')
        Image.fromarray(d).save(path)
        pic=Image.fromarray(d).convert('RGB')
        label(page,(26+864*i,22),name,27,MINT,'bold')
        tile=pic.crop((333,40,1783,1800)).resize((823,999),Image.Resampling.LANCZOS)
        page.paste(tile,(26+864*i,69))
    label(page,(26,1082),'Same source pixels, mask, scale and grayscale range. No smoothing. Black dots are excluded by the supplied face mask.',21,DIM)
    page.save(OUT/'depth.jpg',quality=98,subsampling=0)
    report['sample']=[dict(x=1058,y=j,rgb=rgb[j,1058],original=a[j,1058],corrected=b[j,1058]) for j in (253,254)]
    print(report['sample'])
    save(OUT/'band.json',report)


if __name__=='__main__':
    run(inputs(sys.argv[1]))
