"""Audit local beard detection and flat attachment on independent texture samples.

Use the same fixtures, input digests and pupil calibration on both versions.
A flat attachment tests spatial support, length and colour. It cannot test the
profile or the behaviour of the groom on the moving, curved jaw.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
from facial_growth import CASES,fixture


def samples(seed,count):
    rng=np.random.default_rng(seed)
    for i in range(count):
        yield dict(seed=int(rng.integers(10_000,10**9)),
                   lighting=round(float(rng.uniform(-1.,1.)),3),
                   scale=round(float(rng.uniform(.78,1.42)),3))


def compare(truth,mask):
    matched=int(np.count_nonzero(truth&mask))
    guess=int(mask.sum())
    actual=int(truth.sum())
    return dict(truth=actual,detected=guess,overlap=matched,
                recall=round(matched/actual,5) if actual else None,
                precision=round(matched/guess,5) if guess else None)


def inspect(detector,kind,params,*,panel=None):
    if kind=='oblique-light':
        from oblique_light import cheek
        rgb,q,truth=cheek(**params)
    else:
        rgb,q,truth=fixture(kind,**params)
    h=hashlib.sha256(rgb.tobytes()+q.tobytes()+truth.tobytes()).hexdigest()
    d=detector.evidence(rgb,q)
    active=bool(d['report']['active'])
    mask=(d['weight']>.14)&active
    scores=compare(truth,mask)
    height,width=truth.shape
    p=np.array([[0.,0.,0.],[width,0.,0.],[0.,height,0.],[width,height,0.]])
    triangles=np.array([[0,1,2],[2,1,3]])
    pixels=p[:,:2]@d['axes']+d['origin']
    roots=detector.bind(d,p,triangles,pixels)
    rows=dict(count=len(roots),insideLipGuard=int((mask&(d['margin']<=2.8)).sum()))
    placed=np.zeros_like(mask)
    if len(roots):
        a,b,c=p[triangles[roots[:,0].astype(int)]].transpose(1,0,2)
        xy=a+(b-a)*roots[:,1:2]+(c-a)*roots[:,2:3]
        x,y=np.rint(xy[:,:2]).astype(int).T
        placed[y,x]=True
        within=truth[y,x]
        rows['insideTruth']=int(within.sum())
        rows['inGuard']=int((d['margin'][y,x]<=2.8).sum())
        rows['p95LengthMm']=round(float(np.percentile(roots[:,5],95)),4)
        rows['medianRGB']=np.median(roots[:,9:12],axis=0).round(1).astype(float).round(1).tolist()
    if panel is not None:panel.extend([d['rgb'],truth,mask,placed])
    return dict(case=kind,**params,sha256=h,active=active,**scores,flat=rows)


def examples(rows):
    """Show the lowest mask overlap per family and any missed growth."""
    for kind in dict.fromkeys(r['case'] for r in rows):
        group=[r for r in rows if r['case']==kind]
        def rank(r):
            union=r['truth']+r['detected']-r['overlap']
            return (r['overlap']/union if union else 1.,-r['flat']['count'])
        ordered=sorted(group,key=rank)
        yield ordered[0]
        if ordered[0]['truth'] and not ordered[0]['active'] and ordered[-1]['active']:
            yield ordered[len(ordered)//2] if ordered[len(ordered)//2]['active'] else ordered[-1]


def gallery(detector,report,path):
    """Recreate selected frames with the exact same root placement."""
    import cv2
    from PIL import Image,ImageDraw,ImageFont
    rows=list(examples(report['rows']))
    w,h=268,174
    out=Image.new('RGB',(174+4*w,56+len(rows)*h),'#171b1e')
    draw=ImageDraw.Draw(out)
    try:font=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',16)
    except OSError:font=ImageFont.load_default(size=16)
    def label(x,y,t,col='#dce2e6'):
        draw.text((x,y),t,font=font,fill=col)
    for i,title in enumerate(('Input','Growth region','Detector  >  0.14','Roots on plane')):
        label(160+i*w,16,title)
    params=('seed','lighting','scale','angle','peak','amplitude','side','length','span')
    for j,item in enumerate(rows):
        fields=[]
        result=inspect(detector,item['case'],{k:item[k] for k in params if k in item},panel=fields)
        if result!=item:raise ValueError('Non-repeatable growth observation')
        plate,truth,mask,placed=fields
        y=46+j*h
        label(15,y+35,item['case'])
        label(15,y+65,str(item['seed']),'#9fa9aa')
        passed=bool(item['truth'])==item['active']
        label(15,y+96,str(item['flat']['count'])+' roots','#b2d8d1' if passed else '#ffa686')
        point=cv2.dilate(placed.astype('B'),np.ones((3,3),'B'))>0
        for i,region in enumerate((None,truth,mask,point)):
            rgb=plate.astype(float)
            if region is not None:
                rgb*=.52
                rgb[region]=np.array([55,231,205])*.78+.22*plate[region]
                if i>=2:rgb[region&~truth]=[255,133,91]
            tile=Image.fromarray(rgb[85:539].astype('B')).resize((w-8,h-10),Image.Resampling.LANCZOS)
            out.paste(tile,(160+i*w,y))
    path.parent.mkdir(parents=True,exist_ok=True)
    out.save(path,quality=95,subsampling=0)


def group(items):
    def ratio(a,b):
        n=sum(x[b] for x in items)
        return round(sum(x[a] for x in items)/n,4) if n else None
    inside=sum(x['flat'].get('insideTruth',0) for x in items)
    roots=sum(x['flat']['count'] for x in items)
    return dict(n=len(items),present=sum(bool(x['truth']) for x in items),
                active=sum(x['active'] for x in items),
                attached=sum(bool(x['flat']['count']) for x in items),
                roots=roots,insideTruth=inside,rootPrecision=round(inside/roots,5) if roots else None,
                inGuard=sum(x['flat'].get('inGuard',0) for x in items),
                recall=ratio('overlap','truth'),precision=ratio('overlap','detected'))


def run(detector,options):
    params=samples(options.seed,options.count)
    kinds=CASES
    sources=['facial_growth.py']
    if options.oblique_light:
        from oblique_light import draws
        params=draws(params,options.seed)
        kinds=('oblique-light',)
        sources.append('oblique_light.py')
    rows=[inspect(detector,k,p) for p in params for k in kinds]
    totals={k:group([x for x in rows if x['case']==k]) for k in kinds}
    for key,value in totals.items():
        print(key,value,flush=True)
    # The detector now calls several modules. Hash their actual source,
    # including the modules from the frozen build when auditing an old run.
    code=Path(detector.__file__).resolve().parent
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
           for p in [*sorted(code.glob('beard*.py')),code/'hair_orientation.py',code/'base.py']
           if p.is_file()}
    return dict(seed=options.seed,rounds=options.count,implementation=files,
                fixtures=hashlib.sha256(b''.join((ROOT/'tests'/f).read_bytes() for f in sources)).hexdigest(),
                detector=hashlib.sha256(Path(detector.__file__).read_bytes()).hexdigest(),
                cases=totals,rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipeline',type=Path,default=ROOT/'pipeline')
    parser.add_argument('--seed',type=int,default=20261217)
    parser.add_argument('--count',type=int,default=5)
    parser.add_argument('--oblique-light',action='store_true',
                        help='Exercise oriented grain and changing cheek light on bare skin')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--panel',type=Path,help='Render and recheck the lowest-overlap case in each group')
    args=parser.parse_args()
    if args.count<1:parser.error('Need at least one sample set')
    if not (args.pipeline/'beard.py').is_file():parser.error('Missing detector')
    sys.path.insert(0,str(args.pipeline.resolve()))
    import beard
    report=run(beard,args)
    if args.panel:gallery(beard,report,args.panel)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
