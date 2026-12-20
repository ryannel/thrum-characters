"""Separate the visible width of upper teeth from the width between the lips.

Use the original full-resolution label cells in the registered front view.
An enlarged dental-only study can check teeth but cannot define the lip turn.
The same camera, sampling grid and study coefficients drive both GLBs.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from measure_fit import ROOT,SETS,conform,parse,parts,region,PX,WIDTH,HEIGHT
from check_oral_material import macro_regions
from articulation import pose_weights
from capture_set import digest,roster
from oral_labels import front_enamel,mouth_fields
from review import fingerprint
from workflow import write


def columns(mask,minimum=.5,rate=PX):
    """The two sides need not meet. Occlusion can split a row into several teeth."""
    keep=np.flatnonzero(mask.sum(axis=0)>=minimum*rate)
    if not len(keep):return
    return int(keep[0]),int(keep[-1])


def span(mask,rate=PX):
    area=round(float(mask.sum())/rate**2,3)
    widths={}
    # Repeat at several support heights so a single thin edge is visible
    # in the report. An absent band is different from a zero-width tooth.
    for height in (.2,.5,1.,2.):
        ends=columns(mask,height,rate)
        widths[str(height)]=None if ends is None else round((ends[1]-ends[0]+1)/rate,3)
    return dict(widthMm=widths['0.5'],areaMm2=area,byHeightMm=widths)


def opening(mask):
    """Only take the oral component connected to the centre of the bite."""
    n,index,stats,_=cv2.connectedComponentsWithStats(mask.astype('B'))
    mid=mask.shape[1]//2
    hits=set(np.unique(index[:,mid-PX:mid+PX]))
    return np.isin(index,[i for i in range(1,n) if i in hits and stats[i,4]>=PX**2])


def centre(labels,gap):
    """Partition vertical exposure in the same central incisor window.

    The centre comes from the registered aperture, never an individual
    result. Heights add to the central opening. Heights of zero indicate
    no visible label. An unseen cutting edge has no measurable position.
    """
    h,w=labels.shape
    sl=slice(max(0,w//2-5*PX),min(w,w//2+5*PX))
    span=gap[:,sl]
    fields=labels[:,sl]
    def level(mask,high):
        red=mask if high else mask[::-1]
        cells=red.argmax(0)[red.any(0)]
        if not len(cells):return
        return round(float(np.median(h/2-cells)*(1. if high else -1.)/PX),3)
    def height(mask):
        return round(float(mask.sum(0).mean()/PX),3)
    upper=(fields==2)&span
    lower=(fields==5)&span
    gum=(fields==3)&span
    return dict(opening=height(span),upper=height(upper),lower=height(lower),gum=height(gum),
                other=height(span&~(upper|lower|gum)),lipTop=level(span,True),
                lipBottom=level(span,False),upperEdge=level(upper,False),lowerEdge=level(lower,True))


def measurements(labels,*,dental=False):
    teeth=labels==2
    if dental:return dict(upper=span(teeth))
    gap=opening(labels>0)
    teeth&=gap
    result=dict(upper=span(teeth),opening=span(gap),lower=span((labels==5)&gap),
                centreMm=centre(labels,gap))
    outer,inner=columns(gap),columns(teeth)
    if outer and inner:
        result['toLipMm']=[round((inner[0]-outer[0])/PX,3),round((outer[1]-inner[1])/PX,3)]
    return result


def sheet(fit,key,record,x,y):
    idx=next((i for i,group in enumerate(SETS) if key in group),None)
    if idx is None:return
    folder=fit.d/'performance'
    stem='lips-'+str(idx)
    mask=folder/(stem+'-mask.png')
    if not mask.is_file():return
    box=folder/(stem+'.json')
    rect=json.loads(box.read_text())[key]
    i,j,r,b=rect['cell']
    x0,y0,x1,y1=rect['box']
    # Use the same sampling convention and row repairs as observations.
    def patch(path,mode):
        with Image.open(path) as im:
            return np.asarray(im.convert('RGB').resize((2048,2048),mode))[j:b,i:r]
    lab=(patch(mask,Image.Resampling.NEAREST)>128).astype('B')@np.uint8([1,2,4])
    photo=folder/(stem+'.png')
    rgb=patch(photo,Image.Resampling.LANCZOS)
    lab,repair=front_enamel(lab,rgb,mouth_fields(folder,stem),rect['cell'])
    chart=np.asarray(record.get('mouthMatrix',record['matrix']))
    local=(np.stack([x,y],-1)-chart[2])@np.linalg.inv(chart[:2])
    xy=(local-[x0,y0])*[(r-i)/(x1-x0),(b-j)/(y1-y0)]
    # Map the RGB codes onto the material indices returned by measure_fit.
    indices=np.uint8([0,0,0,5,1,3,4,2])
    grid=indices[cv2.remap(lab,xy.astype('f'),None,cv2.INTER_NEAREST)]
    evidence=[box,mask,photo,*(folder/(stem+'-'+suffix+'.png') for suffix in ('normal','depth'))]
    return grid,dict(kind='expression',repair=repair,
                     inputs={p.name:digest(p) for p in evidence if p.is_file()})


def reference(fit,key,record,zero):
    yy,xx=np.mgrid[:HEIGHT,:WIDTH].astype('f')
    x,y=(xx+.5-zero[0])/PX,(zero[1]-yy-.5)/PX
    ref=sheet(fit,key,record,x,y)
    if ref:return ref
    if key!='stretch':return
    patches=macro_regions(fit,record,x,y)
    if not patches:return
    # A black pixel in this mask may be cheek, throat or exterior skin.
    return 2*patches['maxilla'].astype('B'),dict(kind='enlargement',
        inputs={p:digest(fit.d/p) for p in ('stretch.png','stretch.points.json','mouth-mask.png')})


def draw(rows,path,labels):
    # One common crop for all poses/columns. Reserve the caption row
    # above the tallest smile, including when a jaw is opened fully.
    ys,xs=np.where(np.any([g>0 for _,_,fields,_ in rows for g in fields],axis=0))
    top=max(0,min(ys.min(initial=132)-9,132))
    bottom=min(HEIGHT,max(ys.max(initial=396)+10,396))
    left=max(0,min(xs.min(initial=30)-9,30))
    right=min(WIDTH,max(xs.max(initial=WIDTH-30)+10,WIDTH-30))
    width,height=right-left+6,bottom-top+40
    board=Image.new('RGB',(width*len(labels),len(rows)*height+50),'#151c1e')
    pen=ImageDraw.Draw(board)
    for i,tag in enumerate(labels):
        pen.text((i*width+20,15),tag,font=ImageFont.load_default(size=20),fill='#f8e6d5')
    palette=np.uint8([[24,32,34],[104,59,61],[255,209,125],[145,92,91],[143,94,105],[178,175,169]])
    for row,(pose,dental,fields,stats) in enumerate(rows):
        for i,(tag,grid) in enumerate(zip(labels,fields)):
            panel=palette[np.where(grid==2,2,0) if dental else grid]
            y,x=50+row*height,i*width
            board.paste(Image.fromarray(panel[top:bottom,left:right]),(x,y+34))
            m=stats[i]
            w=m['upper']['widthMm']
            label='No exposed band' if w is None else f'Upper teeth {w:.1f} mm'
            opening_width=m.get('opening',{}).get('widthMm')
            if opening_width is not None:label+=f'    Opening {opening_width:.1f} mm'
            pen.text((x+16,y+7),pose+'    '+label,font=ImageFont.load_default(size=20),fill='#ffffff')
    board.save(path)


def check_model(name,info,inputs,scale,lod,sha):
    if str(lod) not in info['levels'] or sha!=info['resources'].get(f'lod{lod}.glb'):
        raise ValueError('Stale dental model '+name)
    if not inputs or info.get('captureDigest')!=inputs:
        raise ValueError('Different capture for '+name)
    if info.get('pupilSpanMm')!=scale or scale<=0 or not info.get('ipd',0)>0:
        raise ValueError('Changed pupil scale '+name)


def audit(name,roots,lod,out,keys):
    fit=conform(name)
    inputs=fingerprint(fit.d)[0]
    scale=fit.cfg.get('pupilSpanMm',62.5)
    heads={}
    models=[]
    for label,root in roots.items():
        folder=root/name
        info=json.loads((folder/'asset.json').read_text())
        model=folder/f'lod{lod}.glb'
        sha=digest(model)
        check_model(name,info,inputs,scale,lod,sha)
        unit=info['ipd']/(scale/100)
        offset=[0,fit.eye_y,fit.eye_z]-np.mean([eye[0] for eye in fit.eyes],0)
        origin=np.asarray(info['eye'])+offset*unit
        models.append((dict(parse(model,parts)),origin,unit))
        heads[label]=dict(mesh=sha,metadata=digest(folder/'asset.json'))
    results={}
    rows=[]
    for key in keys:
        record=fit.studies.get(key)
        if not record or record.get('prior'):continue
        renders=[region(fit,key,record,*model,labels_only=True) for model in models]
        zero=renders[0][1]
        if any(not np.array_equal(loc,zero) for _,loc in renders):raise ValueError('Camera mismatch')
        observed=reference(fit,key,record,zero)
        if observed is None:continue
        mask,source=observed
        dental=source['kind']=='enlargement'
        labels=['Study',*roots.keys()]
        fields=[mask,*[frame for frame,_ in renders]]
        stats=[measurements(v,dental=dental) for v in fields]
        results[key]=dict(source=source,weights=pose_weights()[key],samples=dict(zip(labels,stats)))
        rows.append((key,dental,fields,stats))
        print(name,key,source['kind'],'upper teeth mm',*[v['upper']['widthMm'] for v in stats])
    if not rows:raise ValueError('No paired dental observations for '+name)
    plot=out/f'{name}-lod{lod}.png'
    draw(rows,plot,labels)
    return dict(inputs=inputs,pupilSpanMm=scale,models=heads,poses=results,plate=digest(plot))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('names',nargs='+')
    cli.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    cli.add_argument('--earlier',type=Path,help='Optional earlier characters directory')
    cli.add_argument('--first-trial',action='append',default=[],metavar='NAME',
                     help='Label this earlier build as an unpublished first trial')
    cli.add_argument('--lod',type=int,choices=(0,1,2),default=0)
    cli.add_argument('--out',type=Path,required=True)
    opt=cli.parse_args()
    names=roster(opt.names)
    if opt.first_trial and (not opt.earlier or set(opt.first_trial)-set(names)):
        cli.error('--first-trial requires a named subject in --earlier')
    def roots(name):
        label='First trial' if name in opt.first_trial else 'Earlier'
        return ({label:opt.earlier} if opt.earlier else {})|{'Rebuild':opt.assets}
    opt.out.mkdir(exist_ok=True,parents=True)
    keys=('gentle','full','laugh','stretch','A','E','jaw')
    people={n:audit(n,roots(n),opt.lod,opt.out,keys) for n in names}
    write(opt.out/f'widths-lod{opt.lod}.json',dict(level=opt.lod,pixelsPerMm=PX,
          supportHeightMm=.5,posesSolver=digest(ROOT/'web/poses.js'),people=people))
