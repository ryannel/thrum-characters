"""Private cross-view checks before any shape is fitted to the depth images."""
import numpy as np
from PIL import Image,ImageDraw

from banana import sha
from clay.observations import component,DENSE
from clay.score import Fixture,windows
from depth.rays import interior,digest
from depth.camera import Camera
from depth.intervals import Cells,locate
from .capture import plate,read,save
from .diagnostic import caption,BG,PAPER,MINT,NEAR,HOLE,UNAVAILABLE
from .fields import measurement

MARGIN = 1.+np.sqrt(2.)
# Codes index the native PNG. Missing observations are never successes.
NAMES = ('outside','possible','rangeConflict','outlineConflict','undecided','noDepth')
COLOURS = np.array([BG,(150,186,188),NEAR,HOLE,UNAVAILABLE,(95,95,96)],np.uint8)
LEGEND = ('Outside','Possible','Range conflict','Outline conflict','Undecided','No depth')
TITLES = ('Front','Left 45°','Left','Left 135°','Back','Right 135°','Right','Right 45°',
          'Above','Below','Portrait')


def probe(view,domain,peers,tolerance,*,block=65536):
    """Check unbounded and measured intervals on the very same silhouette cells."""
    peers = tuple(peers)
    if (domain.dtype!=bool or domain.shape!=view.valid.shape or np.any(view.valid&~domain)
            or not peers or not np.isfinite(tolerance) or tolerance<0
            or not isinstance(block,int) or block<1):
        raise ValueError('Expected registered silhouettes, aligned support and a tolerance')
    out = {'domain':domain,'valid':view.valid}
    for tag,use in [('free',domain),('bounded',view.valid)]:
        state = np.full(domain.shape,-2,dtype=np.int8)
        depth = np.full(domain.shape,np.nan)
        y,x = np.nonzero(use)
        for start in range(0,len(y),block):
            v,u = y[start:start+block],x[start:start+block]
            limits = None
            if tag=='bounded':
                d = view.z[v,u].astype(float)
                limits = np.column_stack((d-tolerance,d+tolerance))
            status,z = locate(view.camera,np.column_stack((u,v)),peers,limits)
            state[v,u],depth[v,u] = status,z
        out[tag],out[tag+'Mm'] = state,depth
    a,b = out['free'],out['bounded']
    if np.any((a==0)&(b==1)):
        raise ArithmeticError('A point inside a restricted interval must be possible on the full ray')
    label = np.zeros(domain.shape,np.uint8)
    label[domain] = 5
    label[view.valid] = 4
    label[(a==0)&view.valid] = 3
    label[(a==1)&(b==0)] = 2
    label[b==1] = 1
    out['labels'] = label
    return out


def describe(data,box=np.s_[:,:],mask=None):
    domain = data['domain'][box]
    take = domain if mask is None else domain&mask
    code = data['labels'][box][take]
    counts = dict(zip(NAMES[1:],map(int,np.bincount(code,minlength=len(NAMES))[1:]),strict=True))
    total = int(take.sum())
    if sum(counts.values())!=total:
        raise ValueError('Unclassified source cells')
    return dict(interior=total,valid=total-counts['noDepth'],**counts,
                freeRejected=int(((data['free'][box]==0)&take).sum()),
                freeUndecided=int(((data['free'][box]==-1)&take).sum()),
                boundedRejected=int(((data['bounded'][box]==0)&take).sum()),
                boundedUndecided=int(((data['bounded'][box]==-1)&take).sum()))


def preview(samples,path,count,tolerance):
    cols = 5 if len(samples)==10 else 4
    rows = (len(samples)+cols-1)//cols
    w,h = cols*344+48,rows*388+205
    img = Image.new('RGB',(w,h),BG)
    draw = ImageDraw.Draw(img)
    caption(draw,30,22,'THRUM    /    SOURCE RAYS',21,MINT)
    caption(draw,30,58,f'{count} witness views    /    ±{tolerance:.3f} mm    /    '
            'Each ray is tested independently. A possible point does not prove a common surface.',20)
    for i,tag in enumerate(LEGEND[1:],1):
        x = 33+(i-1)*218
        draw.rectangle((x,108,x+17,125),fill=tuple(COLOURS[i]))
        caption(draw,x+28,104,tag,19)
    for i,(name,small,counts) in enumerate(samples):
        x,y = 28+(i%cols)*344,159+(i//cols)*388
        caption(draw,x,y,name,22,MINT)
        img.paste(small,(x+(320-small.width)//2,y+34+(300-small.height)//2))
        n = counts['valid']
        if n:
            caption(draw,x,y+340,f"Range {counts['rangeConflict']/n:.1%}    "
                    f"Outline {counts['outlineConflict']/n:.1%}",18,PAPER)
    caption(draw,30,h-40,'Percentages use every interior pixel with measured depth. '
            'View index.json for masks, camera calibration and missing samples.',17)
    img.save(path,quality=95,subsampling=0)


def inspect(atlas,calibration,native,out,limits,count):
    """Audit registered inputs only. Never change a camera, range field or rig."""
    raw = read(native/'registration.json')
    reg = read(calibration/'cameras.json')
    if (count not in (4,10) or raw['calibration']!=sha(calibration/'cameras.json')
            or sha(plate(atlas))!=raw['inputs']['sheet'] or sha(atlas/'review.json')!=reg['review']):
        raise ValueError('Different source sheet, review or calibration')
    fixture = Fixture.load(calibration,reg)
    tolerance = limits['depth']['toleranceSpan']*fixture.span
    close = 'atlasFront' in raw['views']
    sequence = ('atlasFront' if close else 'front',*DENSE[1:])
    required = sequence if count==10 else sequence[:8:2]
    targets = {}
    with Image.open(plate(atlas)) as img:
        for key,row in zip(sequence,read(atlas/'review.json')['cells'],strict=True):
            if key not in required:
                continue
            spec = raw['views'][key]
            mask = component(np.asarray(img.crop(row['crop']).convert('RGB')).min(2)<220)
            if digest(interior(mask))!=spec['source']:
                raise ValueError('Different native silhouette in '+key)
            targets[key] = Cells.from_mask(Camera(**spec['camera']),mask,pixels=MARGIN,margin=tolerance)
    out.mkdir(parents=True,exist_ok=True)
    records = dict(calibration=raw['calibration'],registration=sha(native/'registration.json'),
           inputs=raw['inputs'],review=reg['review'],witnesses=list(required),
           toleranceMm=tolerance,marginPx=MARGIN,cellAllowancePx=np.sqrt(.5),
           code=dict(zip(range(len(NAMES)),NAMES)),states={'1':'point','0':'impossible',
           '-1':'unresolved','-2':'not tested'},published=False,
           assumption='Fixed orthographic cameras, common opaque exterior and complete silhouettes',
           views={})
    samples = []
    observed = sequence+(('front',) if close else ())
    for key,title in zip(observed,TITLES[:len(observed)],strict=True):
        view = measurement(native,key,raw)
        spec = raw['views'][key]
        with np.load(native/(key+'.npz'),allow_pickle=False) as record:
            domain = record['domain']
        if digest(domain)!=spec['source']:
            raise ValueError('Different source interior')
        peers = {j:q for j,q in targets.items() if j!=key}
        fields = probe(view,domain,peers.values(),tolerance)
        counts = describe(fields)
        regions = {label:describe(fields,roi[1],roi[2]) if roi else None
                   for label,roi in windows(view,fixture,domain).items()}
        archive = out/(key+'.npz')
        np.savez_compressed(archive,**fields)
        png = out/(key+'.png')
        Image.fromarray(COLOURS[fields['labels']]).save(png)
        with Image.open(png) as small:
            small.thumbnail((320,300),Image.Resampling.LANCZOS)
            samples.append((title,small.copy(),counts))
        records['views'][key] = dict(witnesses=list(peers),camera=view.camera.record(),
              silhouette=spec['source'],valid=spec['mask'],depth=spec['reference'],
              background=spec['background'],boundary=spec['boundary'],counts=counts,regions=regions,
              arrays=dict(file=archive.name,sha256=sha(archive)),map=dict(file=png.name,sha256=sha(png)))
        print(key,'range conflicts',counts['rangeConflict'],'outline conflicts',counts['outlineConflict'],
              'undecided',counts['undecided'],'of',counts['valid'],'valid rays',flush=True)
        del fields
    preview(samples,out/'preview.jpg',count,tolerance)
    records['preview']=sha(out/'preview.jpg')
    save(out/'index.json',records)
    return records
