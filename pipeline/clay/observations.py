"""Small offline inputs for fitting. The solve and the evaluation get disjoint tiles."""
from dataclasses import dataclass
from pathlib import Path
import json
import cv2
import numpy as np
from banana import sha
from capture_light import landmarks
from multifit import depth_axis, signed

# A separate frontal photograph is available in sparse mode. Reserve the sheet
# front to test it. Reserve both anterior obliques and the underside in dense mode.
DENSE = ('front','left45','left','left135','rear','right135','right','right45','above','below')
HELD = ('left45','right45','below','sheetFront')
ANGLES = dict(zip(DENSE,[(a,0) for a in [0,-45,-90,-135,180,135,90,45]]+[(0,15),(0,-20)]))
ANGLES['sheetFront']=(0,0)


def component(m):
    n,labels,stats,_=cv2.connectedComponentsWithStats(m.astype('uint8'))
    if n<2:
        raise ValueError('Missing foreground')
    return labels==(1+np.argmax(stats[1:,4]))


def field_mask(field):
    # Older captures can have non-black, coloured backgrounds. Take the
    # dominant border colour and close any holes where the normal is axial.
    border=np.vstack([field[0],field[:,0],field[:,-1]]).astype(float)
    background=np.median(border,axis=0)
    deviation=np.max(abs(border-background),axis=1)
    threshold=max(9.,4*np.median(deviation))
    fg=(np.max(abs(field.astype('f')-background),axis=2)>threshold).astype('uint8')
    fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))
    contours,_=cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(fg,dtype=bool)
    return cv2.drawContours(np.zeros_like(fg),[max(contours,key=cv2.contourArea)],-1,1,-1)>0


def rgb(path):
    a=cv2.imread(str(path))
    if a is None:
        raise ValueError('Invalid input '+str(path))
    return cv2.cvtColor(a,cv2.COLOR_BGR2RGB)


def shrink(im):
    return cv2.resize(im,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)


def checked(path,parent,*other_inputs):
    meta=json.loads(path.with_suffix('.json').read_text())
    expected={p.name:sha(p) for p in (parent,*other_inputs)}
    if len(expected)!=1+len(other_inputs) or meta['inputs']!=expected or meta['sha256']!=sha(path):
        raise ValueError('Unexpected conditioning or changed capture '+path.name)
    return meta['sha256']


def dense_inputs(atlas,fields,d,*,guide=None,outline_only=False,reference=None):
    image=atlas/'sheet.jpg'
    if not image.exists():
        image=atlas/'sheet.png'
    inputs=() if guide is None else (guide,)
    if reference is not None and (guide is not None or outline_only):
        raise ValueError('An independent portrait requires a verified unguided colour plate')
    digest=checked(image,d/'front.png' if reference is None else reference,*inputs)
    review=json.loads((atlas/'review.json').read_text())
    if review['sha256']!=digest or len(review['cells'])!=len(DENSE):
        raise ValueError('Sheet review mismatch')
    values={}
    hashes={'sheet':digest}
    if guide is not None:
        hashes['guide']=sha(guide)
    sources=[('rgb',image)]
    if outline_only and guide is not None:
        raise ValueError('Outline study requires an unguided sheet')
    if fields is not None:
        sources.extend([('normal',fields/'normal.png'),('depth',fields/'depth.png')])
    elif not outline_only:
        raise ValueError('Missing registered fields')
    for key,path in sources:
        if key!='rgb':
            hashes[key]=checked(path,image)
        im=rgb(path)
        if tuple(review['size'])!=im.shape[1::-1]:
            raise ValueError('Sheet dimensions differ')
        for index,(name,meta) in enumerate(zip(DENSE,review['cells']),1):
            if meta['index']!=index or meta['heads']!=1 or (meta['light']['flags'] and not outline_only):
                raise ValueError('Check view '+str(index))
            l,t,r,b=meta['crop']
            tile=im[t:b,l:r]
            if key=='rgb' and name in ('front','left45','right45','above','below'):
                p=np.array(landmarks(tile))
                if len(p)<478 and name=='front':
                    raise ValueError('Missing iris landmarks')
                if len(p)>=478:
                    values[name+'_points']=(p+.5)/4-.5
            reduced=shrink(tile)
            if outline_only and key=='rgb':
                # Preserve the shape and observations only. An unsuitable
                # colour plate must never be recoverable as a skin texture.
                inside=component(reduced.min(2)<220)
                if inside[0].any():
                    raise ValueError('Missing crown '+name)
                reduced=np.broadcast_to((~inside)[:,:,None].astype('uint8')*255,reduced.shape)
            values[name+'_'+key]=reduced
        del tile,im
    return values,hashes


def portrait_inputs(d):
    front=d/'front.png'
    hashes={k:checked(d/(k+'.png'),front) for k in ('depth','normal','mask')}
    landmarks=json.loads((d/'front.points.json').read_text())
    if landmarks['sha256']!=sha(front):
        raise ValueError('Stale frontal landmarks')
    values={'front_points':(np.asarray(landmarks['points'])[:,:2]+.5)/4-.5}
    for key,file in [('rgb','front'),('depth','depth'),('normal','normal'),('mask','mask')]:
        values['front_'+key]=shrink(rgb(d/(file+'.png')))
    return values,hashes


def sparse_inputs(d):
    # The unguided four-view plate came directly from the clean front. Refuse
    # camera guides, retextures and landmarks measured on a fitted mesh.
    values,hashes=portrait_inputs(d)
    hashes['views']=checked(d/'views.png',d/'front.png')
    for name,tile in profile_tiles(d/'views.png'):
        values[name+'_rgb']=cv2.resize(tile,None,fx=640/tile.shape[0],fy=640/tile.shape[0],interpolation=cv2.INTER_AREA)
    return values,hashes


def profile_tiles(path):
    """Split an unguided four-view plate at its white gutters, at native size."""
    im=rgb(path)
    h,w=im.shape[:2]
    density=(im.min(2)<224).sum(0)
    cuts=[0]
    for k in [1,2,3]:
        ix=np.arange(int((k-.15)*w/4),int((k+.15)*w/4))
        gap=ix[density[ix]<=3]
        if len(gap)==0:
            raise ValueError('Ambiguous silhouette separation')
        cuts.append(int(np.median(gap)))
    for name,l,r in zip(('sheetFront','left','rear','right'),cuts,cuts[1:]+[w]):
        yield name,im[:,l:r]


def jaw_confidence(d):
    from beard import study
    return jaw_support(study(d))


def jaw_support(field):
    if not field['report']['active']:
        return 1.,field['report']
    chin=field['zones']['chin']&field['safe']
    # As a fraction of the open sampling region, how much has visible
    # filament support? A few sparse strands should leave the fit alone.
    coverage=np.sum(field['weight'][chin])/max(1,np.count_nonzero(chin))
    return float((1-np.clip(coverage,0,1))**2),field['report']


def pack(d,out,atlas=None,fields=None,*,guide=None,portrait=False,outline_only=False):
    front=checked(d/'front.png',d/'concept.png')
    if json.loads((d/'front.points.json').read_text())['sha256']!=front:
        raise ValueError('Stale frontal landmarks')
    if guide is not None and not atlas:
        raise ValueError('A guide requires a dense turnaround')
    if portrait and (not atlas or guide is not None):
        raise ValueError('Portrait fitting requires a direct, unguided turnaround')
    if outline_only and not portrait:
        raise ValueError('An outline study requires the independent portrait')
    values,hashes=dense_inputs(atlas,fields,d,guide=guide,outline_only=outline_only) if atlas else sparse_inputs(d)
    hashes.update(front=front,landmarks=sha(d/'front.points.json'),recipe=sha(d/'recipe.json'))
    out.mkdir(exist_ok=True,parents=True)
    for held,path in [(False,'fit'),(True,'test')]:
        entries={k:v for k,v in values.items() if (k.split('_')[0] in HELD)==held}
        np.savez(out/(path+'.npz'),**entries)
    confidence,growth=jaw_confidence(d)
    info=dict(inputs=hashes,fit=sha(out/'fit.npz'),test=sha(out/'test.npz'),jawConfidence=confidence,growth=growth,
              recipe=json.loads((d/'recipe.json').read_text()))
    if portrait:
        original,digests=portrait_inputs(d)
        np.savez(out/'portrait.npz',**original)
        info['portrait']=dict(sha256=sha(out/'portrait.npz'),inputs=digests)
        info['outlineOnly']=outline_only
        info['review']=sha(atlas/'review.json')
    (out/'source.json').write_text(json.dumps(info,indent=2)+'\n')


@dataclass
class Panel:
    name:str
    image:np.ndarray
    mask:np.ndarray
    depth:np.ndarray|None=None
    normal:np.ndarray|None=None
    confidence:float=1.

    def __post_init__(self):
        self.h,self.w=self.mask.shape
        self.angles=ANGLES[self.name]
        self.sdf=cv2.GaussianBlur(signed(self.mask.astype('uint8')),(0,0),1.1)
        self.gradient=np.dstack(np.gradient(self.sdf)[::-1])
        y,x=np.where(self.mask)
        self.top=int(y.min())
        self.bottom=int(y.max())
        self.height=self.bottom-self.top
        self.rows=np.where(self.mask.any(1))[0]
        self.lo=self.mask.argmax(1)
        self.hi=self.w-1-self.mask[:,::-1].argmax(1)
        self.cam=None

    def calibrate(self,depth,normal):
        def iou(m):
            return float((m&self.mask).sum()/(m|self.mask).sum())
        nm=field_mask(normal)
        # Some earlier depth captures use dark backgrounds. Reject weak
        # silhouette registration, keeping an independent usable normal field.
        dm=field_mask(depth)
        self.ious=[iou(dm),iou(nm)]
        self.depth=depth_axis(depth) if self.ious[0]>.9 else None
        if self.ious[1]>.9 and np.any(np.ptp(normal[self.mask],axis=0)>1):
            self.normal=cv2.GaussianBlur(normal.astype('f')/127.5-1,(0,0),1)*np.float32([-1,1,1])


def unpack(folder,held=False):
    meta=json.loads((folder/'source.json').read_text())
    part='test' if held else 'fit'
    source=folder/(part+'.npz')
    if sha(source)!=meta[part]:
        raise ValueError('Prepared input changed')
    panels={}
    with np.load(source) as store:
        for key in store.files:
            name=key.split('_',1)[0]
            if name not in ANGLES or (name in HELD)!=held:
                raise ValueError('Mixed fit and evaluation panels')
        p=None if held else store['front_points']
        if not held and (p.shape[0]<478 or p.shape[1:]!=(2,) or not np.isfinite(p).all()):
            raise ValueError('Invalid frontal landmarks')
        for k in store.files:
            if not k.endswith('_rgb'):
                continue
            name=k[:-4]
            im=store[k]
            m=store[name+'_mask'].max(2)>140 if name+'_mask' in store else im.min(2)<220
            obs=Panel(name,im,component(m))
            obs.points=store.get(name+'_points')
            if name+'_depth' in store:
                obs.calibrate(store[name+'_depth'],store[name+'_normal'])
            obs.confidence=meta['jawConfidence']
            if not 0<=obs.confidence<=1:
                raise ValueError('Invalid growth confidence')
            panels[name]=obs
    if not held and not {'front','left','right','rear'}<=panels.keys():
        raise ValueError('Expected front, two profiles and rear')
    return panels,p,meta


def all_views(folder):
    """Explicit final refit, only after the split experiment. Preserve both hashes."""
    fit,points,meta=unpack(folder)
    test,_,other=unpack(folder,held=True)
    if meta!=other or fit.keys() & test.keys() or fit.keys() | test.keys()!=set(DENSE):
        raise ValueError('Expected disjoint parts of one ten-view capture')
    panels=fit | test
    return {k:panels[k] for k in DENSE},points,meta
