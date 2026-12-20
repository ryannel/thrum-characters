"""Reproject the verified unlit ten-view atlas onto the *moving* head.

The raw maps are never changed. Occlusion, feature protection and exposure
are determined in posed camera space. The bake adds no renderer shadows.
"""
import json
import shutil
from time import monotonic

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator
from base import unit, ramp, triangles, normals
from bake import pad
from banana import sha
from orbital import RINGS
from raster import raster, sample, interp
from . import assemble
from .observations import all_views, DENSE, Panel, checked, component, profile_tiles, rgb, shrink
from .project import Camera, calibrate


def patch_eyes(rgb, points):
    """Prevent photographic iris colour on moving lids. Fill inward only."""
    for upper,lower,_ in RINGS:
        poly=np.rint((points[upper+lower[-2:0:-1]]+.5)*4-.5).astype('int32')
        a,b=np.maximum(0,poly.min(0)-15)
        c,d=poly.max(0)+16
        tile=rgb[b:d,a:c]
        mask=cv2.fillPoly(np.zeros(tile.shape[:2],'uint8'),[poly-[a,b]],1)
        mask=cv2.dilate(mask,np.ones((7,7),'uint8'))
        tile[:]=pad(tile,mask==0)


def correspondence(front, points, span, mouth_offset=(0.,0.),ref_roll=0.):
    """Smooth 2D landmark registration of expression rest to sheet rest.
    Restrict movement to central features and decay to zero on the scalp."""
    p=np.asarray(points)
    if p.shape!=(478,2):
        raise ValueError('Expected the original neutral landmarks')
    from .frame import leveled
    p=leveled(p,ref_roll)
    px=(p[473,0]-p[468,0])/span
    places=(p-p[[468,473]].mean(0))*front.cam.scale/px
    if getattr(front.cam,'roll',0.):
        places=(places*[1,-1]@front.cam.R[:2,:2].T)*[1,-1]
        mouth_offset=np.asarray(mouth_offset)@front.cam.R[:2,:2].T
    places+=[front.cam.x,front.cam.y]
    lip=[61,291,0,17,13,14,78,308,37,267,84,314]
    places[lip]+=np.asarray(mouth_offset)*[front.cam.scale,-front.cam.scale]
    ids=[1,4,6,168,2,98,327,197]+lip
    for up,lo,i in RINGS:
        ids.extend(up[::2]+lo[1::2]+[i])
    ids=np.unique(ids)
    move=front.points[ids]-places[ids]
    # A jaw disparity can come from facial hair or a change of expression.
    # Transfer only stable anatomy and use the exact camera on the margins.
    scale=front.cam.scale*span
    move/=np.maximum(1,np.linalg.norm(move,axis=1,keepdims=True)/(.10*scale))
    interp2=RBFInterpolator(places[ids],move,smoothing=(.05*scale)**2)
    y,x=np.mgrid[0:front.h:3,0:front.w:3]
    field=interp2(np.c_[x.ravel(),y.ravel()])
    dx,dy=(np.c_[x.ravel(),y.ravel()]-[front.cam.x,front.cam.y]).T/scale
    gate=ramp(.97,.63,abs(dx))*ramp(-.63,-.25,dy)*ramp(1.63,1.14,dy)
    warp=(field*gate[:,None]).reshape(*x.shape,2)
    return warp.astype('f')


def prepare_panel(o,colour,parts,origin,points,span,mouth_offset,high=None,signs=None,ref_roll=0.):
    if not np.array_equal(shrink(colour),o.image):
        raise ValueError('Image changed after calibration')
    if o.name=='front':
        patch_eyes(colour,o.points)
        if not getattr(o,'metric',False):
            o.warp=correspondence(o,points,span,mouth_offset,ref_roll)
    o.rgb=colour
    o.rot=o.cam.R.astype('f')
    o.buffer=np.maximum.reduce([raster(o.cam.project((m.v-origin)*100),triangles(m.f),o.w,o.h)[2]
                                for m in parts])
    o.high=None
    if o.normal is not None and signs is not None and high is not None:
        o.signs=np.float32(signs)
        o.sign=o.signs*np.float32([-1,1,1])
        o.high=high


def sources(atlas,panels,report,parts,origin,points,span,mouth_offset=(0.,0.),*,fields=None):
    if report.get('reference',{}).get('outlineOnly'):
        raise ValueError('Geometry study cannot supply skin colour')
    info=json.loads((atlas/'review.json').read_text())
    path=next(p for p in (atlas/'sheet.jpg',atlas/'sheet.png') if p.is_file())
    if sha(path)!=report['inputs']['sheet'] or info['sha256']!=sha(path):
        raise ValueError('Unregistered colour sheet')
    normal_path=(fields or atlas)/'normal.png'
    if sha(normal_path)!=report['inputs']['normal']:
        raise ValueError('Different normal sheet')
    with Image.open(path) as image, Image.open(normal_path) as field:
        for key,row in zip(DENSE,info['cells'],strict=True):
            if row['light']['flags']:
                raise ValueError('Lighting review failed for '+key)
            o=panels[key]
            e=report['evidence'][key]
            calibration=report.get('reference',{}).get('vault',{}).get('calibration')
            o.cam=Camera(*e['camera'],vault=calibration)
            if list(o.image.shape[1::-1])!=e['resolution']:
                raise ValueError('Camera resolution differs')
            prepare_panel(o,np.array(image.crop(row['crop']).convert('RGB')),parts,origin,points,
                          span,mouth_offset,np.asarray(field.crop(row['crop']).convert('RGB')),e['normalSigns'],
                          report.get('reference',{}).get('frames',{}).get('reference',{}).get('rollDeg',0.))


def portrait_colours(source,folder,meta,report,parts,origin,points,span,mouth_offset):
    """Private preview from separate, direct photographs. Never open the failed atlas.

    The profile photos have their own cameras. The fitted geometry stays frozen.
    """
    from .camera_fit import original
    ref=report['reference']
    if not ref['outlineOnly'] or ref['fit']!=meta['portrait']['sha256']:
        raise ValueError('Missing independent portrait fit')
    front=source/'front.png'
    hashes={'front':checked(front,source/'concept.png'),
            'views':checked(source/'views.png',front),'normal':checked(source/'normal.png',front)}
    if (hashes['front']!=ref['inputs']['front'] or hashes['normal']!=ref['inputs']['normal']
            or report['inputs']['sheet'] in hashes.values()):
        raise ValueError('Unverified alternative colour input')
    o=original(folder,meta)
    e=ref['evidence']['front']
    o.cam=Camera(*e['camera'])
    prepare_panel(o,rgb(front),parts,origin,points,span,mouth_offset,rgb(source/'normal.png'),e['normalSigns'],o.cam.roll)
    panels={'front':o}
    for key,tile in profile_tiles(source/'views.png'):
        if key=='sheetFront':
            continue
        image=shrink(tile)
        side=Panel(key,image,component(image.min(2)<220))
        side.points=None
        side.cam=calibrate(side,(parts[0].v-origin)*100,triangles(parts[0].f))
        prepare_panel(side,tile,parts,origin,points,span,mouth_offset)
        panels[key]=side
    return panels,dict(mode='independent photographs',hashes=hashes,lightingValidated=False,
                       cameras={k:vars(o.cam) for k,o in panels.items()})


def projection(o, p, n, span, *, detail_only=False):
    """View interpolation weights on visible surfaces. Do not mix eyes or mouths."""
    cam=o.cam
    incidence=n@o.rot[2]
    if getattr(o,'metric',False):
        uvz=cam.project(p)
        xy=np.ascontiguousarray(uvz[:,:2],dtype='f')
    else:
        uvz=(cam.captured(p)+np.float32([0,0,80]))@o.rot.T
        xy=uvz[:,:2]*np.float32([cam.scale,-cam.scale])+np.float32([cam.x,cam.y])
    z=sample(o.buffer,xy)
    delta=z-uvz[:,2]
    x,y,f=p.T/span
    frontal=ramp(-.84,-.43,f)*ramp(1.03,.69,abs(x))*ramp(1.37,.68,y)*ramp(-1.50,-1.16,y)
    # Apply the same angular falloff to the preference AND to the
    # suppression of other cameras. Otherwise the front image can wrap
    # beneath the chin, even picking up the neck behind the jaw.
    frontal*=ramp(.12,.56,n[:,2])
    # Grazing projection smears the oblique image at an eyelid or a nostril.
    # A single front photo owns the features, the sides share cheeks and ears.
    w=ramp(.12,.58,incidence)*np.maximum(0,incidence)**4
    if o.name=='front':
        w=np.maximum(w,frontal)*(1+3.*frontal)
        if getattr(o,'warp',None) is not None:
            xy+=sample(o.warp,xy/3)*ramp(-.78,-.34,f)[:,None]
    elif not detail_only:
        # A silhouette or a returning lower surface is better observed
        # from the side or below, even directly under the frontal features.
        w*=1-frontal
    # Additional coverage cameras may see some of the face too. Keep
    # their strongly foreshortened eyes, lips and nose out of the blend.
    pole=getattr(o,'pole',None)
    if pole=='above':
        w*=ramp(.42,.91,y)*ramp(.02,.47,n[:,1])
    if pole=='below':
        w*=ramp(-1.04,-1.34,y)*ramp(.08,-.42,n[:,1])
    if hasattr(o,'material_lookup'):
        # Resolve occlusion before finding corresponding pigment. Project
        # through the live rig exactly once, with no change to depth or normals.
        move=sample(o.material_lookup,xy)
        xy+=move[:,:2]
        w*=.02+.98*move[:,2]
    if hasattr(o,'ear_lookup'):
        index=sample(o.ear_lookup,xy)
        xy+=index[:,:2]
        w*=index[:,2]
    # Keep a guard band for the downsampled foreground and bicubic kernel.
    # A white background sample has no colour support to extrapolate.
    w*=ramp(1.75,5.,sample(o.sdf,xy))*ramp(2.4,.42,delta)
    w*=(xy[:,0]>1)&(xy[:,0]<o.w-2)&(xy[:,1]>1)&(xy[:,1]<o.h-2)
    return xy,w


def exposure(panels,part,origin,span):
    """Estimate a small per-camera log gain only on overlapping diffuse patches.
    Pairwise ratios cancel pigmentation. Keep the frontal plate as the gauge."""
    p=np.float32((part.v-origin)*100)
    n=np.float32(normals(part.v,triangles(part.f)))
    values=[]
    for o in panels.values():
        xy,w=projection(o,p,n,span)
        colour=sample(o.rgb,(xy+.5)*4-.5)
        lum=colour@np.float32([.24,.64,.12])
        values.append((lum,w))
    rows=[]; rhs=[]
    for i,(l,w) in enumerate(values):
        for j,(other,u) in enumerate(values[:i]):
            ok=(w>.10)&(u>.10)&(l>40)&(other>40)
            if ok.sum()<16:
                continue
            logdiff=np.log(other[ok]/l[ok])
            a=np.zeros(len(values)); a[i]=1; a[j]=-1
            rows.append(a); rhs.append(np.median(logdiff))
    base=np.eye(len(values)); base[0,0]=100.
    offsets=np.linalg.lstsq(np.vstack([base,*rows]),np.r_[np.zeros(len(values)),rhs],rcond=None)[0]
    return dict(zip(panels,np.exp(np.clip(offsets,-.09,.09)).tolist()))


def samples(panels,p,n,span,gains):
    """Blend the observed radiance only after resolving visibility.
    Preserve the local tangent response, rejecting back-facing normal pixels."""
    paint=np.zeros_like(p)
    slopes=np.zeros_like(p)
    total=np.zeros(len(p),'f')
    votes=np.zeros((len(p),len(panels)),'f')
    for j,(name,o) in enumerate(panels.items()):
        xy,w=projection(o,p,n,span)
        i=np.flatnonzero(w>1.e-4)
        if not len(i):
            continue
        uv=(xy[i]+.5)*4-.5
        col=sample(o.rgb,uv,cv2.INTER_CUBIC).astype('f')
        wt=w[i]*ramp(246,222,col.min(1))
        paint[i]+=col*(wt*gains[name])[:,None]
        votes[i,j]=wt
        total[i]+=wt
        if o.high is None:
            continue
        vec=(sample(o.high,uv).astype('f')/127.5-1)*o.sign
        normal=unit(vec)@o.rot
        if not getattr(o,'metric',False):
            normal=unit(o.cam.pull(p[i],normal))
        nr=n[i]
        similarity=(normal*nr).sum(1)
        weight=ramp(.34,.85,similarity)*ramp(.02,.42,vec[:,2])
        # A low frequency correction follows the measured tangent planes.
        # Full-resolution residuals retain ear folds and skin microstructure.
        low=unit(sample(o.normal,xy[i]))*o.signs@o.rot
        if not getattr(o,'metric',False):
            low=unit(o.cam.pull(p[i],low))
        diff=.46*np.clip(normal-nr,-.48,.48)+.58*np.clip(normal-low,-.21,.21)
        slopes[i]+=diff*(weight*wt)[:,None]
    inv=1/np.maximum(total,1.e-7)
    return paint*inv[:,None],unit(n+slopes*inv[:,None]),total,votes.T@inv


def extend_colour(rgb,weight):
    """Normalised pull-push interpolation for missing colour.

    Every coarser scale pools radiance times confidence and confidence
    independently. A cropped neck can therefore inherit a broad average
    from adjacent skin without magnifying one bright pixel into a ray.
    Keep the confidence map separate so reconstruction never counts as
    observation. A fully supported pixel is unchanged.
    """
    a=ramp(.003,.10,weight).astype('f')
    if not a.any():
        raise ValueError('No reliable samples for colour continuation')
    if a.min()==1:
        return rgb.copy()
    def expand(num,den):
        h,w=den.shape
        if min(h,w)<=2:
            return np.broadcast_to(num.sum((0,1))/den.sum(),num.shape).copy()
        coarse=expand(cv2.pyrDown(num),cv2.pyrDown(den))
        value=cv2.pyrUp(coarse,dstsize=(w,h))
        # Normalise observed colour where confidence is nonzero. A smooth
        # blend avoids seams where we change reconstruction bandwidth.
        mix=ramp(0,1,den)
        return value*(1-mix[:,:,None])+num*(mix/np.maximum(den,1.e-12))[:,:,None]
    return np.clip(np.rint(expand(rgb*a[:,:,None],a)),0,255).astype('uint8')


def bake_surface(mesh,panels,origin,span,gains,maps,size,*,portrait=None):
    pos,uv,n,t,hand,f,_=mesh.frame()
    pos=np.float32((pos-origin)*100.)
    n,t,hand=[np.asarray(a,'f') for a in (n,t,hand)]
    q,bar,_=raster(np.c_[uv*[size,-size]+[-.5,size-.5],np.ones(len(uv))],f,size)
    valid=q>=0
    paint=np.zeros((size,size,3),'uint8')
    normal=np.zeros_like(paint)
    rough=np.zeros((size,size),'uint8')
    confidence=np.zeros((size,size),'f')
    if portrait is not None:
        from . import pigment
        micro=np.zeros_like(confidence)
    tallies=np.zeros(len(panels))
    for start in range(0,size,32):
        band=slice(start,start+32)
        mask=valid[band]
        if not np.any(mask):
            continue
        hit=q[band][mask]
        b=bar[band][mask]
        p=interp(pos,f,hit,b)
        face=unit(interp(n,f,hit,b))
        tangent=unit(interp(t,f,hit,b))
        bitan=np.cross(face,tangent)*hand[f[hit,0],None]
        diffuse,direction,weight,votes=samples(panels,p,face,span,gains)
        if portrait is not None:
            micro[band][mask]=pigment.detail(portrait,p,face,span)
        tallies+=votes
        confidence[band][mask]=weight
        paint[band][mask]=np.clip(diffuse,0,255)
        # The glTF writer flips V and the tangent frame handedness.
        tangent_space=unit(np.stack([(direction*a).sum(1) for a in (tangent,-bitan,face)],1))
        normal[band][mask]=np.clip(tangent_space*127.5+128,0,255)
        x,y,z=p.T/span
        cheek=np.exp(-((abs(x)-.46)/.51)**2-((y+.38)/.32)**2)
        nose=np.exp(-(x/.22)**2-((y+.44)/.28)**2)
        forehead=np.exp(-((y-.7)/.40)**2-(x/.77)**4)
        warmth=ramp(1.13,1.58,diffuse[:,0]/np.maximum(diffuse[:,1],1))
        lip=warmth*ramp(.49,.26,abs(x))*ramp(.29,.12,abs(y+1.04))
        oil=(.095*cheek+.11*nose+.10*forehead+.115*lip)*ramp(-.67,-.27,z)
        rough[band][mask]=np.clip((.6-oil)*255,89,186)
    seen=confidence>.003
    if not seen.any():
        raise ValueError('No valid camera coverage')
    # Unknown texels in occluded cavities must not become white borders
    # or inherited, highly directional normals.
    paint=extend_colour(paint,confidence)
    observed=ramp(.003,.10,confidence)
    neutral=np.float32([128,128,255])
    normal=np.uint8(np.rint(neutral+(normal-neutral)*observed[:,:,None]))
    extras={}
    if portrait is not None:
        extras['passages']=pigment.passages(paint,normal,micro)
        extras['earReturn']=pigment.temporal_return(paint,normal)
        extras['portraitBand']=pigment.enhance(paint,micro,confidence)
    normal=pad(normal,valid)
    rough=np.uint8(153+(rough.astype('f')-153)*observed)
    rough=pad(rough,valid)
    # Use the local high-frequency luminance only to modulate microtexture.
    # Geometry and wrinkle maps supply broad relief and dynamic shadows.
    y=cv2.cvtColor(paint,cv2.COLOR_RGB2GRAY).astype('f')
    fine=y-cv2.GaussianBlur(y,(0,0),size/1536.)
    gain=(.0036*size/3072.)*ramp(.03,.4,confidence)
    if portrait is not None:
        gain+=.006*(size/3072.)*ramp(.05,.46,confidence)
    for axis in (0,1):
        slope=cv2.Sobel(fine,cv2.CV_32F,int(axis==0),int(axis==1),ksize=3)/8
        normal[:,:,axis]=np.clip(normal[:,:,axis]-127.5*gain*np.clip(slope,-9,9),0,255)
    # Relative contrast, measured against this subject's own local skin,
    # keeps coarse eyebrow pigment from reflecting the full skin highlight.
    # Uniformly dark skin has zero contrast and retains the original response.
    local=cv2.resize(y,(96,96),interpolation=cv2.INTER_AREA)
    reference=cv2.dilate(local,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    deficit=1.-local/np.maximum(reference,1.)
    matte=cv2.resize(ramp(.26,.65,deficit),(size,size),interpolation=cv2.INTER_LINEAR)
    rough=np.clip(rough-.55*np.clip(fine,-12,12)+65.*matte,84,225).astype('uint8')
    orm=np.empty_like(paint)
    orm[:,:,0]=255; orm[:,:,1]=rough; orm[:,:,2]=0
    prefix='' if mesh.name=='Face' else 'neck-'
    for file,data in [('base',paint),('normal',normal)]:
        Image.fromarray(data).save(maps/(prefix+file+'.jpg'),quality=98,subsampling=0)
    m=min(1536,size)
    Image.fromarray(orm).resize((m,m),Image.Resampling.LANCZOS).save(maps/(prefix+'orm.png'),compress_level=2)
    Image.fromarray(np.uint8(255*np.clip(confidence,0,1))).save(maps/(prefix+'coverage.png'))
    return dict(resolution=size,occupied=int(valid.sum()),directFraction=float(seen.sum()/valid.sum()),
                trustedFraction=float((observed==1).sum()/valid.sum()),
                contributions=dict(zip(panels,(tallies/tallies.sum()).round(5).tolist())),**extras)


def bake(work,sculpt,folder,atlas,size=3072,*,fields=None,colour_reference=None,
         coverage_sheet=None):
    start=monotonic()
    assembly=json.loads((work/'assembly.json').read_text())
    report=json.loads((sculpt/'report.json').read_text())
    panels,_,meta=all_views(folder)
    if bool(meta.get('outlineOnly'))!=bool(report.get('reference',{}).get('outlineOnly')):
        raise ValueError('Different colour permissions')
    if meta.get('outlineOnly') and colour_reference is None:
        raise ValueError('Geometry study cannot supply skin colour')
    if (assembly['sculpt']!=report['sha256'] or report['inputs']!=meta['inputs'] or
            report['fit']!=meta['fit'] or report.get('additionalFit')!=meta['test']):
        raise ValueError('Mismatched geometry or split')
    parts=[m for m in assemble.load_meshes(work,assembly) if m.name in ('Face','Neck')]
    if [m.name for m in parts]!=['Face','Neck']:
        raise ValueError('Missing skin parts')
    origin=np.asarray(assembly['origin'])
    span=report['spanMm']
    d=work/'sources'/atlas.name
    points=np.array(json.loads((d/'front.points.json').read_text())['points'])[:,:2]
    offset=assembly.get('registration',{}).get('translationMm',(0.,0.))
    coverage=None
    if coverage_sheet is not None:
        from .poles import register
        if (colour_reference is None or 'guide' in report['inputs']
                or report.get('cage')!=sha(sculpt/'cage.npz')
                or report.get('reference',{}).get('inputs',{}).get('front')!=sha(colour_reference/'front.png')):
            raise ValueError('Coverage requires the original photograph and a verified camera-only fit')
        with np.load(sculpt/'cage.npz',allow_pickle=False) as data:
            coverage,views=register(coverage_sheet,colour_reference,parts,origin,span,data['body'],
                points,offset,full_ring=bool(meta.get('outlineOnly')),
                ref_roll=report['reference'].get('frames',{}).get('reference',{}).get('rollDeg',0.))
        if views['sheet']==report['inputs']['sheet']:
            raise ValueError('Duplicate or blocked sheet cannot supplement colour')
    if coverage and meta.get('outlineOnly'):
        # A geometry-only capture stays entirely outside the colour bake.
        panels=coverage
        colour=dict(mode='independent ten-view sheet',hashes={},lightingValidated=True)
    elif meta.get('outlineOnly'):
        panels,colour=portrait_colours(colour_reference,folder,meta,report,parts,origin,points,span,offset)
    else:
        sources(atlas,panels,report,parts,origin,points,span,offset,fields=fields)
        colour=dict(mode='ten-view sheet',hashes={'sheet':report['inputs']['sheet']},lightingValidated=True)
        if coverage:
            panels.update(coverage)
    portrait=None
    if coverage:
        from . import ear_colour,pigment
        colour['hashes']['supplement']=views['sheet']
        colour['supplement']=views
        colour['earRegistration']=ear_colour.prepare(panels,parts[0],origin,span)
        portrait=pigment.portrait(colour_reference,folder,meta,report,parts,origin,points,span,offset)
        portrait.flanks=pigment.flanks(panels,span)
        colour['detailOnly']=report['reference']['inputs']['front']
    gains=exposure(panels,parts[0],origin,span)
    maps=d/'maps'
    checks={}
    for part in parts:
        checks[part.name]=bake_surface(part,panels,origin,span,gains,maps,
                                      size if part.name=='Face' else min(size,1536),
                                      portrait=portrait if part.name=='Face' else None)
        print(part.name,checks[part.name],round(monotonic()-start,1),'s',flush=True)
    shutil.copyfile(maps/'base.jpg',maps/'skin.jpg')
    names=['skin.jpg']+[p+f for p in ('','neck-') for f in ('base.jpg','normal.jpg','orm.png')]
    assemble.save(work/'material.json',dict(assembly=sha(work/'assembly.json'),inputs=report['inputs'],
                  colour=colour,exposure=gains,statistics=checks,textures={k:sha(maps/k) for k in names},
                  seconds=monotonic()-start))
