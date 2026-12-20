"""Shadow screening for generated skin colour, independent of subject and recipe.

Measure paired skin regions in linear exposure stops. The landmarks locate
patches, never skin tone. A coherent side bias over multiple regions and a
local cast shadow on a nose wall are separate tests. A small isolated dark
mark, eye socket or beard shadow is not enough to fail this test.
"""
import numpy as np

# Even diffuse fill should stay within a third stop across broad paired
# areas. Allow a half stop along the more curved nasal sidewalls and require
# consistent evidence at multiple heights. All ratios are exposure ratios.
BROAD_EV=1/3
BRIDGE_EV=.5
HEIGHT_EV=.75

# Anatomically paired MediaPipe landmarks, and sampling radii in eye spans.
# Average landmarks within each tuple before sampling.
REGIONS={
    'forehead':((108,67),(337,297),.135,.084),
    'temple':((103,54),(332,284),.082,.065),
    'cheek':((101,117),(330,346),.092,.070),
}
BRIDGE=((188,412,6),(174,399,197),(47,277,195),(209,429,5))
# Descend along the *outside* of each wing. The apertures between the
# tip and these sites are genuinely dark, even under diffuse light.
WINGS=((49,279),(129,358),(64,294),(98,327))
LUMA=np.float32([.2126,.7152,.0722])


def linear(rgb):
    x=np.asarray(rgb,dtype=np.float32)/255
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)


def coherent(a,b):
    # A shadow changes all channels together. A local change of skin colour
    # should not read as a shadow merely because its green channel darkens.
    shift=np.log2((a+.0001)/(b+.0001))
    sign=np.sign(shift[-1])
    return float(sign*max(0.,min(abs(shift[-1]),np.min(shift[:3]*sign)*1.5)))


def paired(rgb,points):
    """Frontal skin study. Invalid or turned faces are reported separately."""
    p=np.asarray(points,dtype=float)
    if p.ndim!=2 or len(p)<468 or p.shape[1]<2 or not np.isfinite(p).all():
        raise ValueError('Missing face landmarks for exposure check')
    p=p[:,:2]
    eyes=np.array([p[[33,133]].mean(0),p[[263,362]].mean(0)])
    mid=eyes.mean(0)
    x=eyes[1]-eyes[0]
    y=np.array([-x[1],x[0]])
    span=np.linalg.norm(x)
    if span<32 or abs((p[1]-mid)@x)>span**2*.16:
        raise ValueError('Expected a frontal face for exposure check')
    # Aggregate small ellipses with a median. No skin-colour range is
    # selected, so the measure works on dark and light complexions alike.
    v,u=np.mgrid[-1:1:17j,-1:1:21j]
    keep=u*u+v*v<=1
    def patch(center,rx,ry):
        pos=np.rint(center+u[keep,None]*rx*x+v[keep,None]*ry*y).astype(int)
        x0,y0=pos.T
        if min(x0.min(),y0.min())<0 or x0.max()>=rgb.shape[1] or y0.max()>=rgb.shape[0]:
            raise ValueError('Cropped face in exposure check')
        c=linear(rgb[y0,x0,:3])
        return np.r_[np.median(c,axis=0),np.median(c@LUMA)]
    areas={}
    for name,(a,b,rx,ry) in REGIONS.items():
        areas[name]=[patch(p[list(ids)].mean(0),rx,ry) for ids in (a,b)]
    ev={k:coherent(right,left) for k,(left,right) in areas.items()}
    height=[coherent(top,cheek) for top,cheek in zip(areas['forehead'],areas['cheek'])]
    walls=[]
    for a,b,center in BRIDGE:
        # Keep the samples well clear of the eyes and the nostril holes.
        # A corresponding patch on the local cheek supplies a second
        # limit so one bright highlight cannot imitate a dark side wall.
        center=p[center]
        side=[patch(center+.78*(p[i]-center),.041,.033) for i in (a,b)]
        walls.append([max(0.,min(coherent(side[1-i],value),
                    coherent(areas['cheek'][i],value))) for i,value in enumerate(side)])
    # Require concordance from 2/3 paired patches or 3/4 nasal strips.
    broad=float(np.median(list(ev.values())))
    bridge=np.sort(walls,axis=0)[1]
    wings=[]
    for pair in WINGS:
        skin=[patch(p[k],.034,.034) for k in pair]
        # A local crease is expected bilaterally. Only a consistent
        # deficit against BOTH nearby cheek and opposite wing is suspect.
        around=[patch(p[k]+s*.15*x,.043,.039) for s,k in zip((-1,1),pair)]
        wings.append([max(0.,min(coherent(skin[1-i],value),coherent(around[i],value)))
                      for i,value in enumerate(skin)])
    wing=np.sort(wings,axis=0)[1]
    flags=[]
    if abs(broad)>BROAD_EV:flags.append('uneven side lighting')
    if min(height)>HEIGHT_EV or max(height)<-HEIGHT_EV:flags.append('uneven vertical lighting')
    if max(bridge)>BRIDGE_EV:flags.append('nasal side shadow')
    if max(wing)>BRIDGE_EV:flags.append('nasal wing shadow')
    return dict(test='paired skin',flags=flags,sideEV=round(broad,4),
                regionsEV={k:round(v,4) for k,v in ev.items()},
                verticalEV=np.round(height,4).tolist(),nasalEV=np.round(bridge,4).tolist(),
                stripsEV=np.round(walls,4).tolist(),wingEV=np.round(wing,4).tolist(),
                wingStripsEV=np.round(wings,4).tolist())

# Only source colour plates go through the lighting policy. A depth map,
# mask or a chosen concept must never be treated as an albedo observation.
def role(relative):
    from pathlib import Path
    from capture_set import FRONT,CAMERAS,STILLS
    p=Path(relative)
    if p.suffix!='.png':return None
    part=p.parent.as_posix()
    if part=='.':
        if p.stem in ('front','closed','stretch','compress'):return 'face'
        if p.stem=='views':return 'turnaround'
        if p.stem=='mouth-study':return 'detail'
    elif part=='scan':
        if p.stem=='face':return 'face'
        if p.stem in CAMERAS:return 'angle'
        if p.stem in ('ears','directUV','crown'):return 'detail'
    elif part=='performance':
        if p.stem in FRONT:return 'face'
        if p.stem in ('speech0','speech1'):return 'speech'
        if p.stem in STILLS:return 'angle'
        if p.stem in ('eye-detail','lip-detail','arches'):return 'detail'
    return None


SKIN="""Return only intrinsic diffuse colour for this material pass. Reconstruct the
pigment under every shadow in the inputs. Ignore all light direction, shading
and reflections in the guides. No baked ambient occlusion, cast or contact
shadows, gradient from a key light, hot spots, rim light or vignette. Imagine
the entire skin surface self-lit with identical white illumination from every
direction. Equal exposure across both cheeks, temples and forehead. Remove
the stripe of shadow beside the nose, dark bands under brows and along the
jaw, and lighting in the folds of both ears and the nostril rims. Keep actual
openings, pigment variation, freckles, facial hair, eyebrows and fine texture.
Do not paint creases or a bright outline to indicate depth. Preserve all
requested poses, anatomy, framing, panel arrangement and background."""
DETAIL="""Output intrinsic diffuse material colour with all illumination removed.
Reconstruct local pigment beneath every shadow in the source. No directional
light, cast or contact shadows, baked ambient occlusion, dark crease outlines,
glare or highlights. Preserve anatomical openings, natural colour variation,
fine surface detail and the exact coordinates and framing of the requested map."""
RETRY="""The last result failed the even-light check. Reconstruct a fresh unlit
albedo from the original references. Discard their light and shade completely.
Remove the lighting artefact in these regions while retaining their pigment. Affected areas include """


def prompt_for(prompt,kind,issues=()):
    if not kind:return prompt
    extra=DETAIL if kind=='detail' else SKIN
    if issues:extra+='\n'+RETRY+', '.join(sorted(set(issues)))+'.'
    return prompt.rstrip()+'\n\n'+extra


def checkable(kind):
    return kind in ('face','speech','turnaround','angle')


def exposed_scalp(rgb):
    """Conservative off-axis cue on the bare upper head only.

    Use the white background and the span of each row. Reject a large
    continuous exposure roll across exposed skin. Avoid aligning either eye
    or ear across a profile. No assurance is possible for hidden regions.
    """
    import cv2
    from PIL import Image
    image=Image.fromarray(rgb)
    image.thumbnail((480,480),Image.Resampling.BOX)
    a=np.asarray(image)
    # The guide is white. Retain the largest contiguous foreground so
    # a neighbouring view in a slightly off-centre sheet cannot set scale.
    _,labels,stats,_=cv2.connectedComponentsWithStats((a.min(2)<236).astype('uint8'),connectivity=8)
    record=dict(test='upper scalp',flags=[])
    if len(stats)<2:return {**record,'unscored':'no separated silhouette'}
    main=1+int(np.argmax(stats[1:,4]))
    _,y,_,height,area=stats[main]
    if height<64 or area<.10*labels.size:return {**record,'unscored':'small silhouette'}
    rows=[]
    for f in (.115,.16,.205,.25):
        samples=[]
        for j in range(int(y+(f-.012)*height),int(y+(f+.012)*height)+1):
            ids=np.flatnonzero(labels[j]==main)
            if len(ids)<.32*a.shape[1]:continue
            u=(ids-ids[0])/(ids[-1]-ids[0])
            patches=[a[j,ids[(u>lo)&(u<lo+.18)]] for lo in (.13,.69)]
            if min(map(len,patches))>=4:samples.append(patches)
        if samples:
            v=[]
            for i in range(2):
                block=linear(np.concatenate([pair[i] for pair in samples]))
                v.append(np.r_[np.median(block,axis=0),np.median(block@LUMA)])
            rows.append(coherent(v[1],v[0]))
    if len(rows)<3:return {**record,'unscored':'insufficient patch support'}
    record['bandsEV']=np.round(rows,4).tolist()
    # Scalp follicles and the foreshortened side can produce real
    # differences. Require a stronger bias than in the frontal check.
    if max(sum(s*d>HEIGHT_EV for d in rows) for s in (-1,1))>=3:
        record['flags'].append('uneven scalp lighting')
    return record


def inspect(image,kind,detect=None):
    """Score a complete response before it becomes a resumable input."""
    if not checkable(kind):raise ValueError('Expected a head colour capture')
    roles={'face':['face'],'speech':['face']*3,'turnaround':['face']+['angle']*3,'angle':['angle']}[kind]
    cells=[]
    rgb=np.asarray(image.convert('RGB'))
    for i,view in enumerate(roles):
        w=image.width
        crop=rgb[:,round(i*w/len(roles)):round((i+1)*w/len(roles))]
        if view=='face':
            points=detect(crop)
            try:result=paired(crop,points)
            except ValueError as exc:
                result=dict(test='paired skin',flags=[str(exc)])
        else:
            result=exposed_scalp(crop)
            if 'unscored' in result:result['flags'].append(result['unscored'])
        cells.append(result)
    return dict(kind=kind,version=1,cells=cells,flags=sorted({flag for c in cells for flag in c['flags']}))


def landmarks(rgb):
    # This stage operates on the response in memory. Running the normal
    # cached landmark writer here would publish derived files too early.
    import mediapipe as mp
    from landmarks import detector_model
    vision=mp.tasks.vision
    opts=vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(detector_model())),num_faces=1)
    with vision.FaceLandmarker.create_from_options(opts) as detector:
        img=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb))
        result=detector.detect(img)
        if not result.face_landmarks:return []
        return [(p.x*img.width,p.y*img.height) for p in result.face_landmarks[0]]
