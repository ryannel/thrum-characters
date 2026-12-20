"""Measure field registration at the original pixel centres.

Per-tile offsets are diagnostics only. No caller receives a reprojected or
locally adjusted reference. Keeping all attempted matches is important on
pigment without geometric contrast, particularly in the crown and neck.
"""
import cv2
import numpy as np
from PIL import Image
from banana import sha
from base import unit
from clay.observations import component, field_mask, DENSE
from depth.camera import Camera
from depth.rays import View, digest, interior, smooth_image
from multifit import depth_axis
from .capture import plate, read, save


def distribution(a):
    x = np.asarray(a)
    if not x.size:
        return dict(n=0,median=None,p95=None)
    m,p = np.percentile(x,[50,95])
    return dict(n=int(x.size),median=float(m),p95=float(p))


def rim(m,other):
    def boundary(mask):
        paths,_ = cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        if not paths:
            raise ValueError('Missing field contour')
        edge = np.zeros_like(mask,'uint8')
        return cv2.drawContours(edge,[max(paths,key=cv2.contourArea)],-1,1,1)>0
    a,b = boundary(m),boundary(other)
    def distances(edge,test):
        d = cv2.distanceTransform((~edge).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        return d[test]
    one,two = distances(b,a),distances(a,b)
    return dict(iou=float((m&other).sum()/(m|other).sum()),omitted=int((m&~other).sum()),
                added=int((~m&other).sum()),pixels=distribution(np.r_[one,two]),
                toField=distribution(one),toColour=distribution(two))


def contrast(image):
    """Polarity-independent edge energy with the same filters on each modality."""
    gray = image.astype('f')
    a = cv2.GaussianBlur(gray,(0,0),1.)
    b = cv2.GaussianBlur(a,(0,0),4.)
    energy = np.abs(a-b)
    if energy.ndim==3:
        energy = np.sqrt(np.einsum('ijk,ijk->ij',energy,energy))
    return np.log1p(energy)


def correspond(a,b,mask,pitch):
    """Grid of interior templates. Require a matching reverse displacement.

    Keep a count of the rejected and ambiguous templates. A featureless
    patch is unmeasured, never a successful zero-displacement match.
    """
    half = max(10,round(.16*pitch))
    radius = max(4,round(.06*pitch))
    pad = half+radius
    h,w = mask.shape
    rows = []
    skipped = 0

    def locate(im,other,x,y):
        window = im[y-half:y+half,x-half:x+half]
        search = other[y-pad:y+pad,x-pad:x+pad]
        if min(window.std(),search.std())<1.e-6:
            return 0.,0.,0,0
        scores = cv2.matchTemplate(search,window,cv2.TM_CCOEFF_NORMED)
        _,peak,_,(u,v) = cv2.minMaxLoc(scores)
        zero = float(scores[radius,radius])
        return zero,float(peak),u-radius,v-radius

    border = pad+radius
    for y in range(border,h-border,half):
        for x in range(border,w-border,half):
            window = mask[y-border:y+border,x-border:x+border]
            if not mask[y,x] or window.mean()<.98:
                if mask[y,x]:
                    skipped += 1
                continue
            zero,peak,dx,dy = locate(a,b,x,y)
            _,back,i,j = locate(b,a,x+dx,y+dy)
            cycle = float(np.hypot(i+dx,j+dy))
            usable = min(peak,back)>=.25 and cycle<=2 and max(abs(dx),abs(dy))<radius
            rows.append([x,y,dx,dy,round(zero,5),round(peak,5),round(back,5),round(cycle,4),usable])
    result = dict(box=2*half,radius=radius,skippedAtEdge=skipped,
                  columns=['x','y','dx','dy','score0','peak','reverse','cyclePx','resolved'],tiles=rows)
    for k,set_ in [('all',rows),('resolved',[r for r in rows if r[-1]])]:
        d = np.asarray([np.hypot(r[2],r[3]) for r in set_])
        result[k] = dict(**distribution(d),within1=int(np.sum(d<=1)),within2=int(np.sum(d<=2)),
                         within4=int(np.sum(d<=4)))
    result.update(unresolved=len(rows)-result['resolved']['n'])
    return result


def map_support(im):
    """Actual field values as well as an outer contour. Keep interior holes."""
    border = np.vstack([im[0],im[:,0],im[:,-1]]).astype('f')
    background = np.median(border,axis=0)
    threshold = max(9.,4*np.median(np.max(abs(border-background),axis=1)))
    foreground = np.max(abs(im.astype('f')-background),axis=2)>threshold
    return field_mask(im)&foreground


def tilt(z,valid,normal,scale,radius):
    """Angle to the normal implied by the depth slopes at the same pixels."""
    sigma = scale*radius
    low = smooth_image(z,valid,sigma)
    y,x = np.gradient(low)
    nx = unit(np.dstack((-x*scale,y*scale,np.ones_like(x))))
    n = cv2.GaussianBlur(normal,(0,0),sigma)
    inside = interior(valid,int(np.ceil(3*sigma)))
    dot = np.einsum('ij,ij->i',nx[inside],unit(n[inside]))
    return dict(radiusMm=radius,degrees=distribution(np.degrees(np.arccos(np.clip(dot,-1,1)))))


def registered(rgb,depth,normal,record,span,*,mask=None):
    if rgb.shape!=depth.shape or rgb.shape!=normal.shape:
        raise ValueError('Different fields of view')
    c = component(rgb.min(2)<220) if mask is None else component(mask)
    d = map_support(depth)
    n = map_support(normal)
    # A one-pixel antialias band. Separate counts for field omissions,
    # including holes, so that a field cannot earn credit for omitting them.
    domain = interior(c)
    valid = domain&interior(d)
    norm_ok = domain&interior(n)
    both = valid&norm_ok
    if not both.any():
        raise ValueError('No common field support')
    cam = Camera(**record['camera']).resample(4.)
    pitch = span*cam.scale
    edges = [contrast(image) for image in (rgb,depth,normal)]
    pairs = {key:correspond(edges[i],edges[j],both,pitch) for key,i,j in
             [('colourDepth',0,1),('colourNormal',0,2),('depthNormal',1,2)]}
    del edges
    axis = depth_axis(depth)
    fit = record['calibration']
    z = (axis*fit['scale']+fit['bias']).astype('f')
    normal = (normal.astype('f')/127.5-1)*np.float32([-1,1,1])*np.float32(record['normalSigns'])
    slope = [tilt(z,both,normal,cam.scale,radius) for radius in (.4,1.6)]
    report = dict(size=list(rgb.shape[1::-1]),camera=cam.record(),spanPixels=pitch,
                  rim=dict(depth=rim(c,d),normal=rim(c,n)),interior=pairs,slope=slope,
                  normalLength=distribution(np.linalg.norm(normal[norm_ok],axis=1)),
                  total=int(c.size),background=int((~c).sum()),boundary=int((c&~domain).sum()),
                  foreground=int(c.sum()),interiorPixels=int(domain.sum()),
                  depthUnavailable=int((domain&~valid).sum()),normalUnavailable=int((domain&~norm_ok).sum()),
                  depthValid=int(valid.sum()),normalValid=int(norm_ok.sum()),common=int(both.sum()),
                  source=digest(domain),mask=digest(valid),normalMask=digest(norm_ok),reference=digest(z))
    return report,dict(z=z,valid=valid,domain=domain,normalValid=norm_ok)


def audit(atlas,depth_path,normal_path,calibration,dest,*,portrait=None,packed=None):
    """Read each large image once. Cache only numeric maps, never colour pixels."""
    reg = read(calibration/'cameras.json')
    inputs = reg['inputs']
    review = atlas/'review.json'
    files = dict(sheet=plate(atlas),depth=depth_path,normal=normal_path)
    if (any(sha(p)!=inputs[k] for k,p in files.items()) or sha(review)!=reg['review']):
        raise ValueError('Different source of raw reference pixels')
    dest.mkdir(exist_ok=True,parents=True)
    records = dict(calibration=sha(calibration/'cameras.json'),inputs=inputs,views={})

    def add(key,images,mask=None):
        row,arrays = registered(*images,reg['views'][key],reg['span'],mask=mask)
        # Preserve native normals for the last refinement and GLB comparison.
        # The approved diffuse pixels are not part of this archive.
        arrays['normal'] = images[2]
        row['normal'] = digest(images[2])
        row['normalSigns'] = reg['views'][key]['normalSigns']
        name = dest/(key+'.npz')
        np.savez(name,**arrays)
        row['pack'] = sha(name)
        records['views'][key] = row
        q = row['interior']['colourDepth']['resolved']
        print(key,row['depthValid'],round(row['rim']['depth']['iou'],5),
              'rim px',row['rim']['depth']['pixels']['p95'],'internal px',q['median'],
              'matched',q['n'],'slope',round(row['slope'][0]['degrees']['median'],2),flush=True)

    from contextlib import ExitStack
    with ExitStack() as stack:
        pics = [stack.enter_context(Image.open(path)) for path in files.values()]
        for key,cell in zip(DENSE,read(review)['cells'],strict=True):
            target = 'atlasFront' if key=='front' and portrait else key
            add(target,[np.asarray(im.crop(cell['crop']).convert('RGB')) for im in pics])
    if portrait is not None:
        from clay.observations import rgb
        if not packed or sha(packed/'source.json')!=reg['pack']:
            raise ValueError('Missing provenance of the portrait measurements')
        source = read(packed/'source.json')
        if (sha(portrait/'front.png')!=inputs['front'] or any(sha(portrait/(k+'.png'))!=v
                for k,v in source['portrait']['inputs'].items())):
            raise ValueError('Changed portrait')
        add('front',[rgb(portrait/(k+'.png')) for k in ('front','depth','normal')],
            rgb(portrait/'mask.png').max(2)>140)
    save(dest/'registration.json',records)
    return records


def packed_support(dest,key,shape,records=None):
    """Keep only complete 4x4 blocks with all measured samples in both maps."""
    row = (records or read(dest/'registration.json'))['views'][key]
    file = dest/(key+'.npz')
    if sha(file)!=row['pack']:
        raise ValueError('Different native support')
    with np.load(file,allow_pickle=False) as rec:
        common = rec['valid']&rec['normalValid']
    h,w = shape
    if abs(common.shape[0]-4*h)>2 or abs(common.shape[1]-4*w)>2:
        raise ValueError('Different packed and native dimensions')
    pad = np.zeros((4*h,4*w),bool)
    pad[:common.shape[0],:common.shape[1]] = common[:4*h,:4*w]
    return pad.reshape(h,4,w,4).all((1,3))


def measurement(dest,key,records=None,*,normals=False):
    """Load immutable native data. Does not read the mesh or any candidate statistic."""
    if records is None:
        records = read(dest/'registration.json')
    row = records['views'][key]
    path = dest/(key+'.npz')
    if sha(path)!=row['pack']:
        raise ValueError('Different reference pack')
    with np.load(path,allow_pickle=False) as rec:
        z,m = rec['z'],rec['valid']
        if digest(m)!=row['mask'] or digest(z)!=row['reference']:
            raise ValueError('Different reference rays')
        normal = None
        if normals:
            normal = rec['normal']
            if digest(normal)!=row['normal'] or digest(rec['normalValid'])!=row['normalMask']:
                raise ValueError('Different native normals')
            signs = np.float32(row['normalSigns'])*np.float32([-1.,1.,1.])
            normal = unit((normal.astype('f')/127.5-1)*signs)
            normal[~rec['normalValid']] = 0.
        return View(key,Camera(**row['camera']),z,m,normal)
