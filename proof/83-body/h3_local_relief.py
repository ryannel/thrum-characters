"""Use the original pixel grid for the silhouette and same-frame normal crops.

The coarse range alone establishes scale. A separately predicted crop does
not supply a second viewpoint, independent identity evidence or scale.
"""
from dataclasses import replace
import numpy as np
import cv2
from PIL import Image

from h3_body import RAW, HERE, read
from h3_colour import detail_boxes
from h3_outline import silhouette


def unit(n):
    return n/np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1.e-7)


def enclosed(mask, mass, rgb, factor):
    """Keep irises and other dark, enclosed features at the finer scale.

    The basic outline rejects cold pixels and fills only very small islands.
    Require coarse support and a darker return than the seamless backdrop.
    Never bridge a gap reaching the exterior or an unsupported limb opening.
    """
    count,labs,stats,_ = cv2.connectedComponentsWithStats((~mask).astype("uint8"),connectivity=4)
    restore = np.zeros(count,bool)
    for k in range(1,count):
        x,y,w,h,area = stats[k]
        if (area>21*factor**2 or not x or not y or
                y+h>=mask.shape[0] or x+w>=mask.shape[1]):
            continue
        region = np.s_[y:y+h,x:x+w]
        use = labs[region]==k
        if (mass[region][use].min()>.75 and np.median(rgb[region][use])<200):
            restore[k] = True
    return mask|restore[labs]


def resample(photo, factor):
    if factor==1:
        return photo
    if factor not in (2,3) or photo.meta['angle']!=[0,0]:
        raise ValueError("Only densify the first view")
    v = photo.view
    size = tuple(i*factor for i in v.z.shape[::-1])
    with Image.open(RAW/photo.meta["job"]/'image.png') as im:
        rgb = np.asarray(im.convert("RGB").resize(size,Image.Resampling.LANCZOS))
    mask = silhouette(rgb)
    def enlarge(a):
        return cv2.resize(a.astype('f'),size,interpolation=cv2.INTER_LINEAR)
    mass = enlarge(v.valid)
    mask = enclosed(mask,mass,rgb,factor)
    valid = (mass>.48)&mask
    def support(a):
        return np.where(valid,enlarge(np.where(v.valid,a,0.))/np.maximum(mass,1e-5),0.)
    z = support(v.z)
    normals = unit(np.stack([support(k) for k in v.normal.transpose(2,0,1)],axis=-1))
    v = replace(v,camera=v.camera.resample(factor),foreground=mask,valid=valid,z=z,normal=normals)
    xy = photo.joints.copy()
    xy[:,:2] = factor*(xy[:,:2]+.5)-.5
    info = dict(photo.meta,sampleFactor=factor,inside=int(mask.sum()),usable=int(valid.sum()),
                colourHeight=int(np.ptp(np.where(mask)[0])))
    return replace(photo,meta=info,rgb=rgb,view=v,joints=xy)


def coordinates(box, field_shape, target_shape, size):
    """Pixel-centre map from the whole camera to one cropped sensor."""
    x,y,r,b = box
    h,w = target_shape
    a,c = field_shape
    if not (0<=x<r<=size[0] and 0<=y<b<=size[1] and min(h,w,a,c)>0):
        raise ValueError("Invalid crop, camera or grid")
    left,top = int(x*w/size[0]),int(y*h/size[1])
    right,bottom = int(np.ceil(r*w/size[0])),int(np.ceil(b*h/size[1]))
    v,u = np.mgrid[top:bottom,left:right].astype('f')
    u = ((u+.5)*(size[0]/w)-x)*(c/(r-x))-.5
    v = ((v+.5)*(size[1]/h)-y)*(a/(b-y))-.5
    return (slice(top,bottom),slice(left,right)),u,v


def improve(normal, valid, native, ranges, box, size, *, original=None, weights=None):
    """Transfer local gradients only where both signals agree on coarse form."""
    tile,u,v = coordinates(box,native.shape[:2],valid.shape,size)
    h,w = native.shape[:2]
    base = (normal if original is None else original)[tile]
    truth = valid[tile]
    local = unit(native.astype('f'))
    ok = (local[:,:,2]>.1)&(ranges>0)&np.isfinite(ranges)
    if not ok.any():
        return dict(samples=0)
    ok &= np.abs(ranges-np.median(ranges[ok]))<.85
    strength = cv2.GaussianBlur(ok.astype('f'),(0,0),1.2)
    def lookup(a):
        return cv2.remap(a,u,v,cv2.INTER_LINEAR)
    fine = unit(lookup(cv2.GaussianBlur(local*ok[:,:,None],(0,0),1.1)))
    slow = unit(lookup(cv2.GaussianBlur(local*ok[:,:,None],(0,0),6.)))
    angle = np.degrees(np.arccos(np.clip(np.sum(slow*base,axis=2),-1,1)))
    fade = np.clip(np.minimum.reduce((u,v,w-1-u,h-1-v))/(.1*w),0.,1.)
    weight = truth*(lookup(strength)>.95)*np.clip((55-angle)/30,0.,1.)*fade
    # Discount broad differences between the whole-photo lens and local inference.
    target = unit(fine+.57*(base-slow))
    revised = unit(base+weight[:,:,None]*(target-base))
    active = weight>.05
    if weights is not None:
        # Two foot windows can share pixels. Select the most reliable
        # prediction at a pixel, never stack gradients from the same photo.
        active &= weight>weights[tile]
        weights[tile][active] = weight[active]
    stats = dict(samples=int(active.sum()),fraction=float(active.sum()/max(1,truth.sum())))
    if active.any():
        diff = np.degrees(np.arccos(np.clip(np.sum(revised[active]*base[active],axis=1),-1,1)))
        stats['medianDeg'],stats['p95Deg'] = np.percentile(diff,[50,95]).tolist()
    normal[tile] = np.where(active[:,:,None],revised,normal[tile])
    return stats


def bind(photo):
    """Include the exact supplementary predictions in this stage's dependency key."""
    job = photo.meta["job"]
    tiles = read(HERE/"h3-sensors.json").get(job)
    if not tiles:
        raise ValueError("Missing native-window pins for "+job)
    return replace(photo,meta=dict(photo.meta,tiles=tiles))


def extra(job, tiles):
    from h3_sensors import plan, check
    root = RAW/job
    jobs = plan(RAW,[job],read(HERE/'h3-turns.json')['files'])
    if tiles!=read(HERE/'h3-sensors.json')[job] or check(root,jobs[job])!=tiles:
        raise ValueError("Native windows changed since selection")
    return jobs[job]["regions"]


def local_normals(photo, normal):
    """Never use a crop of a different exposure to sharpen the current one."""
    root = RAW/photo.meta['job']
    fields = read(root/'fields.json')
    regions = fields['regions']
    data = normal.copy()
    info = {}
    size = tuple(regions['full']['box'][2:])
    tiles = photo.meta.get("tiles")
    weight = np.zeros(data.shape[:2],'f') if tiles else None
    with np.load(root/'fields.npz',allow_pickle=False) as arrays:
        for name,box in detail_boxes(size,arrays['pose']).items():
            if name not in regions:
                continue
            if regions[name]['box']!=list(box):
                raise ValueError("Different crop conventions")
            n,z = arrays['normal'+name],arrays['pointmap'+name][:,:,2]
            if n.shape[:2]!=z.shape or n.shape[:2][::-1]!=tuple(regions[name]['size']):
                raise ValueError("Mismatched sensor sizes")
            info[name]=improve(data,photo.view.valid,n,z,box,size,original=normal if tiles else None,weights=weight)
    if tiles:
        supplementary = extra(photo.meta['job'],tiles)
        with np.load(root/'tiles.npz',allow_pickle=False) as arrays:
            for name,region in supplementary.items():
                n,z = arrays['normal'+name],arrays['pointmap'+name][:,:,2]
                info[name]=improve(data,photo.view.valid,n,z,region['box'],size,
                                   original=normal,weights=weight)
    return data,info
