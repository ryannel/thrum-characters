"""Reproduce the exact fully opaque extra mark used by the GPU control."""
import numpy as np
from PIL import Image


def spot(img):
    rgb = np.asarray(img).copy()
    y,x = np.indices(rgb.shape[:2])
    disk = ((x-.5*img.width)**2 + (y-.53*img.height)**2) < (.05*img.width)**2
    rgb[disk] = (rgb[disk].mean(1)[:,None] * [.12,.36,.95]).astype("uint8")
    return Image.fromarray(rgb)


def pigment(rgb):
    a = np.asarray(rgb, dtype=np.int16)
    return (a[:,:,2]-a[:,:,0]>35) & (a[:,:,2]-a[:,:,1]>20)


def interior_figure(rgb):
    """Conservative framing when a dark floor connects the outline to a border."""
    import cv2
    a=np.asarray(rgb,dtype="int16")
    warm=(a[:,:,0]-a[:,:,2]>18)&(a[:,:,0]-a[:,:,1]>6)
    m=warm|pigment(a)
    _,labels,stats,_=cv2.connectedComponentsWithStats(m.astype("uint8"))
    if len(stats)<2:
        raise ValueError("No unbroken foreground")
    idx=1+stats[1:,4].argmax()
    x,y,w,h,_=stats[idx]
    if x<=0 or y<=0 or x+w>=m.shape[1] or y+h>=m.shape[0] or h<.55*m.shape[0]:
        raise ValueError("Inspect the clipped camera and floor")
    return labels==idx


RIMS={"Hard":0.,"Quarter":.25,"Half":.50}


def detail_boxes(size,pose):
    """Goliath joints are only framing hints. All pixels come from one native image."""
    w,h=size
    if (w,h)!=(5632,8448) or pose.shape!=(63,3) or not np.isfinite(pose).all():
        raise ValueError("Check capture size and joint convention before framing")
    points=pose[:,:2]*[w,h]
    def rectangle(centre,width):
        half=width//2
        vertical=width*2//3
        ix,iy=np.rint(centre).astype(int).tolist()
        ix=min(max(half,ix),w-half)
        iy=min(max(vertical,iy),h-vertical)
        return (ix-half,iy-vertical,ix+half,iy+vertical)
    centre=np.mean(points[1:3],axis=0)
    hand=points[21:42]
    return {"_head":rectangle(centre+[0,90],1536),
            "_hand":rectangle((hand.min(0)+hand.max(0))/2,1152)}


def extra_mark(img,kind):
    """Same synthetic mark, same outer radius. Never modify real coverage."""
    y,x=np.indices((img.height,img.width))
    radius=np.hypot(x-.50*img.width,y-.48*img.height)/(.05*img.width)
    original=np.asarray(img)
    if pigment(original)[radius<1.10].any():
        raise ValueError("Check probe separation")
    amount=RIMS[kind]
    alpha=np.clip((1.-radius)/amount,0.,1.) if amount else (radius<1.).astype(float)
    alpha=alpha*alpha*(3-2*alpha)
    area=alpha>0
    rgb=original.copy()
    value=(rgb[area].mean(axis=1)[:,None]*[.12,.36,.95]).astype("uint8")
    rgb[area]=np.rint(rgb[area]+alpha[area,None]*(value.astype(float)-rgb[area])).astype("uint8")
    return Image.fromarray(rgb)


def exclude(rgb, name=None):
    """Include the interior and a margin of ~1% of the full capture height."""
    import cv2
    blue=pigment(rgb)
    radius=max(1,round(.01*len(blue)))
    size=2*radius+1
    return cv2.dilate(blue.astype('uint8'),cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,(size,size))).astype(bool)


def broad(rgb,view):
    """Reject sharp steps at colour contours. Preserve only coarse inferred shape inside."""
    import cv2
    blue=pigment(rgb)
    if not blue.any():
        return view.z,view.normal
    def dist(mask):
        return cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
    signed=dist(blue)-dist(~blue)
    radius=max(2.,.01*len(rgb))
    # Smoothstep from full filtering under blue to raw data two radii away.
    a=np.clip((signed+2*radius)/(2*radius),0,1)
    ramp=a*a*(3-2*a)
    use=(view.valid&(np.abs(signed)>.42*radius)).astype('f')
    def blur(img):
        return cv2.GaussianBlur(img,(0,0),radius*.78)
    mass=blur(use)
    # Limit smoothing to patches supported on at least one side. Do not mix
    # foreground arms with unrelated, substantially more distant surfaces.
    mean=blur(use*view.z)/np.maximum(mass,1e-6)
    use*=np.abs(view.z-mean)<.042
    mass=blur(use)
    blend=np.where(mass>.08,ramp,0)
    def filtered(raw):
        estimate=blur(use*raw)/np.maximum(mass,1e-6)
        return raw+blend*(estimate-raw)
    n=np.stack([filtered(v) for v in view.normal.transpose(2,0,1)],axis=-1)
    n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-7)
    return filtered(view.z),n
