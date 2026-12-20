"""Draw the imported skin and eye inserts with one plain material.

All crops and projections come from the reference, including for the historic
export. Pixel values in the numerical tests come from compare.py. Lighting,
framing for print, labels and anti-aliasing are only for visual inspection.
"""
from functools import cached_property, lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import cv2
from common import HERE, CACHE, ROOT, read, sha
from compare import score_file,check_export,surfaces
from data import paths
from fields import native
from base import unit,normals
from clay import score
from clay.observations import DENSE
from depth.camera import Camera
from raster import raster,interp
from turnaround.capture import plate

BG = (20,30,36)
TEXT = (242,239,229)
DIM = (179,193,194)
MINT = (126,221,199)
GOLD = (249,199,102)
LOSS = (215,69,166)
SKY = (64,141,219)
FIRE = (235,94,63)
FONT = '/System/Library/Fonts/Supplemental/'
TITLES = dict(front='Front',atlasFront='Sheet front',left45='Left oblique',left='Left',
              left135='Left rear',rear='Rear',right135='Right rear',right='Right',
              right45='Right oblique',above='Crown',below='Under jaw')
MAIN = ('atlasFront','left','rear','right')
SUFFIX = dict(depth='signedMm',local='localMm',fine='fineMm')


@lru_cache(maxsize=32)
def face(size,style='normal'):
    fonts = dict(normal='Arial',bold='Arial Bold',mono='Andale Mono',serif='Georgia')
    try:
        return ImageFont.truetype(FONT+fonts[style]+'.ttf',size)
    except OSError:
        kind = 'Serif' if style=='serif' else 'SansMono' if style=='mono' else 'Sans'
        return ImageFont.truetype('DejaVu'+kind+('-Bold' if style=='bold' else '')+'.ttf',size)


def label(im,xy,s,size=21,ink=TEXT,style='normal',anchor='la'):
    draw = ImageDraw.Draw(im)
    draw.text(xy,s,font=face(size,style),fill=ink,anchor=anchor)


def page(w,h,series,title,subtitle):
    im = Image.new('RGB',(w,h),BG)
    label(im,(36,28),'THRUM     /     STUDY 78     +     '+series.upper(),17,MINT,'bold')
    label(im,(34,57),title,42,TEXT,'serif')
    label(im,(36,115),subtitle,21,DIM)
    return im


def export(im,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    im.save(dest,quality=94,subsampling=0,optimize=True)
    print(dest.relative_to(ROOT),im.size,sha(dest)[:14],flush=True)


def obstruction(z,hit,scale):
    """Short-range screen-space ambient occlusion, with zero padding."""
    dark = np.zeros_like(z)
    h,w = z.shape
    for radius,weight in ((1.25,.42),(4.,.33),(12.,.25)):
        for t in range(8):
            dx,dy = np.rint(radius*scale*np.array([np.cos(t*np.pi/4),np.sin(t*np.pi/4)])).astype(int)
            if dx==dy==0:
                continue
            dst = np.s_[max(0,-dy):min(h,h-dy),max(0,-dx):min(w,w-dx)]
            src = np.s_[max(0,dy):min(h,h+dy),max(0,dx):min(w,w+dx)]
            dz = (z[src]-z[dst])/radius
            dark[dst] += (weight/8)*np.maximum(0,dz-.1)/(1+dz**2*.34)
    return np.where(hit>=0,np.exp(-1.06*dark),1)


class Clay:
    def __init__(self,mesh):
        self.v,self.t = mesh
        self.n = normals(self.v,self.t)

    def draw(self,camera,box,size,aa=2):
        x,y,w,h = box
        W,H = size
        factor = W/w*aa
        if abs(H/h*w-W)>.002:
            raise ValueError('Nonuniform resampling')
        cam = camera.resample(factor,(x*factor,y*factor))
        hit,bar,z = raster(cam.project(self.v),self.t,W*aa,H*aa)
        occ = obstruction(z,hit,cam.scale)
        image = np.full((*hit.shape,3),(37,48,54),np.uint8)
        for y in range(0,len(hit),144):
            band = slice(y,y+144)
            active = hit[band]>=0
            n = unit(interp(self.n,self.t,hit[band][active],bar[band][active]))@cam.R.T
            key = n@[-.604,.588,.536]
            fill = n@[.64,.29,.71]
            rim = n@[.79,.15,-.59]
            light = (.27+.51*np.maximum(0.,(key+.16)/1.16)+.17*np.maximum(fill,0)
                     +.31*np.maximum(rim,0)+.06*np.maximum(-n[:,1],0))
            value = light*occ[band][active]
            image[band][active] = np.clip(value[:,None]*[250,235,215]+[5,7,9],0,255)
        return Image.fromarray(cv2.resize(image,(W,H),interpolation=cv2.INTER_AREA))


def frame(center,width,size):
    height = width*size[1]/size[0]
    return (center[0]+.5-width/2,center[1]+.5-height/2,width,height)


def fit(shape,size):
    w,h = shape
    return frame(((w-1)/2,(h-1)/2),max(w,h*size[0]/size[1]),size)


def extract(im,box,size,fill=BG):
    """One uniform print reduction from a native frame, with outside padding."""
    x,y,w,h = box
    a,b = int(np.floor(x)),int(np.floor(y))
    c,d = int(np.ceil(x+w)),int(np.ceil(y+h))
    canvas = Image.new('RGB',(c-a,d-b),fill)
    canvas.paste(im,(-a,-b))
    return canvas.resize(size,Image.Resampling.LANCZOS,(x-a,y-b,x+w-a,y+h-b))


class Source:
    def __init__(self,name,target='saved'):
        self.name,self.target = name,target
        self.path,self.atlas,_,self.cal = paths(name,target)
        self.native = native(name,target)
        self.raw = read(self.native/'registration.json')
        self.reg = read(self.cal/'cameras.json')
        self.fixture = score.Fixture.load(self.cal,self.reg)
        self.old = self.reg['outlineOnly']
        self.close = 'atlasFront' in self.raw['views']
        self.views = tuple(self.raw['views'])
        self.front = 'atlasFront' if self.close else 'front'
        self.ring = (self.front,*DENSE[1:])
        self.main = (self.front,*MAIN[1:])
        self.assets = {}
        self.reports = {}
        self.files = {}

    def shape(self,key):
        return tuple(self.raw['views'][key]['size'])

    def camera(self,key):
        return Camera(**self.raw['views'][key]['camera'])

    def view_title(self,key):
        if self.close and key=='front':
            return 'Portrait'
        return TITLES[key]

    def range_only(self,key):
        return self.old and not (self.close and key=='front')

    @cached_property
    def sheet(self):
        if self.old:
            raise ValueError('Geometry-only restriction')
        path = plate(self.atlas)
        if sha(path)!=self.raw['inputs']['sheet']:
            raise ValueError('Different source sheet')
        with Image.open(path) as im:
            return im.convert('RGB')

    def source(self,key):
        if self.range_only(key):
            return self.depth(key)
        if self.close and key=='front':
            path = ROOT/'sources'/self.name/'front.png'
            if sha(path)!=self.raw['inputs']['front']:
                raise ValueError('Different portrait')
            with Image.open(path) as im:
                return im.convert('RGB')
        i = self.ring.index(key)
        cell = read(self.atlas/'review.json')['cells'][i]
        return self.sheet.crop(cell['crop'])

    def mesh(self,method):
        if method not in self.assets:
            self.assets[method] = Clay(self.fixture.geometry(check_export(self.name,method))[0])
        return self.assets[method]

    def clay(self,key,method,box,size,aa=2):
        return self.mesh(method).draw(self.camera(key),box,size,aa)

    def report(self,method,key):
        if method not in self.reports:
            report = read(score_file(self.name,self.target,method))
            if (report['glb']!=sha(check_export(self.name,method))
                  or report['evidence']!=sha(self.native/'registration.json')):
                raise ValueError('Score and export differ')
            self.reports[method] = report
        return self.reports[method]['views'][key]

    @lru_cache(maxsize=2)
    def domain(self,key):
        file = self.native/(key+'.npz')
        if sha(file)!=self.raw['views'][key]['pack']:
            raise ValueError('Different source data')
        with np.load(file,allow_pickle=False) as data:
            return data['domain'],data['valid'],data['z']

    def values(self,key,method,channel):
        file = surfaces(self.name,self.target,method,key)
        if file not in self.files:
            if sha(file)!=self.report(method,key)['archive']['sha256']:
                raise ValueError('Different score map')
            self.files[file] = True
        with np.load(file,allow_pickle=False) as data:
            return data[channel]

    @lru_cache(maxsize=15)
    def limits(self,key):
        _,ok,z = self.domain(key)
        return np.percentile(z[ok],[.1,99.9])

    def depth(self,key,method=None):
        dom,ok,z = self.domain(key)
        if method:
            z = self.values(key,method,'renderedMm')
            ok = np.isfinite(z)
        a,b = self.limits(key)
        shade = np.full((*z.shape,3),BG,np.uint8)
        shade[ok] = np.clip(34+210*(z[ok]-a)/(b-a),24,255).astype('uint8')[:,None]
        if not method:
            shade[dom&~ok] = GOLD
        return Image.fromarray(shade)

    def error(self,key,method,band):
        dom,ok,_ = self.domain(key)
        delta = self.values(key,method,SUFFIX[band])
        tol = self.report(method,key)[band]['tolerance']
        good = np.isfinite(delta)
        if int(good.sum())!=self.report(method,key)[band]['covered']:
            raise ValueError('Different number of supported rays')
        # A visible step in chroma at one tolerance. Saturate at three.
        colors = np.array([SKY,(135,197,245),(205,225,230),(238,236,221),
                           (242,216,186),(255,167,119),FIRE],float)
        a = np.linspace(-3,3,601)
        xp = [-3,-1.01,-1.,0.,1.,1.01,3.]
        lut = np.uint8(np.stack([np.interp(a,xp,column) for column in colors.T],axis=1))
        image = np.full((*delta.shape,3),BG,np.uint8)
        image[good] = lut[np.clip(np.rint(delta[good]*(100/tol))+300,0,600).astype(int)]
        image[dom&~ok] = GOLD
        image[ok&~good] = LOSS
        return Image.fromarray(image)

    def closeup(self,key,size,regions,margin=1.5):
        """Use visible, pre-fit windows. No candidate-dependent crop."""
        from turnaround.fields import measurement
        view = measurement(self.native,key,self.raw)
        rois = score.windows(view,self.fixture,self.domain(key)[0])
        boxes = []
        for region in regions:
            row = rois[region]
            if row:
                (x,y),_,mask = row
                h,w = mask.shape
                boxes.append((x,y,x+w,y+h))
        x,y = np.min(boxes,axis=0)[:2]
        r,b = np.max(boxes,axis=0)[2:]
        return frame(((x+r-1)/2,(y+b-1)/2),margin*max(r-x,(b-y)*size[0]/size[1]),size)
