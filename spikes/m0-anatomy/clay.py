"""Shadowed clay and exact first-hit part IDs, share cameras for all candidates."""
import ctypes as C
from functools import lru_cache
import hashlib
import math
import os
import sys
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from trial import OUT, HERE, eye_mesh, mesh_parts, with_eyes, gaze

CAMERAS = {"Front":(0,0), "Oblique":(43,0), "Profile":(90,0), "Low":(-18,-31)}
BG=(27,32,39)
LIGHT=(233,236,237)
ACCENT=(143,218,206)
QUIET=(165,177,188)

@lru_cache(maxsize=1)
def _load():
    source=HERE/'raster.cpp'
    target=OUT/'bin'/('raster-'+hashlib.sha256(source.read_bytes()).hexdigest()[:16]+'.dylib')
    target.parent.mkdir(exist_ok=True,parents=True)
    if not target.is_file():
        temp=target.with_suffix('.'+str(os.getpid())+'.tmp')
        flags=[]
        if sys.platform=="darwin":
            sdk=subprocess.check_output(['xcrun','--show-sdk-path'],text=True).strip()
            flags=['-isystem',sdk+'/usr/include/c++/v1']
        subprocess.run(['clang++',*flags,'-std=c++17','-O3','-fPIC','-shared',str(source),'-o',str(temp)],check=True)
        temp.replace(target)
    dll=C.CDLL(str(target))
    fn=dll.draw
    arr=np.ctypeslib.ndpointer
    f=arr(dtype='float32',flags='C_CONTIGUOUS')
    i=arr(dtype='int32',flags='C_CONTIGUOUS')
    fn.argtypes=[f,C.c_int,i,C.c_int,f,f,C.c_int,C.c_int,C.c_float,C.c_int,
                 arr(dtype='uint8',flags='C_CONTIGUOUS'),i,f]
    fn.restype=None
    fn.ambient=dll.ambient
    fn.ambient.argtypes=[f,C.c_int,i,C.c_int,C.c_int,f]
    fn.ambient.restype=None
    return fn

def view(az,el,light):
    a,e=np.radians([az,el])
    eye=np.array([np.sin(a)*np.cos(e),-np.cos(a)*np.cos(e),np.sin(e)])
    right=np.array([np.cos(a),np.sin(a),0])
    up=np.cross(eye,right)
    l=math.radians(light)
    key=eye*math.cos(l)+right*math.sin(l)+up*.57
    return np.ascontiguousarray([right,up,eye,key/np.linalg.norm(key)],'f')

def eye_value(delta):
    """Single opaque mesh, neutral grey iris and pupil witnesses for tracking."""
    r=np.linalg.norm(delta[:,[0,2]],axis=1)
    return np.where(delta[:,1]<0,np.interp(r,[0,1.9,2.4,5.25,5.65,6.1,7.],
                                          [.048,.048,.36,.33,.13,.92,1.]),1.)

def assemble(parts, pos, eyes=None, rotation=None):
    verts,tri,gray,owners=[],[],[],[]
    nv=0
    for part,(rest,t) in parts.items():
        v=pos[part]
        if v.shape!=rest.shape or not np.isfinite(v).all() or t.min()<0 or t.max()>=len(v):
            raise ValueError(f'Bad mesh {part}')
        verts.append(v)
        tri.append(t+nv)
        nv+=len(v)
        owners.append(np.full(len(t),len(owners),np.int16))
        # A two-dimensional witness on the actual rotating opaque surface.
        # Interpolate coordinates, not sparse pupil values, across its facets.
        val=np.zeros((len(v),4),'f')
        val[:,0]=.88 if part in ('UpperGums','LowerGums','Tongue','OralFloor') else 1.
        if part.startswith('Eye') and eyes is not None and part in eyes:
            val[:,1:]=(v-eyes[part])@rotation
        gray.append(val)
    return (np.ascontiguousarray(np.concatenate(verts),'f'), np.ascontiguousarray(np.concatenate(tri),'i'),
            np.ascontiguousarray(np.concatenate(gray),'f'),np.concatenate(owners),list(parts))

def occluded(data, rays=28):
    pts,tri,gray,owners,names=data
    brightness=np.empty(len(pts),'f')
    local=np.ascontiguousarray(pts-[0,44,-18],'f')
    _load().ambient(local,len(pts),tri,len(tri),rays,brightness)
    gray=gray.copy()
    gray[:,0]*=brightness
    return pts,tri,gray,owners,names

def scene(model,c, rays=20):
    data=assemble(mesh_parts(model),with_eyes(model,c),model.eyes,gaze(c))
    return occluded(data,rays) if rays else data

def render(data,az=0,el=0,light=-52,w=448,h=512,span=235,center=None,ss=1,samples=20,ids=False):
    """Return PIL image or (image, part IDs, depth, triangle IDs) at native sampling."""
    pts,tri,gray,owners,names=data
    if gray.shape!=(len(pts),4):
        raise ValueError('Expected visibility and gaze-space coordinates')
    if center is None:
        # Keep the nasal plane in the crop, including both ears on the profile.
        center=(0,30+12*abs(math.sin(math.radians(az))),-12)
    verts=np.ascontiguousarray(pts-np.asarray(center,dtype='f'),'f')
    q=(h*ss,w*ss)
    image=np.zeros(q,np.uint8)
    hits=np.empty(q,np.int32)
    depth=np.empty(q,'f')
    _load()(verts,len(verts),tri,len(tri),gray,view(az,el,light),q[1],q[0],q[1]/span,
            samples,image,hits,depth)
    lut=np.tile(np.arange(256,dtype='u1')[:,None],(1,3))
    lut[0]=BG
    result=Image.fromarray(lut[image])
    if ss>1:
        result=result.resize((w,h),Image.Resampling.LANCZOS)
    if ids:
        return result,np.where(hits>=0,owners[hits],-1),depth,hits
    return result

def preview(model,c,az=0,el=0,**kw):
    return render(scene(model,c),az,el,**kw)

@lru_cache(maxsize=64)
def font(size,bold=False):
    files=(('/System/Library/Fonts/Supplemental/Arial Bold.ttf' if bold else '/System/Library/Fonts/Supplemental/Arial.ttf'),
           '/System/Library/Fonts/Helvetica.ttc','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    for f in files:
        if Path(f).is_file():
            return ImageFont.truetype(f,size)
    return ImageFont.load_default(size=size)

