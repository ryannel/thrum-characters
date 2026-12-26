"""Original parameterised pigments, iris, cutout fibre tufts and knit in the runtime UVs.

No private image pixels, probes, scene shadows or directional highlights in the maps.
"""
import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra
from PIL import Image
from foundation import CACHE, OUT, ORIGIN, norm, unit, smooth, adj
from atlas import uvtris
from groom import hairline

# Albedo textures are sRGB, normal and packed masks are linear.
MATERIALS={
    'Skin':dict(color=[1,1,1],rough=.56,packed='rough.png',base='skin.png',normal='grain.png',strength=.32),
    'Enamel':dict(color=[.68,.58,.47],rough=.28,normal='grain.png',strength=.035),
    'Oral':dict(color=[.215,.034,.035],rough=.36,normal='grain.png',strength=.15),
    'Iris':dict(color=[1,1,1],rough=.36,base='eyes.png',normal='grain.png',strength=.015),
    'Curls':dict(color=[1,1,1],rough=.67,base='fibre.png',normal='fibre_n.png',
                 strength=.87,alpha=.47,double=True,paint=True),
    'Wool':dict(color=[1,1,1],rough=.77,base='yarn.png',normal='knit.png',strength=.43,double=True,paint=True),
    'Twill':dict(color=[1,1,1],rough=.72,base='yarn.png',normal='knit.png',strength=.31,double=True,paint=True),
    'Cornea':dict(color=[.049,.028,.021],rough=.075,opacity=.015,normal='grain.png',strength=.001),
    'Brow':dict(color=[.033,.012,.008],rough=.59,double=True,normal='grain.png',strength=.015),
    'Lash':dict(color=[.012,.004,.003],rough=.48,double=True,normal='grain.png',strength=.015)
}
def material(k):
    if k.startswith('Cornea'):return 'Cornea'
    if k.startswith('Eye'):return 'Iris'
    if k.endswith('Gums'):return 'Enamel'
    return dict(Body='Skin',Hair='Curls',Knit='Wool',Trousers='Twill',Brows='Brow',Lashes='Lash',Tongue='Oral')[k]

def texture(name,arr):
    Image.fromarray(np.uint8(np.clip(arr*255+.5,0,255))).save(CACHE/name,compress_level=4)
def normal_map(name,h):
    du=(np.roll(h,-1,1)-np.roll(h,1,1))*.5
    dv=(np.roll(h,1,0)-np.roll(h,-1,0))*.5
    texture(name,unit(np.stack([-du,-dv,np.ones_like(h)],axis=-1))*.5+.5)

def raster(uv,xyz,size):
    """UV texel centres and interpolated material coordinates."""
    px=uv*[size,-size]+[-.5,size-.5]
    lo=np.maximum(0,np.ceil(px.min(1)).astype(int))
    hi=np.minimum(size-1,np.floor(px.max(1)).astype(int))
    aa,bb,cc=px.transpose(1,0,2)
    a=bb-aa
    b=cc-aa
    div=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    assert np.min(np.abs(div))>1.e-10
    for i,((x0,y0),(x1,y1)) in enumerate(zip(lo,hi)):
        if x1<x0 or y1<y0:continue
        y,x=np.mgrid[y0:y1+1,x0:x1+1]
        x=x.ravel();y=y.ravel()
        u=x-aa[i,0];v=y-aa[i,1]
        m=(u*b[i,1]-v*b[i,0])/div[i]
        n=(a[i,0]*v-a[i,1]*u)/div[i]
        e=(m>=-1.e-6)&(n>=-1.e-6)&(m+n<1.000001)
        if not e.any():continue
        yield y[e],x[e],np.c_[1-m[e]-n[e],m[e],n[e]]@xyz[i]

def sample_texture(path,size,uv,xyz,func,background):
    # Work in the occupied rectangle of this part and dilate into its gutter.
    pixels=list(raster(uv,xyz,size))
    yy,xx,coords=map(np.concatenate,zip(*pixels))
    x0=max(0,xx.min()-8)
    x1=min(size,xx.max()+9)
    y0=max(0,yy.min()-8)
    y1=min(size,yy.max()+9)
    rgb=np.empty((size,size,3),'u1')
    rgb[:]=background
    block=rgb[y0:y1,x0:x1]
    mask=np.zeros(block.shape[:2],bool)
    mask[yy-y0,xx-x0]=True
    for i in range(0,len(xx),100000):
        sl=slice(i,i+100000)
        rgb[yy[sl],xx[sl]]=np.uint8(np.clip(func(coords[sl]),0,255))
    dist,near=ndimage.distance_transform_edt(~mask,return_indices=True)
    edge=(dist>0)&(dist<8)
    block[edge]=block[near[0,edge],near[1,edge]]
    Image.fromarray(rgb).save(CACHE/path,compress_level=3)

def mix(a,b,g):
    return a+(b-a)*g[...,None]
def gauss(u):
    return np.exp(-.5*u*u)

def complexion(p):
    x,y,z=((p-ORIGIN)*1000).T
    u=abs(x)
    front=smooth(-4,15,z)
    cheek=gauss((u-38)/18)*gauss((y+27)/16)*front
    eye=gauss((u-32)/16)*gauss((y-1)/10)*smooth(-6,6,z)
    pigmentation=np.sin(x*1.521+y*.441+z*2.39)+np.cos(x*.74-z*1.452-y*.838)
    rgb=np.tile(np.array([146.,89.,64.]),(len(p),1))
    flush=gauss((y+40)/10)*gauss(x/21)*smooth(20,33,z)
    rgb+=(cheek+.7*flush)[:,None]*[12.,.5,2.4]
    rgb-=(eye[:,None]*[27.,17.,13.])
    # Original side-part fade, with dark root breakup at skin contact.
    fade=hairline(p)+np.sin(x*1.6+z*.8)*.9+np.sin(.71*z-x*.62)*1.3
    frame=smooth(-3.2,5.4,fade)*smooth(1.462,1.485,p[:,1])
    rgb=mix(rgb,np.array([35.,18.,15.]),frame*.92)
    # A softly interrupted arched brow, higher on the anatomical right.
    arc=19.+3.1*gauss((u-36)/9)-.022*(u-31)**2-.48*np.sign(x)
    girth=np.interp(u,[10,14,20,35,45,54],[.6,2.,2.8,2.35,1.6,.18])
    stroke=gauss((y-arc)/girth)*smooth(11,17,u)*smooth(55,45,u)*smooth(-5,9,z)
    rgb=mix(rgb,np.array([32.,16.,12.]),np.clip(stroke*(.70+.115*np.sin(5.6*u-2.1*y)),0,.94))
    # Marigold-brown flecks running across both upper cheeks and the nose.
    ix=np.floor((x+.48*np.sin(y*.6))/3.2)
    iy=np.floor((y+.56*np.sin(x*.45))/3.2)
    rand=lambda k: np.mod(np.sin(ix*41.09+iy*37.18+k)*41972.51,1.)
    r=np.hypot(x-3.2*(ix+.22+.56*rand(2)),y-3.2*(iy+.25+.5*rand(3)))
    fleck=gauss(r/(.24+.48*rand(4)))*smooth(.6,.81,rand(6))
    rgb-=(fleck*gauss((y+20)/9)*gauss(x/49)*front)[:,None]*[28.,18.,12.]
    # Follow the commissures in material space, including the dry/wet roll.
    stop=np.clip(u/27.4,0.,1.)
    upper=-58.1-9.9*stop**1.65-2.0*gauss(x/3.5)
    lower=-81.2+12.1*stop**2.05
    lip=smooth(lower-1.6,lower+1.6,y)*smooth(upper+1.2,upper-1.2,y)*smooth(29,25.4,u)
    lip*=smooth(12,18,z)
    bottom=smooth(-68.7,-72.8,y)
    tint=np.array([113.,48.,43.])+bottom[:,None]*[39.,23.,21.]
    rgb=mix(rgb,tint,lip*.95)
    mucosa=gauss((y+69)/13)*smooth(28,21,z)*smooth(8,21,z)*smooth(31,25,u)
    rgb=mix(rgb,np.array([100.,36.,33.]),mucosa*.52)
    variation=(pigmentation*.38+.58*np.sin(x*.16+y*.38+z*.16)+.8*np.cos(z*.75-y*.33))[:,None]
    return rgb+variation*smooth(-138,-98,y)[:,None]

def eye_uv(v,t,center):
    d=unit(v-center)[t]
    side=(d[:,:,2].mean(1)<0)
    u=d[:,:,0]*np.where(side,-1.,1.)[:,None]
    z=d[:,:,2]*np.where(side,-1.,1.)[:,None]
    xy=np.stack([u,d[:,:,1]],2)/np.sqrt(1+z[:,:,None])
    return xy*[.216,.432]+np.stack([.25+.5*side,np.full(len(t),.5)],1)[:,None]

def eyes():
    y,x=np.mgrid[0:512,0:1024]
    u=(x+.5-256)/221.184
    v=-(y+.5-256)/221.184
    radius=np.minimum(1,np.hypot(u,v))
    r=12*radius*np.sqrt(2-radius**2)
    theta=np.arctan2(v,u)
    iris=gauss((r-3.58)/1.21)
    f=np.sin(63*theta+r*.79+np.sin(theta*3)*2)*.057+.04*np.sin(95*theta-.52*r)
    f+=.055*np.cos(132*theta+np.sin(r*2))+.042*np.cos(31*theta+r)
    brown=np.array([.107,.045,.024])+((.213+f)*iris)[...,None]*[1.,.70,.38]
    brown+=gauss((r-2.69-.12*np.sin(theta*27))/.24)[...,None]*[.116,.068,.012]
    brown=mix(brown,np.array([.027,.017,.02]),smooth(2.62,2.28,r))
    sclera=np.array([.62,.535,.48])-smooth(6.5,10,r)[...,None]*[.064,.100,.102]
    texture('eyes.png',mix(brown,sclera,smooth(5.39,5.98,r+.023*np.cos(theta*87))))

def fibres():
    rng=np.random.default_rng(2160)
    y,x=np.mgrid[0:512,0:256]
    u=(x/256-.093)/.902
    v=1-(y+.5)/512
    alpha=np.zeros_like(u)
    strands=np.zeros_like(u)
    height=np.zeros_like(u)
    for i in range(18):
        pos=(i+.28)/18
        wiggle=.014*np.sin(3*np.pi*v+i*2.4)+.011*np.sin(v*4.4+i)
        line=pos+wiggle+rng.uniform(-.046,.046)*v
        inside=(u-line)/rng.uniform(.0045,.020)
        opacity=gauss(inside)*smooth(1.04-.33*abs(2*pos-1)**3*rng.random(),.66,v)
        opacity*=smooth(.01,.20,v)*.38+.72
        shade=rng.uniform(.43,.88)
        strands+=shade*opacity
        alpha+=opacity
        height+=gauss(inside*.79)
    col=strands/np.maximum(alpha,1.e-5)
    alpha=np.minimum(alpha*1.63,1.)*smooth(.0,.08,u)*smooth(1.,.92,u)
    alpha[:,0:20]=1.
    col[:,0:20]=.92
    col=np.clip(col+.075,0,1)
    texture('fibre.png',np.stack([col,col,col,alpha],2))
    normal_map('fibre_n.png',height*1.65)

def build():
    a=np.load(CACHE/'cage.npz')
    uv=uvtris(a['q'],a['t'],a['uv'])
    xyz=a['v'][a['t']]
    face=xyz[:,:,1].max(1)>1.366
    sample_texture('skin.png',2048,uv[face],xyz[face],complexion,[146,89,64])
    rng=np.random.default_rng(6604)
    h=rng.normal(size=(1024,1024)).astype('f')
    normal_map('grain.png',.126*ndimage.gaussian_filter(h,.42,mode='wrap'))
    y,x=np.mgrid[0:1024,0:1024]
    weave=np.cos(np.pi*(x+.47*np.sin(.5*np.pi*y))*.667)+np.sin(.5*np.pi*y+.3*x)
    normal_map('knit.png',.12*weave+.035*h)
    eyes()
    texture('yarn.png',np.repeat((.93+.014*weave[:512,:512])[:,:,None],3,axis=2))
    texture('rough.png',np.repeat((.89+.023*h[:1024,:1024]).clip(0,1)[:,:,None],3,axis=2))
    fibres()

if __name__=='__main__':build()
