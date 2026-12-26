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
    'Skin':dict(color=[1,1,1],rough=.49,base='skin.png',normal='grain.png',strength=.37),
    'Enamel':dict(color=[.68,.58,.47],rough=.28,normal='grain.png',strength=.035),
    'Oral':dict(color=[.215,.034,.035],rough=.36,normal='grain.png',strength=.15),
    'Iris':dict(color=[1,1,1],rough=.18,base='eyes.png',normal='grain.png',strength=.015),
    'Curls':dict(color=[1,1,1],rough=.67,base='fibre.png',normal='fibre_n.png',
                 strength=.87,alpha=.47,double=True,paint=True),
    'Suit':dict(color=[1,1,1],rough=.68,base='suit.png',normal='knit.png',strength=.60,double=True)
}
def material(k):
    if k=='Body':return 'Skin'
    if k=='Hair':return 'Curls'
    if k=='Garment':return 'Suit'
    if k.startswith('Eye'):return 'Iris'
    if k.endswith('Teeth'):return 'Enamel'
    return 'Oral'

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
    rgb=np.tile(np.array([140.,81.,60.]),(len(p),1))
    flush=gauss((y+40)/10)*gauss(x/21)*smooth(20,33,z)
    rgb+=(cheek+.7*flush)[:,None]*[12.,.5,2.4]
    rgb-=(eye[:,None]*[27.,17.,13.])
    # Original side-part fade, with dark root breakup at skin contact.
    fade=hairline(p)+np.sin(x*1.6+z*.8)*.9+np.sin(.71*z-x*.62)*1.3
    frame=smooth(-3.2,5.4,fade)*smooth(1.462,1.485,p[:,1])
    rgb=mix(rgb,np.array([35.,18.,15.]),frame*.92)
    # A softly interrupted arched brow, higher on the anatomical right.
    arc=16.5+3.1*gauss((u-36)/9)-.022*(u-31)**2-.48*np.sign(x)
    girth=np.interp(u,[10,14,20,35,45,54],[.6,2.,2.8,2.35,1.6,.18])
    stroke=gauss((y-arc)/girth)*smooth(11,17,u)*smooth(55,45,u)*smooth(-5,9,z)
    rgb=mix(rgb,np.array([32.,16.,12.]),np.clip(stroke*(1.17+.115*np.sin(5.6*u-2.1*y)),0,.94))
    # Marigold-brown flecks running across both upper cheeks and the nose.
    ix=np.floor((x+.48*np.sin(y*.6))/3.2)
    iy=np.floor((y+.56*np.sin(x*.45))/3.2)
    rand=lambda k: np.mod(np.sin(ix*41.09+iy*37.18+k)*41972.51,1.)
    r=np.hypot(x-3.2*(ix+.22+.56*rand(2)),y-3.2*(iy+.25+.5*rand(3)))
    fleck=gauss(r/(.24+.48*rand(4)))*smooth(.6,.81,rand(6))
    rgb-=(fleck*gauss((y+20)/9)*gauss(x/49)*front)[:,None]*[52.,35.,21.]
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
    variation=(pigmentation*.8+1.45*np.sin(x*.16+y*.38+z*.16)+.8*np.cos(z*.75-y*.33))[:,None]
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
    brown=np.array([.142,.067,.039])+((.213+f)*iris)[...,None]*[1.,.70,.38]
    brown+=gauss((r-2.69-.12*np.sin(theta*27))/.24)[...,None]*[.116,.068,.012]
    brown=mix(brown,np.array([.027,.017,.02]),smooth(2.62,2.28,r))
    sclera=np.array([.704,.661,.618])-smooth(6.5,10,r)[...,None]*[.064,.100,.102]
    texture('eyes.png',mix(brown,sclera,smooth(5.39,5.98,r+.023*np.cos(theta*87))))

def suit(g):
    v,q,t,uv=[g[k] for k in ('v','q','t','uv')]
    G=adj(q,len(v))
    G=G.maximum(G.T)
    i,j=G.nonzero()
    G.data=norm(v[i]-v[j])*1000
    dist=lambda name:dijkstra(G,indices=g[name].ravel(),min_only=True)
    values=np.c_[v*1000,dist('collar'),dist('sleeves'),dist('shorts')]
    def dye(p):
        x,y,z,collar,sleeve,shorts=p.T
        u=abs(x)
        ink=np.array([17.,38.,48.])
        teal=np.array([24.,93.,101.])
        red=np.array([218.,73.,42.])
        seam=np.array([69.,145.,143.])
        jacket=np.tile(teal,(len(x),1))
        side=u-(90+.12*abs(y-1070))+.5*(56-abs(z))
        shoulder=y-1222+.19*abs(x)
        jacket=mix(jacket,ink,smooth(-1,1,side)*smooth(1190,1140,y)*smooth(805,884,y))
        jacket=mix(jacket,np.array([18.,66.,77.]),smooth(-1.4,1.4,shoulder))
        jacket=mix(jacket,seam,gauss(shoulder/1.76))
        jacket=mix(jacket,ink,smooth(1002,973,y)*.62)
        # Diagonal yoke, centre zip and bound edges. The underbody keeps
        # its own UV and albedo everywhere including covered areas.
        zipline=smooth(63,79,z)*smooth(988,1034,y)
        jacket=mix(jacket,ink,zipline*smooth(4.6,2.4,u))
        jacket=mix(jacket,np.array([104.,133.,136.]),zipline*gauss(u/.83))
        jacket=mix(jacket,ink,smooth(24,22,sleeve))
        jacket=mix(jacket,ink,smooth(27,25,shorts))
        jacket=mix(jacket,red,gauss((sleeve-16)/2.3)*.95)
        jacket=mix(jacket,seam,gauss((shorts-20)/2.6))
        jacket=mix(jacket,ink,smooth(18,16,collar))
        jacket=mix(jacket,red,smooth(11.5,10.5,collar))
        return jacket
    sample_texture('suit.png',3072,uvtris(q,t,uv),values[t],dye,[19,52,61])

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
    alpha=np.minimum(alpha*1.26,1.)*smooth(.0,.08,u)*smooth(1.,.92,u)
    alpha[:,0:20]=1.
    col[:,0:20]=.92
    col=np.clip(col+.075,0,1)
    texture('fibre.png',np.stack([col,col,col,alpha],2))
    normal_map('fibre_n.png',height*1.65)

def build():
    a=np.load(CACHE/'cage.npz')
    uv=uvtris(a['q'],a['t'],np.load(CACHE/'atlas.npy'))
    xyz=a['v'][a['t']]
    face=xyz[:,:,1].max(1)>1.366
    sample_texture('skin.png',4096,uv[face],xyz[face],complexion,[140,81,60])
    rng=np.random.default_rng(6604)
    h=rng.normal(size=(2048,2048)).astype('f')
    normal_map('grain.png',.28*ndimage.gaussian_filter(h,.7,mode='wrap'))
    y,x=np.mgrid[0:2048,0:2048]
    weave=np.cos(np.pi*(x+.47*np.sin(.5*np.pi*y))*.667)+np.sin(.5*np.pi*y+.3*x)
    normal_map('knit.png',.25*weave+.035*h)
    eyes()
    suit(dict(np.load(CACHE/'garment.npz')))
    fibres()

if __name__=='__main__':build()
