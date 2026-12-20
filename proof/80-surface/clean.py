from scan import *
from side_fit import show,profiles,adjust
from edge_fit import shade
from publish_step import update
from depth.palette import decode
from depth.rays import smooth_image
from scipy import ndimage


def ranges(s,o):
    rgb=s.crop('front','depth') if s.target=='single' else np.array(Image.open(ROOT/'sources'/s.name/'depth.png').convert('RGB'))
    c=s.reg['views']['front']['calibration']
    return decode(rgb)*c['scale']+c['bias']


def integrated(s,f,o,radius):
    z=ranges(s,o)
    m=f.mask
    z=cv2.inpaint(np.where(o.valid,z,0).astype('f'),(m&~o.valid).astype('uint8'),3,cv2.INPAINT_NS)
    pitch=f.cam.scale
    span=s.fixture.span
    z=smooth_image(z,m,span*.006*pitch)
    return integrate(z,f.n,m,pitch,span*radius,edge_scale=span*.006)


def norm(z,pitch):
    gy,gx=np.gradient(z)
    return unit(np.dstack([-gx*pitch,gy*pitch,np.ones_like(z)]))


def view(z,f,name):
    n=norm(z,f.cam.scale)
    n[~f.mask]=[0,0,1]
    Image.fromarray(np.uint8((n*[-1,1,1]+1)*127.5)).resize((1024,1024)).save(CACHE/(name+'.jpg'),quality=98)


def run(s,radius,label):
    f=load(s,'front')
    o=measurement(s.native,'front',s.raw,normals=True)
    span=s.fixture.span
    f.z=integrated(s,f,o,radius)
    print(label,'normal',normal_error(f.z,o))
    view(f.z,f,label+'-initial')
    peers=[(s.camera(k),s.domain(k)[0]) for k in ('left','right')]
    f.z,history=adjust(f.z,f.mask,f.cam,peers,span*.16,span*.046)
    print('adjusted',normal_error(f.z,o))
    view(f.z,f,label+'-adjusted')
    np.save(directory(s)/(label+'.npy'),f.z)
    v,t=f.grid()
    after=profiles(s,v,t)
    print(profile(surface(v,t)))
    show(s,v,t,label,('front','left','left45'))
    if '--live' in sys.argv:
        save(OUT/'continuous.json',dict(after=after,history=history,final=surface(v,t)))
        shade(v,t)
        update('Continuous depth','Corrected the depth colour conversion. The jaw and neck still share one front surface.',
               v,t,current='Checking the transition under the jaw')


if __name__=='__main__':
    s=inputs(sys.argv[1])
    for param in sys.argv[2:]:
        if not param.startswith('--'):
            run(s,float(param)/100,'c'+param)
