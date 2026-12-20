from scan import *
from depth.widths import adjust
from profiles import profile_rows
from raster import raster
from publish_step import update


def profiles(s,v,t):
    result={}
    for k in ('left','right'):
        c=s.camera(k)
        m=s.domain(k)[0]
        hit=raster(c.project(v),t,*m.shape[::-1])[0]
        rec=profile_rows(c,m,hit>=0,s.fixture.span,s.fixture.points)
        print(k,rec['line19'],{k:round(v['covered']['signedMean'],2) for k,v in rec['sections'].items()})
        result[k]=rec
    return result


def show(s,v,t,stamp,views=('front','left45','left','right')):
    clay=Clay((v,t))
    for k in views:
        cam=s.camera(k)
        size=(800,930)
        rect=frame(cam.project([0,-3,-50])[:2],cam.scale*202,size)
        clay.draw(cam,rect,size,1).save(CACHE/(stamp+'-'+k+'.jpg'),quality=96)


def run(s):
    f=load(s,'front')
    v,t=f.grid()
    before=profiles(s,v,t)
    span=s.fixture.span
    peers=[(s.camera(k),s.domain(k)[0]) for k in ('left','right')]
    f.z,history=adjust(f.z,f.mask,f.cam,peers,span*.16,span*.046)
    print(history)
    np.save(directory(s)/'profile.npy',f.z)
    a,b=f.grid()
    assert np.array_equal(a[:,:2],v[:,:2]) and np.array_equal(t,b)
    after=profiles(s,a,b)
    save(OUT/'profile.json',dict(before=before,after=after,history=history,initial=surface(v,t),final=surface(a,b)))
    print(profile(surface(a,b)))
    show(s,a,b,'profiles')
    if '--live' in sys.argv:
        update('Both profiles','Both side outlines now set projection. The front grid stays fixed. The back is still open.',
               a,b,current='Building the sides and back from the remaining views')


if __name__=='__main__':
    run(inputs(sys.argv[1]))
