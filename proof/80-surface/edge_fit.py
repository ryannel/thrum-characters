from scan import *
from side_fit import show,profiles,adjust
from trial import relief
from sky import visibility
from publish_step import update,WEB
from hashlib import sha256


def shade(v,t):
    key=sha256(np.float32(v).tobytes()+np.uint32(t).tobytes()).hexdigest()[:16]
    file=WEB/(key+'.ao')
    if not file.exists():
        a=visibility(v,t)
        file.write_bytes(np.uint8(np.round(255*a)).tobytes())


def run(s):
    f=load(s,'front')
    o=measurement(s.native,'front',s.raw,normals=True)
    span=s.fixture.span
    z=relief(s,o,f,.1*span,.008*span,.005*span)
    # Occluding boundaries inside the silhouette need their own depth jumps.
    # Avoid bringing the conversion noise of the rim into the fit.
    w=np.clip((f.sdf/span-.12)/.12,0,1)
    w*=w*(3-2*w)
    f.z+=w*(z-f.z)
    print('gradient',normal_error(f.z,o))
    peers=[(s.camera(k),s.domain(k)[0]) for k in ('left','right')]
    f.z,history=adjust(f.z,f.mask,f.cam,peers,span*.16,span*.046)
    print('adjusted',normal_error(f.z,o))
    np.save(directory(s)/'edge.npy',f.z)
    v,t=f.grid()
    after=profiles(s,v,t)
    save(OUT/'edges.json',dict(after=after,history=history,final=surface(v,t)))
    print(profile(surface(v,t)))
    show(s,v,t,'edge')
    shade(v,t)
    if '--live' in sys.argv:
        update('Depth edges','Sharp depth changes retained inside the face. The same clay lighting is applied to every step.',
               v,t,current='Checking facial detail and both outlines')


if __name__=='__main__':
    run(inputs(sys.argv[1]))
