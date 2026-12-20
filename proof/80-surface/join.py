"""Add an adjacent oblique scan in a common ray frame."""
from oblique import *
from depth.fan import Fan
from side_fit import profiles
from profiles import outline,quantiles
from render import label,BG,MINT
from publish_step import update
from edge_fit import shade
from align import tracks,FIT,CHECK
from depth.paired import correct
from depth.widths import contacts,adjust
from clay.score import angular_error
from sky import read_mesh


def pair(s,key,initial,v,t,name,box=None):
    if box is None:
        w,h=s.shape(key)
        box=(0,0,w,h)
    x,y,w,h=box
    size=(w//2,h//2)
    box=x,y,2*size[0],2*size[1]
    ref=s.source(key).crop((x,y,x+box[2],y+box[3])).resize(size,Image.Resampling.LANCZOS)
    clay=Clay((v,t)).draw(s.camera(key),box,size,1)
    page=Image.new('RGB',(size[0]*2+8,size[1]+56),BG)
    for i,(tag,img) in enumerate([('Reference',ref),(initial,clay)]):
        a=i*(size[0]+8)
        label(page,(a+12,12),tag,25,MINT,'bold')
        page.paste(img,(a,56))
    page.save(CACHE/(name+'.jpg'),quality=98,subsampling=0)


def scans(s,key):
    f=load(s,'front')
    f.z=np.load(directory(s)/'c32.npy')
    p=load(s,key)
    with np.load(directory(s)/(key+'-decoded.npz')) as x:
        assert x['pack']==s.raw['views'][key]['pack']
        p.z=x['z']
    return f,p


def run(s,key):
    f,p=scans(s,key)
    span=s.fixture.span
    a,b,p.cam,rec=tracks(s,key)
    sites=np.array(list(FIT.values())).ravel()
    f0=f.grid()
    constraints=[]
    for side in ('left','right'):
        ids,*_=contacts(f0[0],f.cam.R[2],s.camera(side),s.domain(side)[0])
        constraints.extend(f.cam.project(f0[0][ids[::max(1,int(s.camera(side).scale*span*.08))]])[:,:2])
    f.z,correction=correct(f.cam,p.cam,f.z,f.mask,a[sites],b[sites],np.array(constraints),span*.22)
    print('motion',correction['applied'])
    fan=Fan.between(f.cam,p.cam,[0.,0.,-span],span,span**-1*320)
    if '--first' in sys.argv:
        v,t,w,masks=fan.join(f.grid(),p.grid(),.14*span)
    else:
        def resolve(src,dst):
            z,history=adjust(src.z,src.mask,src.cam,[(dst.cam,s.domain(dst.name)[0])],.22*span,.08*span)
            print(src.name,history)
            # Apply the change on the side that defines the opposite rim.
            direction=np.sign(dst.cam.R[0]@src.cam.R[2])
            x=direction*(np.arange(z.shape[1])-src.cam.offset[0])/src.cam.scale
            g=np.clip((x-.3*span)/(.45*span),0.,1.) if src is f else np.clip(x/(.88*span),0.,1.)
            src.z+=g**2*(3-2*g)*(z-src.z)
            v,t=src.grid()
            return v,t,src.n[::2,::2][src.mask[::2,::2]],src.cam
        v,t,w,masks=fan.fuse(resolve(f,p),resolve(p,f),.13*span)
        print('oblique fractions',np.mean(w==0),np.mean(w>.5),np.mean(w==1))
    print(len(v),len(t),np.percentile(w,[0,25,50,75,100]))
    np.savez(directory(s)/'joined.npz',v=np.float32(v),t=t,w=w)
    save(directory(s)/'motion.json',correction)
    profiles(s,v,t)


if __name__=='__main__':
    run(inputs(sys.argv[1]),sys.argv[2])

