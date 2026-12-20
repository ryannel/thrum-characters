from scan import *
from side_fit import adjust,profiles
from sky import visibility
from raster import interp,raster
from depth.rays import smooth_image


def relief(s,o,p,width,limit,sigma):
    n=p.n
    pitch=p.cam.scale
    m=p.mask
    z=cv2.inpaint(np.where(o.valid,o.z,0).astype('f'),(m&~o.valid).astype('uint8'),3,cv2.INPAINT_NS)
    z=smooth_image(z,m,sigma*pitch)
    return integrate(z,n,m,pitch,width,edge_scale=limit)


def test(s):
    p=load(s,'front')
    o=measurement(s.native,'front',s.raw,normals=True)
    for i,params in enumerate([(6,None,.11),(6,1,.18),(6,.5,.28),(4,.32,.4),(8,.18,.55)]):
        p.z=relief(s,o,p,*params)
        print(params,normal_error(p.z,o))
        v,t=p.grid()
        print(profile(surface(v,t)))
        c=p.cam.resample(.74,(370,429.2))
        im=Clay((v,t)).draw(p.cam,(500,580,1120,1120),(830,830),1)
        im.save(CACHE/('test'+str(i)+'.jpg'),quality=96)
        np.save(CACHE/('test'+str(i)+'.npy'),p.z)


if __name__=='__main__':
    test(inputs(sys.argv[1]))
