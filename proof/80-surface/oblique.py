"""Decode and integrate one reviewed sheet cell in its own camera."""
from scan import *
from data import paths,depth_file
from depth.palette import decode
from depth.rays import smooth_image,digest
from publish_step import WEB
from dataclasses import replace
from raster import raster
from multifit import depth_axis


def sheet_rgb(s,key):
    if s.target=='single':return s.crop(key,'depth')
    _,atlas,fields,_=paths(s.name,s.target)
    path=depth_file(s.name,s.target,fields)
    assert sha(path)==s.raw['inputs']['depth']
    assert sha(atlas/'review.json')==s.reg['review']
    cell=read(atlas/'review.json')['cells'][s.ring.index(key)]
    with Image.open(path) as im:
        return np.array(im.crop(cell['crop']).convert('RGB'))


def prepare_cell(s,key):
    o=measurement(s.native,key,s.raw,normals=True)
    p=load(s,key)
    rgb=sheet_rgb(s,key)
    cal=s.reg['views'][key]['calibration']
    assert np.array_equal(depth_axis(rgb)*cal['scale']+cal['bias'],o.z)
    z=decode(rgb)*cal['scale']+cal['bias']
    span=s.fixture.span
    pitch=p.cam.scale
    domain=s.domain(key)[0]
    lo,hi=np.percentile(o.z[domain],[.1,99.9])
    info=dict(source=s.raw['inputs']['depth'],cropDigest=digest(rgb),pack=s.raw['views'][key]['pack'],
              camera=p.cam.record(),scale=cal['scale'],bias=cal['bias'],domain=int(domain.sum()),
              measured=int(o.valid.sum()),decoded=digest(z),normalBefore=normal_error(o.z,o),
              normalDecoded=normal_error(z,o),rangeMm=np.percentile(z[o.valid],[0,1,50,99,100]))
    # Preserve the whole measured domain for evaluation. Isolated background
    # codes around the eyelashes can put a vertex metres outside the subject.
    from depth.palette import reliable
    ok=reliable(z,o.valid)
    info['outliers']=int((o.valid&~ok).sum())
    holes=p.mask&~ok
    clean=cv2.inpaint(np.where(ok,z,0).astype('f'),holes.astype('uint8'),3,cv2.INPAINT_NS)
    clean=smooth_image(clean,p.mask,span*.006*pitch)
    p.z=integrate(clean,p.n,p.mask,pitch,span*.32,edge_scale=span*.006)
    info['normalFitted']=normal_error(p.z,o)
    info['fittedRangeMm']=np.percentile(p.z[p.mask],[0,1,50,99,100])
    np.savez_compressed(directory(s)/(key+'-decoded.npz'),raw=z,z=p.z,mask=p.mask,pack=info['pack'])
    save(OUT/(key+'-input.json'),info)
    print(info)
    Image.fromarray(np.uint8(np.where(domain,np.clip((z-lo)*218/(hi-lo)+24,24,242),14))).save(WEB/(key+'-corrected.png'))
    v,t=p.grid()
    clay=Clay((v,t))
    size=1050,1240
    rect=frame(p.cam.project([0,-3,-50])[:2],p.cam.scale*210,size)
    clay.draw(p.cam,rect,size,1).save(CACHE/(key+'-single.jpg'),quality=98)


if __name__=='__main__':
    prepare_cell(inputs(sys.argv[1]),sys.argv[2])

