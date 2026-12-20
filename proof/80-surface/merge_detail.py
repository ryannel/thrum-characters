"""Paired native-resolution crops of the reference and the exported triangles."""
from pathlib import Path
import sys
sys.path.insert(1,str(Path(__file__).resolve().parents[1]/'78-depth'))
from locked import *
from depth.stereo import deviations
from raster import interp
from base import unit
from PIL import Image

def inspect(s,which,box):
    key='left45'
    x,y,w,h=box
    c=Camera(**read(OUT/'stereo.json')['camera']).resample(1.,origin=(x,y))
    f=s.camera('front')
    ref=measurement(s.native,key,s.raw,normals=True)
    refn=ref.normal[y:y+h,x:x+w]
    def paint(norm,mask):
        return np.uint8(np.where(mask[...,None],np.clip(127.5+norm*[-127.5,127.5,127.5],0,255),22))
    images=[paint(refn,s.domain(key)[0][y:y+h,x:x+w])]
    stats=dict(box=box,camera=c.record(),cases={})
    domain=s.domain(key)[0][y:y+h,x:x+w]
    common=domain&np.any(refn,axis=2)
    errors={}
    for name in which:
        q,t,n=unpack(read(CACHE/(name+'-card.json')))
        hit,bar,d=raster(c.project(f.unproject(q)),t,w,h)
        rgb=interp(n,t,hit,bar)
        normals=unit((rgb/127.5-1)*[-1,1,1])@f.R@c.R.T
        images.append(paint(normals,hit>=0))
        angles=np.rad2deg(np.arccos(np.clip(np.sum(normals*refn,axis=2),-1,1)))
        valid=np.any(refn,axis=2)
        m=domain&valid&(hit>=0)
        common&=m
        errors[name]=angles
        stats['cases'][name]=dict(mapDegrees=quantiles(angles[m]),coverage=float((hit[domain]>=0).mean()),
            deviations=deviations(angles,domain,hit>=0,valid),key=read(CACHE/(name+'-card.json'))['key'])
        print(name,stats['cases'][name]['mapDegrees'],stats['cases'][name]['deviations']['errors']['45']['pixels'])
    for name,angles in errors.items():
        stats['cases'][name]['common']=quantiles(angles[common])
        stats['cases'][name]['over45Common']=int((angles[common]>45).sum())
    save(OUT/'detail.json',stats)
    panel=Image.fromarray(np.hstack(images))
    panel.save(CACHE/'detail.png')
    panel.save(OUT/'detail.jpg',quality=98,subsampling=0)

if __name__=='__main__':
    inspect(inputs(sys.argv[1]),sys.argv[6:],list(map(int,sys.argv[2:6])))
