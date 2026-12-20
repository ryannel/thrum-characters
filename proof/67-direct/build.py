"""Generate offline neutral proof models. Never writes the release roster."""
import argparse
import json
import cv2
import numpy as np
from capture import HERE, ROOT, prepare, roster, sha
from head import solve,bake
from base import unit
from glb import Document
from raster import raster, sample, interp, save

class Still(Document):
    def __init__(self):
        self.data=bytearray()
        self.g=dict(asset={'version':'2.0','generator':'Thrum • direct neutral study',
                  'extras':{'source':'MakeHuman HM08 and AI-generated Nano Banana captures','release':False}},
                  scenes=[{'nodes':[]}],scene=0,nodes=[],meshes=[],materials=[],textures=[],
                  images=[],bufferViews=[],accessors=[])

    def append(self,name,part):
        v,t,n,uv,rgb=part
        if not (np.isfinite(v).all() and np.isfinite(uv).all() and np.isfinite(n).all()):
            raise ValueError('Non-finite geometry')
        jpeg=cv2.imencode('.jpg',rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])[1]
        image=self.add('images',dict(bufferView=self.view(jpeg.tobytes()),mimeType='image/jpeg'))
        tex=self.add('textures',dict(source=image))
        mat=self.add('materials',dict(name=name,doubleSided=True,pbrMetallicRoughness=dict(
             metallicFactor=0,roughnessFactor=.85,baseColorTexture=dict(index=tex))))
        attrs=dict(POSITION=self.acc((v*.001).astype('f'),True),
                   NORMAL=self.acc(n.astype('f')),TEXCOORD_0=self.acc(uv.astype('f')))
        idx=self.acc(t.ravel().astype('I'))
        for a in attrs.values():
            self.g['bufferViews'][self.g['accessors'][a]['bufferView']]['target']=34962
        self.g['bufferViews'][self.g['accessors'][idx]['bufferView']]['target']=34963
        mesh=self.add('meshes',dict(name=name,primitives=[dict(attributes=attrs,indices=idx,material=mat)]))
        self.g['scenes'][0]['nodes'].append(self.add('nodes',dict(name=name,mesh=mesh)))

def render(parts,yaw,size=550,clay=False):
    a=np.deg2rad(yaw)
    R=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    canvas=np.full((size,size,3),[35,43,47],dtype='uint8')
    zbuf=np.full((size,size),-10000.)
    for v,t,n,uv,rgb in parts:
        pos=(v+[0,3,77])@R.T
        pos=pos*[size/325,-size/325,1]+[size/2,size/2,0]
        q,b,z=raster(pos,t,size)
        m=(q>=0)&(z>zbuf)
        if not m.any():continue
        zbuf[m]=z[m]
        norm=unit(interp(n,t,q[m],b[m]))@R.T
        color=188 if clay else sample(rgb,interp(uv,t,q[m],b[m])*rgb.shape[1::-1])
        light=np.maximum(0,(norm@unit(np.array([-.45,.65,.7]))))
        shade=.43+.65*light if clay else .845+.19*light
        canvas[m]=np.clip(color*shade[:,None],0,255)
    return canvas

def build(name,hair=True):
    d=ROOT/'sources'/name
    missing=prepare(name)
    out=HERE/name
    out.mkdir(exist_ok=True)
    v,t,uv,ti,fit,record=solve(d)
    face,detail=bake(d,v,t,uv,ti,fit)
    parts={'Face':face,'Features':detail}
    if hair:
        from locks import groom
        parts.update(groom(d,v,t,fit,record))
    doc=Still()
    for part,arrays in parts.items():
        doc.append(part,arrays)
    doc.write(out/'head.glb')
    record.update(preview=True,meshSha256=sha(out/'head.glb'),missing=[p.name for p,_,_ in missing],
                  triangles={k:len(a[1]) for k,a in parts.items()})
    (out/'report.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    save(out/'study.jpg',np.hstack([render(parts.values(),a) for a in (0,-43,90,180)]))
    save(out/'shape.jpg',np.hstack([render([face,detail],a,clay=True) for a in (0,45,90)]))
    print(name,record['triangles'],flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('names',nargs='+')
    args.add_argument('--bald',action='store_true')
    a=args.parse_args()
    for name in roster(a.names):
        build(name,not a.bald)
