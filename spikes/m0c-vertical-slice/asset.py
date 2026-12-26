"""Shared material-point model. Export is read from the saved master."""
from dataclasses import dataclass
from functools import cached_property, lru_cache
import numpy as np
from foundation import CACHE, OUT, PREV, BASE, SCHEMA, NAMES, PARENT, sha, dump, from_glb, Z
from atlas import uvtris
from materials import material, eye_uv
from articulation import schedule, combined
from posefield import model
from score import LENGTHS,frame

MASTER=OUT/'mara_master.blend'
RUNTIME=OUT/'mara_m0c.glb'
BOUNDS=OUT/'custom_aabb.json'
PARTS=SCHEMA['parts']+['Garment','Hair']

@dataclass
class Mesh:
    v:np.ndarray
    t:np.ndarray
    w:np.ndarray
    uv:np.ndarray
    q:np.ndarray|None=None
    quv:np.ndarray|None=None
    colors:np.ndarray|None=None
    pin:np.ndarray|None=None

class Asset:
    def __init__(self):
        a=dict(np.load(CACHE/'cage.npz'))
        self.face=dict(np.load(CACHE/'face.npz'))
        self.bind,raw=from_glb()
        self.parts={}
        self.cage=a
        for k in SCHEMA['parts']:
            v,t,w,uv=raw[k]
            if k=='Body':
                u=np.load(CACHE/'atlas.npy')
                self.parts[k]=Mesh(a['v'],a['t'],a['w'],uvtris(a['q'],a['t'],u),a['q'],u)
            else:
                if k.startswith('Eye'):
                    uv=eye_uv(v,t,self.bind[71+(k=='EyeRight'),:3,3])
                if k=='OralFloor':w=self.face['floor_w']
                self.parts[k]=Mesh(v,t,w,uv)
        for k in ('Garment','Hair'):
            f=dict(np.load(CACHE/(k.lower()+'.npz')))
            if k=='Garment':self.cloth=f['ids']
            self.parts[k]=Mesh(f['v'],f['t'],f['w'],uvtris(f['q'],f['t'],f['uv']),
                               f['q'],f['uv'],f.get('color'),f.get('pin'))
        for k,m in self.parts.items():
            assert np.allclose(m.w.sum(1),1) and np.count_nonzero(m.w,1).max()<=4
            assert np.isfinite(m.uv).all() and m.uv.min()>=0 and m.uv.max()<=1
    def shapes(self,k):
        if k in ('Body','Garment'):
            for tag,d,term in zip(model().keys,model().shapes,model().terms):
                if k=='Garment':d=d[self.cloth]
                if d.any():yield 'PSD.'+tag,d,term
        if k+'_d' in self.face:
            for tag,d in zip(self.face[k+'_keys'],self.face[k+'_d']):
                if d.any():yield str(tag),d,None

    def prop(self,k,tag):
        if k=='Body':return tag
        if k=='OralFloor' and tag.startswith('Seam.'):return 'Tongue.'+tag[5:]
        return k+'.'+tag

    def expression(self,name):
        index,gain=schedule(name)
        props={}
        for k in PARTS:
            if k+'_d' not in self.face:continue
            for tag,C in zip(self.face[k+'_keys'],self.face[k+'_c'].T):
                props[self.prop(k,tag)]=C[index]*gain
        return props

    def sequence(self,name):
        m=np.stack([frame(name,i) for i in range(LENGTHS[name]+1)])
        return combined(m,name,self.face)

def notices():
    sources={
        'USC ICT-FaceKit Light · MIT':PREV/'upstream/ict/LICENSE',
        'ICT credits':PREV/'upstream/ict/CREDITS.md',
        'NVIDIA SOMA-X · Apache-2.0':PREV/'body/upstream/SOMA_LICENSE.txt',
        'Blender Studio Human Base Meshes · single-shell 24 mm eye · CC0':PREV/'body/upstream/Blender_Studio_README.txt'
    }
    text=('Mara · M0-C · Local development asset\n'
          'Derived from the fitted M0-B ICT Light face, SOMA-X body and Studio eyes.\n'
          'Changes include the neck retopology and atlas, pose response, garments, hair, pigments and motion.\n'
          'The upstream terms below apply to their respective components.\n'
          'No public distribution rights for the private fitting are asserted.\n')
    for title,path in sources.items():
        text+='\n'+title+'\n'+'-'*len(title)+'\n'+path.read_text().strip()+'\n'
    (OUT/'NOTICE.txt').write_text(text)
    paths=[BASE,PREV/'body/soma_small.blend',PREV/'heads/mara-ict/trial.blend',
           PREV/'heads/mara-ict/mesh.npz',PREV/'heads/mara-ict/playback.json',
           *[PREV/f'heads/mara-ict/{k}.npy' for k in ('Body','OralFloor','Tongue')],*sources.values()]
    dump(OUT/'inputs.json',{str(p.relative_to(OUT.parents[1])):sha(p) for p in paths})

if __name__=='__main__':
    a=Asset()
    notices()
    for k,m in a.parts.items():
        print(k,len(m.v),len(m.t),len(list(a.shapes(k))))
