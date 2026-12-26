"""One canonical point domain, with explicit corner charts and independent garments."""
from dataclasses import dataclass
from foundation import *
from atlas import uvtris
from posefield import model
from score import LENGTHS,frame
from face import jaw,tags

MASTER=OUT/f'{CID}_master.blend'
RUNTIME=OUT/(CID+('_swapped.glb' if swap else '_m2.glb'))
BOUNDS=OUT/'custom_aabb.json'
PARTS=SCHEMA['parts']+['Trousers','Knit','Hair','Brows','Lashes']
@dataclass
class Mesh:
    v:np.ndarray
    t:np.ndarray
    w:np.ndarray
    uv:np.ndarray
    q:np.ndarray
    quv:np.ndarray
    colors:np.ndarray|None=None
    pin:np.ndarray|None=None
    ids:np.ndarray|None=None
class Asset:
    def __init__(self):
        a=self.a=dict(np.load(CACHE/'anatomy.npz'))
        self.parts={}
        self.bind=a['bind'].copy()
        self.bind[:,:3,3]*=SCALE
        for k in PARTS:
            if k in SCHEMA['parts']:
                i,q,u=[a[k+'.'+b] for b in ('ids','q','uv')]
                t=tri(q);v=a['v'][i]
                col=None
                if k.startswith('Eye'):
                    # Preserve the GNM pole, set the visible limbus at approximately 5.7 mm.
                    u=.5+(u-.5)*(.82+.18*smooth(.28,.46,norm(u-.5)))[...,None]
                    col=np.full_like(v,[.66,.61,.58])
                if k=='Body':
                    groups=np.load(CACHE/'groups.npz')
                    col=np.full_like(v,[.78,.74,.72])
                    x,y,z=v.T
                    orbit=np.exp(-((abs(x)-.031)/.021)**4-((y-1.530)/.010)**2)*smooth(.085,.116,z)
                    col*=1-orbit[:,None]*[.28,.35,.37]
                    # Vermilion and orbital margins are editable vertex pigment.
                    from face import relax
                    col[groups['upper_lip'][i]]=[.49,.38,.42]
                    col[groups['lower_lip'][i]]=[.84,.58,.61]
                    relax(col,q,1,.32)
                    col*=np.load(CACHE/"contrast.npy")[i,None]
                    col=np.clip(col,0,1)
                self.parts[k]=Mesh(v,t,a['w'][i],uvtris(q,t,u),q,u,col)
            else:
                m=dict(np.load(CACHE/(k.lower()+'.npz')))
                v,t,q,u=[m[b] for b in ('v','t','q','uv')]
                self.parts[k]=Mesh(v,t,m['w'],uvtris(q,t,u),q,u,m.get('color'),m.get('pin'),m.get('ids'))
            m=self.parts[k]
            m.v=m.v*SCALE
            assert m.uv.min()>=0 and m.uv.max()<=1 and np.count_nonzero(m.w,1).max()<=4 and np.allclose(m.w.sum(1),1)
    def shapes(self,k):
        if k in ('Body','Trousers','Knit'):
            for tag,d,term in zip(model().keys,model().shapes,model().terms):
                if k!='Body':d=d[self.parts[k].ids]
                if d.any():yield 'PSD.'+tag,d*SCALE,term
        if k=='Body':
            for key,d in zip(tags,self.a['Body.shapes']):yield key,d*SCALE,None
        if k=='Tongue':
            yield 'Lift',self.a['Tongue.shape']*SCALE,None
        if k in ('Brows','Lashes'):
            for tag,d in zip(tags,np.load(CACHE/(k.lower()+'.npz'))['shapes']):
                if d.any():yield tag,d*SCALE,None
    def prop(self,k,key):return 'Face.'+key
    def expression(self,name):
        f=np.arange(LENGTHS[name]+1)
        def pulse(start,peak,end):
            return smooth(start,peak,f)*smooth(end,peak,f)
        def score(knots):
            x=np.zeros(len(f))
            for (i,u),(j,v) in zip(knots,knots[1:]):
                x+=(v-u)*smooth(i,j,f)
            return x
        if name=='Arrival':
            blink=pulse(40,45,54)+pulse(143,148,157)+pulse(206,211,220)+pulse(348,353,363)+pulse(396,401,410)
            brow=.46*pulse(18,38,78)+.79*pulse(216,232,256)+.66*pulse(278,300,326)+.32*pulse(361,382,396)
            smile=score([(356,0),(387,1),(397,.96),(420,0)])
            speech=[(232,None),(248,'FF'),(268,'OO'),(281,'MM'),(286,'MM'),(305,'AA'),(320,'FF'),(332,'OO'),(344,'MM'),(356,None)]
            lift=pulse(287,304,319)
        else:
            blink=pulse(21,26,34)+pulse(115,120,128)
            brow=pulse(35,65,112)
            smile=.75*pulse(57,95,151)
            speech=[(0,None),(162,None)]
            lift=0*f
        line={k:score([(i,float(label==k)) for i,label in speech]) for k in tags[:4]}
        return {'Face.'+k:v for k,v in dict(**line,Smile=smile,Blink=blink,Brow=brow*(1-blink),Lift=lift).items()}
    def sequence(self,name):
        ts=np.stack([frame(name,i) for i in range(LENGTHS[name]+1)])
        controls=self.expression(name)
        angles=self.a['degrees']@np.stack([controls['Face.'+k] for k in tags])
        for i,T in enumerate(ts):
            if name=='Arrival':
                lock=smooth(182,204,i)
                head=Rotation.from_matrix(T[5,:3,:3]).as_euler('yxz',degrees=True)
                dx=np.interp(i,[0,45,52,124,132,180,205,252,257,280,285,420],[4,4,-3,-3,6,6,0,0,-1.7,-1.7,0,0])-lock*head[0]
                dy=(1-lock)*3.2-lock*head[1]+.5*np.sin(i*.065)
            else:
                dx=-6*smooth(12,21,i)*smooth(141,126,i)
                dy=1.6*np.cos(i*.075)
            vergence=(.52+1.16*smooth(95,218,i)) if name=='Arrival' else .94+.32*smooth(20,62,i)
            jaw(T,self.a,[(dy,dx-vergence),(dy+.17,dx+vergence),(angles[i],0)])
        ts[:,:,:3,3]*=SCALE
        return ts

def notices():
    (OUT/'NOTICE.txt').write_text(f'''{CID} / M2 / local development only
Google GNM Body v4, google/gnm-v4/v4_0/gnm_body.npz, Apache License 2.0
Modified here with a GNM Head fit, fitted inserts, TMJ rig, GNM OpenXR
expression mapping, pose correctives, original wardrobe and groom.
Contains appearance derived from the archived {CID} views. No distribution
clearance implied. Review docs/provenance.md and docs/provider-terms.md.
GNM SHA256 '''+sha(MODEL)+'\n'+(ROOT/'.cache/gnm/LICENSE').read_text()+
        '\nArchived proportions and motion credits follow.\n'+(ARCH/'NOTICE.txt').read_text())
    from thrum_pipeline.gnm.openxr_drive import OpenXRBodyDriver
    drv=OpenXRBodyDriver()
    files=[MODEL,drv.head_npz_path,drv.openxr_head_npz_path,drv.mapper_dir/'metadata.json',ROOT/'assets/contract/gnm_schema.json',STAGE/'stage.json',FIT,HERO/'stage.npz',HERO/'proj.npy',HERE/'cast_config.json',ROOT/f'web/public/characters/{CID}/front.jpg']
    files+=list(TEX.glob('*.png'))+[BASELINE/'tmp'/k for k in ['source.npz','anatomy.npz','response.json','response.npy','knit.png','yarn.png','fibre.png','fibre_n.png']]
    dump(OUT/'inputs.json',{str(p.relative_to(ROOT)):sha(p) for p in files})
