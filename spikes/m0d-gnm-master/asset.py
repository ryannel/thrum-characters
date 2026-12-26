"""One canonical point domain, with explicit corner charts and independent garments."""
from dataclasses import dataclass
from foundation import *
from atlas import uvtris
from posefield import model
from score import LENGTHS,frame
from face import jaw
from materials import eye_uv
MASTER=OUT/'mara_gnm_master.blend'
RUNTIME=OUT/'mara_gnm.glb'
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
        self.bind=a['bind']
        g=np.load(MODEL)
        gum=g['vertex_groups'][list(g['vertex_group_names']).index('gums')]>0
        for k in PARTS:
            if k in SCHEMA['parts']:
                i,q,u=[a[k+'.'+b] for b in ('ids','q','uv')]
                t=tri(q);v=a['v'][i]
                if k.startswith('Eye'):
                    c=self.bind[6+(k=='EyeRight'),:3,3]
                    u=eye_uv(v,q,c)
                col=None
                if k.endswith('Gums'):
                    col=np.ones_like(v)
                    col[gum[i]]=[.43,.10,.11]
                self.parts[k]=Mesh(v,t,a['w'][i],uvtris(q,t,u),q,u,col)
            else:
                m=dict(np.load(CACHE/(k.lower()+'.npz')))
                v,t,q,u=[m[b] for b in ('v','t','q','uv')]
                self.parts[k]=Mesh(v,t,m['w'],uvtris(q,t,u),q,u,m.get('color'),m.get('pin'),m.get('ids'))
            m=self.parts[k]
            assert m.uv.min()>=0 and m.uv.max()<=1 and np.count_nonzero(m.w,1).max()<=4 and np.allclose(m.w.sum(1),1)
    def shapes(self,k):
        if k in ('Body','Trousers','Knit'):
            for tag,d,term in zip(model().keys,model().shapes,model().terms):
                if k!='Body':d=d[self.parts[k].ids]
                if d.any():yield 'PSD.'+tag,d,term
        if k=='Body':
            for key,d in zip(['Open','Smile','Round'],self.a['Body.shapes']):yield key,d,None
        if k=='Tongue':
            e=np.load(MODEL)['expression_basis'][351,self.a['Tongue.ids']]
            yield 'Articulate',.12*e,None
    def prop(self,k,key):return 'Face.'+key
    def expression(self,name):
        f=np.arange(LENGTHS[name]+1)
        def pulse(start,peak,end):
            return smooth(start,peak,f)*smooth(end,peak,f)
        if name=='Arrival':
            opening=.64*pulse(231,249,265)+.37*pulse(265,272,279)+pulse(282,305,330)+.27*pulse(330,339,353)
            grin=smooth(356,388,f)*smooth(420,397,f)
            rounding=pulse(306,320,333)
        else:
            grin=.78*smooth(54,91,f)*smooth(152,106,f)
            opening=rounding=grin*0.
        return {'Face.Open':opening,'Face.Smile':grin,'Face.Round':rounding,'Face.Articulate':opening}
    def sequence(self,name):
        ts=np.stack([frame(name,i) for i in range(LENGTHS[name]+1)])
        for T,u in zip(ts,self.expression(name)['Face.Open']):jaw(T,self.a,u)
        return ts
def notices():
    (OUT/'NOTICE.txt').write_text('''Mara / M0-D / local development only
Google GNM Body v4, google/gnm-v4/v4_0/gnm_body.npz, Apache License 2.0
Modified here for Mara including fit, socket and oral clearance, jaw rig,
pose correctives, original procedural materials, groom and patterns.
No private image pixels included. Distribution of the likeness pending review.
GNM SHA256 '''+sha(MODEL)+'\n'+(ROOT/'.cache/gnm/LICENSE').read_text()+
        '\nArchived proportions and motion reference credits follow. No archived character meshes included.\n'+(ARCH/'NOTICE.txt').read_text())
    dump(OUT/'inputs.json',{str(p.relative_to(ROOT)):sha(p) for p in (MODEL,ARCH/'mara_master.blend',ARCH/'mara_m0c.glb',ROOT/'assets/contract/gnm_schema.json')})
