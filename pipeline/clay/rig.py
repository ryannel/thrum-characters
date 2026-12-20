"""One continuous deforming head, neck and body. Fitting is in eye-relative mm."""
from dataclasses import dataclass
import re
import numpy as np
from scipy import sparse
from base import T, human, skeleton, obj, binding, attached, catmull, triangles, normals
from conform import islands, neighbor
from glb import Document

GARMENTS={'Suit':'clothes/male_casualsuit05','Boots':'clothes/shoes04'}


def template(recipe):
    from types import SimpleNamespace
    from conform import fold_ear, pinna
    body=human(recipe)
    fold_ear(body,recipe['age'])
    pinna(SimpleNamespace(v=body,eye_y=body[[6785,6828],1].mean()),neighbor(len(body),islands()[0]))
    origin=np.r_[0.,body[[6785,6828],1:].mean(0)]
    return (body-origin)*100


class Surface:
    """Subdivision of a crop for fast fitting, retaining the exact original indices."""
    def __init__(self,body):
        f,_,tag=islands()
        keep=(tag==0)|((tag==2)&(body[f,1].max(1)>-187))
        patches=f[keep]
        self.tag=tag[keep]
        ids,local=np.unique(patches,return_inverse=True)
        self.ids=ids
        self.local=np.full(len(body),-1)
        self.local[ids]=np.arange(len(ids))
        self.quad=local.reshape(-1,4)
        self.S,self.f=catmull(len(ids),self.quad)
        self.tri=triangles(self.f)
        self.W=neighbor(len(ids),self.quad)

    def smooth(self,body):
        return self.S@body[self.ids]


def trim_mask(path,n):
    name=T/path/(path.split('/')[-1]+'.mhclo')
    text=name.read_text().split('delete_verts',1)[1]
    remove=np.zeros(n,bool)
    for a,b in re.findall(r'(\d+)(?:\s*-\s*(\d+))?',text):
        remove[int(a):int(b or a)+1]=True
    return remove


def skin(w,joints):
    """Preserve both axial weights across the four-influence glTF cutoff.

    Ranking all joints independently can trade a neck or head influence
    for a shoulder between adjacent vertices. Preserve the residual sum in
    the dominant non-axial influences. Elsewhere use the normal top four.
    """
    w=np.maximum(0,w)
    if not np.all(np.isfinite(w)) or np.any(w.sum(1)<1e-6):
        raise ValueError('Unweighted rig vertex')
    w=w/w.sum(1,keepdims=True)
    head,neck=(list(joints).index(k) for k in ('Head','Neck'))
    score=w.copy()
    for i in [head,neck]:
        score[w[:,i]>0,i]=2
    idx=np.argsort(-score,axis=1,kind='stable')[:,:4]
    val=np.take_along_axis(w,idx,axis=1)
    axial=(idx==head)|(idx==neck)
    rest=np.where(axial,0,val)
    ratio=(1-(val-rest).sum(1))/np.maximum(rest.sum(1),1.e-12)
    val=np.where(axial,val,rest*ratio[:,None])
    val=np.maximum(0,val).astype('f')
    idx[val==0]=0
    return idx.astype('H'),val


@dataclass
class Part:
    name:str
    v:np.ndarray
    t:np.ndarray
    weights:np.ndarray

    def append(self,doc):
        v=self.v
        n=normals(v,self.t)
        idx,w=skin(self.weights,doc.joints)
        if not np.all(np.isfinite(v)) or np.min(np.linalg.norm(n,axis=1))<.99:
            raise ValueError('Invalid geometry '+self.name)
        attrs=dict(POSITION=doc.acc(v*.001,True),NORMAL=doc.acc(n),
                   JOINTS_0=doc.acc(idx),WEIGHTS_0=doc.acc(w))
        indices=doc.acc(self.t.ravel().astype('I'))
        for i in attrs.values():
            doc.g['bufferViews'][doc.g['accessors'][i]['bufferView']]['target']=34962
        doc.g['bufferViews'][doc.g['accessors'][indices]['bufferView']]['target']=34963
        prim=dict(attributes=attrs,indices=indices,material=doc.mat[self.name])
        m=doc.add('meshes',dict(name=self.name,primitives=[prim]))
        doc.g['scenes'][0]['nodes'].append(doc.add('nodes',dict(name=self.name,mesh=m,skin=0)))


def subdivide(p,q,w,count):
    for _ in range(count):
        S,q=catmull(len(p),q)
        p,w=S@p,S@w
    return p,q,w


def clothes(path,body,weights):
    p=attached(path,body/100)*100
    _,_,q,_,_=obj(T/path/(path.split('/')[-1]+'.obj'))
    idx,coeff,_,_=binding(path)
    w=(weights[idx]*np.maximum(coeff,0)[...,None]).sum(1)
    W=neighbor(len(p),q)
    for _ in range(3):
        w=.55*w+.45*(W@w)
    return subdivide(p,q,w,1)


def patches(body):
    """Share the exact skin topology between margin checks and GLB export."""
    f,_,tag=islands()
    remove=np.logical_or.reduce([trim_mask(path,len(body)) for path in GARMENTS.values()])
    # Keep the oral cavity and sockets. Only remove the geometry concealed by clothes.
    keep=~remove[f].all(1)
    full=f[keep]
    ids,q=np.unique(full,return_inverse=True)
    return ids,q.reshape(-1,4),tag[keep]


def model(body,diagnostics=None,detail=None):
    joints,weights=skeleton(body/100)
    from .weights import neck
    weights,checks=neck(body,joints,weights)
    if diagnostics is not None:
        diagnostics['weights']=checks
    ids,q,tag=patches(body)
    if detail is not None:
        from .detail import refined
        panels,span=detail
        p,q,w,delta,record=refined(body,weights,ids,q,tag,panels,span)
        diagnostics['detail']=record
        diagnostics['offsets']=delta
    else:
        p,q,w=subdivide(body[ids],q.reshape(-1,4),weights[ids],2)
    parts=[Part('Skin',p,triangles(q),w)]
    for name,path in GARMENTS.items():
        p,q,w=clothes(path,body,weights)
        parts.append(Part(name,p,triangles(q),w))
    return joints,parts


def export(path,joints,parts):
    doc=Document(joints,0,.1,'Clay')
    doc.g['asset']['extras']=dict(release=False,description='Offline HM08 shape and motion study')
    del doc.g['textures'],doc.g['images']
    for part in parts:
        color={'Boots':[.03,.04,.05],'Suit':[.08,.12,.15]}.get(part.name,[.59,.53,.45])
        doc.material(part.name,color,.78,double=part.name in GARMENTS)
        part.append(doc)
    doc.write(path)


def eye_geometry(eyes):
    """Produce static spherical eye surfaces without any animation data."""
    vertices=[]
    tri=[]
    for center,radius,_ in eyes:
        n,m=64,32
        phi=np.arange(n)*np.pi*2/n
        theta=np.arange(1,m)*np.pi/m
        y=np.cos(theta)[:,None]*np.ones((1,n))
        x=np.sin(theta)[:,None]*np.cos(phi)
        z=np.sin(theta)[:,None]*np.sin(phi)
        start=len(vertices)
        vertices.extend(center+radius*np.vstack([[0,1,0],np.stack((x,y,z),-1).reshape(-1,3),[0,-1,0]]))
        for i in range(n):
            a=start+1+i
            b=start+1+(i+1)%n
            tri.append([start,b,a])
            for _ in range(m-2):
                tri.extend([[a,b,a+n],[b,b+n,a+n]])
                a+=n
                b+=n
            tri.append([a,b,len(vertices)-1])
    return np.asarray(vertices),np.array(tri)


def eyeballs(eyes,joints):
    vertices,tri=eye_geometry(eyes)
    w=np.zeros((len(vertices),len(joints)))
    w[:,list(joints).index('Head')]=1.
    return Part('Eyes',vertices,tri,w)
