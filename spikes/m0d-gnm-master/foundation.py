"""Read-only M0-B interchange and source cage correspondence. Metres, Y up, Z forward."""
from pathlib import Path
import sys, hashlib, json
from dataclasses import dataclass, field
import numpy as np
from scipy.spatial.transform import Rotation
from scipy import sparse
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'workspace/m0d-gnm-master'
CACHE = OUT / 'tmp'
PREV = ROOT / 'workspace/m0-anatomy'
BASE = PREV / 'portable/mara.glb'
SCHEMA = json.loads((ROOT / 'assets/contract/gnm_schema.json').read_text())
NAMES = SCHEMA['skeleton']['joint_names']
PARENT = np.array(SCHEMA['skeleton']['parents'])
Z = np.eye(4)
Z[:3,:3] = [[1,0,0],[0,0,-1],[0,1,0]]
ORIGIN = np.array([0.,1.529,.106])
sys.path.extend([str(ROOT),str(ROOT / 'spikes/m0-anatomy')])
from thrum_pipeline.verify import parse_glb_chunks
from thrum_pipeline.verify.glb_audit import _read_accessor
from body.rig import smooth, norm, unit
from study import dump
from portable_model import normals

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def edges(q):
    return np.column_stack([q.ravel(),np.roll(q,-1,1).ravel()])

def adj(q,n):
    i,j=edges(q).T
    return sparse.csr_matrix((np.ones(len(i)),(i,j)),shape=(n,n))

def volume(v,t):
    a,b,c=v[t].transpose(1,0,2)
    return (np.cross(b-a,c-a)*a).sum()/6

def loops(q,v):
    # Closed, uninterrupted rings of edges running through regular vertices.
    next_edge={}
    for a,b,c,d in q.tolist():
        for i,j,k in ((a,b,c),(b,c,d),(c,d,a),(d,a,b)):
            next_edge[i,j]=k
    deg=np.bincount(q.ravel(),minlength=len(v))
    seen=set()
    for i,j in next_edge:
        if (i,j) in seen: continue
        path=[]
        a,b=i,j
        while deg[b]==4 and (a,b) not in seen and (b,a) in next_edge:
            seen.update([(a,b),(b,a)])
            path.append(a)
            c=next_edge[a,b]
            a,b=b,next_edge[c,b]
            if (a,b)==(i,j):
                if len(path)>20:
                    yield np.array(path)
                break

from scipy.spatial import cKDTree
from thrum_pipeline.export import reduction
MODEL=ROOT/'.cache/gnm/models/gnm_body_v4.npz'
ARCH=ROOT/'workspace/m0c-vertical-slice'
def tri(q):
    return q[:,[0,1,2,0,2,3]].reshape(-1,3)
def reduce(v,w,j):
    w=w.astype(float)
    w/=w.sum(1,keepdims=True)
    mask=np.flatnonzero(np.count_nonzero(w,axis=1)>4)
    if len(mask):
        w[mask]=reduction.reduced(sparse.eye(len(mask),format='csr'),v[mask],w[mask],v[mask],j,PARENT,budget=4)
    return w
def split(a):
    g={k:b>0 for k,b in zip(a['vertex_group_names'],a['vertex_groups'])}
    masks={'Body':g['skin'],'UpperTeethGums':g['upper_teeth_and_gums'],'LowerTeethGums':g['lower_teeth_and_gums'],'Tongue':g['tongue']}
    for side in ['Left','Right']:
        for k,r in [('Eye','eye_interiors'),('Cornea','eye_exteriors')]:
            masks[k+side]=g[side.lower()+'_eye']&g[r]
    Q=a['quads']
    out={}
    for k in SCHEMA['parts']:
        m=masks[k]
        sel=m[Q].all(1)
        ids,q=np.unique(Q[sel],return_inverse=True)
        assert len(ids)==sum(m),(k,len(ids),sum(m))
        out[k]=ids,q.reshape(-1,4),a['quad_uvs'][sel].astype(float)
    assert sum(len(f) for i,f,u in out.values())==37000
    return out,g
def fit():
    assert sha(MODEL)==SCHEMA['foundation']['sha256']
    a=np.load(MODEL)
    assert list(a['deformation_rig/joint_names'])==NAMES[:-1]
    parts,g=split(a)
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(ARCH/'mara_master.blend'),load_ui=False,use_scripts=False)
    target=np.array([v.co[:] for v in bpy.data.objects['Body'].data.vertices])@Z[:3,:3]
    arm=bpy.data.objects['Deform']
    get=lambda k:np.array(arm.data.bones[k].head_local)@Z[:3,:3]
    print('target',target.min(0),target.max(0),get('Gaze.L'))
    j=a['template_joint_positions'].astype(float)
    v=a['template_vertex_positions'].astype(float)
    sy=(get('Gaze.L')[1]-v[:,1].min())/(j[6,1]-v[:,1].min())
    def align(p):
        x,y,z=p.T
        f=smooth(1.34,1.51,y)
        return np.stack([x*(.935+.075*f),sy*(y-v[:,1].min())+f*(y-j[6,1])*(1.055-sy),
                         z*(.97+.015*f)-.006*f-.022*smooth(.25,.78,y)*smooth(1.47,1.31,y)],1)
    j=align(j);V=align(v)
    # Correspondence search on torso/limbs and exposed facial shell, with a Gaussian prior in GNM identity space.
    basis=a['vertex_identity_basis'][61:261].astype(float)
    basis*=np.array([.96,.97,.98])
    m=g['skin_exterior'] & (abs(V[:,0])<.43) & (V[:,1]>.10) & ~g['ears']
    m&=(V[:,1]<1.4)|((V[:,2]>.061)&(abs(V[:,0])<.069)&(V[:,1]<1.59))
    ids=np.flatnonzero(m)
    A=basis[:,ids].reshape(200,-1).T
    tree=cKDTree(target)
    coeff=np.zeros(200)
    for it in range(13):
        y=V[ids]+(A@coeff).reshape(-1,3)
        d,ix=tree.query(y)
        rate=np.sqrt(1/(1+(d/.013)**2)).repeat(3)
        M=A.T*rate
        coeff=np.linalg.solve(M@A+np.diag(np.repeat([.15**2,.105**2],100)),M@(target[ix]-V[ids]).ravel()).clip(-3,3)
    v=V+np.einsum('i,ijk->jk',coeff,basis)
    # Nose width and lip volume from Mara's front/profile.
    x,y,z=v.T
    x+=.13*x*np.exp(-((y-1.487)/.018)**2-(x/.026)**2)*smooth(.115,.135,z)
    z+=.0025*np.exp(-((y-1.455)/.015)**2-(x/.026)**2)*smooth(.122,.137,z)
    for p in (j,v):
        p[:,1]=(p[:,1]-v[:,1].min())*np.ptp(target[:,1])/np.ptp(v[:,1])
    jaw=j[5]+[0,.031,.006]
    j=np.vstack([j,j[PARENT[64:88]],jaw])
    W=np.pad(a['deformation_rig/skinning_weights'].T,((0,0),(0,1)))
    W=reduce(v,W,j)
    data={}
    for k,(i,q,uv) in parts.items():
        data[k+'.ids']=i
        data[k+'.q']=q
        data[k+'.uv']=uv
        print(k,len(i),len(q),v[i].min(0),v[i].max(0),np.unique(W[i].argmax(1))[:12])
    b=np.tile(np.eye(4),(89,1,1));b[:,:3,3]=j
    np.savez(CACHE/'source.npz',v=v,w=W,bind=b,**data)
    dump(OUT/'fit.json',dict(identity_61_260=coeff.tolist(),height=np.ptp(v[:,1]),target_height=np.ptp(target[:,1]),fit_median_mm=np.median(d)*1000,gnm=sha(MODEL)))
    bpy.ops.wm.read_factory_settings(use_empty=True)
if __name__=='__main__':fit()
