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
BASELINE=ROOT/'workspace/m0d-gnm-master'
import os
HERO=ROOT/'workspace/m1-hero/tmp'
CONFIG=json.loads((HERE/'cast_config.json').read_text())
JOB=os.environ['M2_JOB']
swap=JOB=='wardrobe_swap'
CID=CONFIG['wardrobe_swap']['subject'] if swap else JOB
subject=CONFIG['subjects'][CID]
outfit=CONFIG['subjects'][CONFIG['wardrobe_swap']['donor']] if swap else subject
STYLE=CONFIG['wardrobes'][outfit['wardrobe']]
HAIR=subject['hair']
FIT=ROOT/subject['fit']
TEX=ROOT/subject['textures']
STAGE=FIT.parent.parent
assert TEX==STAGE/'textures' and FIT.name==CID+'_gnm_fit.npz'
OUT=ROOT/'workspace/m2-full'/JOB
SCALE=subject['stature']/1.6404049
CACHE = OUT / 'tmp'
PREV = ROOT / 'workspace/m0-anatomy'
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
