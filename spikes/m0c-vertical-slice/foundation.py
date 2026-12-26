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
OUT = ROOT / 'workspace/m0c-vertical-slice'
CACHE = OUT / 'tmp'
PREV = ROOT / 'workspace/m0-anatomy'
BASE = PREV / 'portable/mara.glb'
SCHEMA = json.loads((ROOT / 'assets/contract/m0c_schema.json').read_text())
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

def from_glb(path=BASE):
    m,b = parse_glb_chunks(path)
    skin, = m['skins']
    assert [m['nodes'][i]['name'] for i in skin['joints']] == NAMES
    assert all([c for c in m['nodes'][i].get('children',[])] == np.flatnonzero(PARENT==i).tolist() for i in range(len(NAMES)))
    read = lambda k:_read_accessor(m,b,k)
    bind = np.linalg.inv(read(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1))
    parts={}
    for mesh in m['meshes']:
        p,=mesh['primitives']
        a={k:read(i) for k,i in p['attributes'].items()}
        ids=a['_VID'].ravel().astype(int)
        idx=read(p['indices']).astype(int).reshape(-1,3)
        f=np.unique(ids,return_index=True)[1]
        w=np.zeros((len(f),len(NAMES)))
        np.add.at(w,(np.arange(len(f))[:,None],a['JOINTS_0'][f].astype(int)),a['WEIGHTS_0'][f])
        w/=w.sum(1,keepdims=True)
        uv=a['TEXCOORD_0'][idx]*[1,-1]+[0,1]
        parts[mesh['name']] = (a['POSITION'][f],ids[idx],w,uv)
    return bind,parts

def extract():
    import bpy
    from body.replay import Replay
    from playback import Playback
    assert sha(BASE)=='2544460fce09903623b9bc5b55514c3fc18b8c124e49e204ef410434277d9e56'
    bind,parts=from_glb()
    assert list(parts)==SCHEMA['parts']
    r=Replay('soma_small')
    h=Playback('ict','mara')
    sb=r.rig.source
    hpath=PREV/'heads/mara-ict/trial.blend'
    bpy.ops.wm.open_mainfile(filepath=str(hpath),load_ui=False,use_scripts=False)
    hq=np.array([p.vertices[:] for p in bpy.data.objects['Body'].data.polygons])
    hv,ht=h.parts['Body']
    hv=hv*.001@Z[:3,:3]+ORIGIN
    # Invert the M0-B vertex compaction *before* any material cuts.
    bi = np.unique(r.tri[sb.v[r.tri,1].mean(1)<1.388])
    hi = np.unique(ht[hv[ht,1].mean(1)>1.408])
    v,t,w,uv=parts['Body']
    assert len(bi)+len(hi)==len(v)-192
    rest=np.vstack((sb.v[bi],hv[hi]))
    diff=norm(rest-v[:len(rest)])
    for key in parts:
        if key=='Body':continue
        vs,ts=h.parts[key]
        assert np.array_equal(parts[key][1],ts) and np.max(np.abs(parts[key][0]-(vs*.001@Z[:3,:3]+ORIGIN)))<1.e-6
    print('M0-B',len(bi),len(hi),np.percentile(diff,[80,90,95,98,99,100]),np.sum(diff>1.e-6))
    with np.load(h.folder/'mesh.npz') as data:
        hw=np.zeros((len(hv),len(NAMES)))
        hw[:,[5,*range(70,78)]]=data['Body_weights']
    # Preserve the frozen material points and skin exactly outside the old fairing.
    bv=sb.v.copy()
    bw=np.pad(r.rig.weights,((0,0),(0,8)))
    for offset,ii,vv,ww in [(0,bi,bv,bw),(len(bi),hi,hv,hw)]:
        row=offset+np.arange(len(ii))
        keep=diff[row]<2.e-7
        vv[ii[keep]]=v[row[keep]]
        ww[ii[keep]]=w[row[keep]]
    np.savez(CACHE/'source.npz',bv=bv,bq=np.array(sb.polygons,int),buv=sb.uv.reshape(-1,4,2),
             bw=bw,bt=r.tri,ht=ht,hv=hv,hq=hq,hw=hw,huv=h.uv['Body'],bind=bind,
             tails=np.array([r.rig.tails[k] for k in NAMES[:70]]))
    print('Cages',len(bv),len(hv))
    bpy.ops.wm.read_factory_settings(use_empty=True)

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

if __name__=='__main__':
    extract()
