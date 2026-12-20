"""An untextured, unrigged sculpture. Coordinates in memory are millimetres."""
from hashlib import sha256
from pathlib import Path
import numpy as np
from glb import Document
from exported import parse
from depth.shell.surface import topology,normals
from depth.shell.boundary import loop
from swept import contacts


def verify(v,t,*,attachment):
    info=topology(v,t)
    if info['components']!=1 or info['degenerate'] or info['volume']<=0.:
        raise ValueError('Invalid connected exterior '+str(info))
    border=loop(t,len(v)) if attachment else []
    if info['badEdges']!=len(border) or info['euler']!=(1 if attachment else 2):
        raise ValueError('Unexpected open seam, handle or nonmanifold edge '+str(info))
    crossed=contacts([np.float64(v)],np.int32(t),[[0,0]])[0]
    if np.any(crossed):
        raise ValueError('Intersecting surface on '+str(crossed.sum())+' triangles')
    return dict(topology=info,attachmentEdges=len(border),intersections=0)


def read(path):
    parts=dict(parse(path,parts=('Head',),neutral=True))
    v,t,n=parts['Head']
    return np.float32(v*1000.),np.int32(t),n


def write(path,v,t,*,key,sheet,attachment=True):
    """Emit one exterior, and validate the actual float32 GLB payload."""
    path=Path(path)
    doc=Document(None,0.,1.,'Neutral sculpt')
    doc.material('Clay',[.57,.51,.425],rough=.88)
    pos=np.float32(v*.001)
    faces=np.uint32(t).reshape(-1)
    n=normals(np.float32(pos*1000.),t)
    attrs=dict(POSITION=doc.acc(pos,bounds=True),NORMAL=doc.acc(n))
    p=dict(attributes=attrs,indices=doc.acc(faces),mode=4,material=doc.mat['Clay'])
    doc.g['meshes']=[dict(name='Head',primitives=[p])]
    doc.g['nodes']=[dict(name='Head',mesh=0)]
    doc.g['asset']['extras']=dict(viewerMesh=key,sheet=sheet,neutral=True)
    for k in ('images','textures'):
        doc.g.pop(k)
    tmp=path.with_suffix('.verify.glb')
    doc.write(tmp)
    copy,tri,exported=read(tmp)
    drift=float(np.abs(copy-v).max())
    if not np.array_equal(tri,t) or drift>1.e-6*np.ptp(v,axis=0).max():
        raise ValueError('GLB differs from viewer geometry')
    if not np.isfinite(exported).all() or np.max(np.abs(np.linalg.norm(exported,axis=1)-1.))>.00001:
        raise ValueError('Invalid exported normals')
    report=verify(copy,tri,attachment=attachment)
    report.update(viewerMesh=key,driftMm=drift,sha256=sha256(tmp.read_bytes()).hexdigest())
    tmp.replace(path)
    return report

