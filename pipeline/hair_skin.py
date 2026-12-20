"""Sample shape-key displacement from the exact triangles of each fitted scalp.

_SCALP is an unsigned short VEC4. The first number is a face triangle ID.
The remaining three are barycentric weights times a proximity falloff.
"""
from pathlib import Path
import struct,json
import numpy as np
from base import unit,ramp


def pack(index,weights):
    if np.any((index<0)|(index>65535)) or not np.isfinite(weights).all():
        raise ValueError('Invalid scalp correspondence')
    return np.concatenate([index[...,None],np.rint(weights.clip(0.,1.)*65535)],-1).astype('H')


def skin_vertices(tri,vertices):
    face,corner=np.unique(tri.ravel(),return_index=True)
    loc=np.searchsorted(face,vertices)
    if not np.array_equal(face[loc],vertices):raise ValueError('Unreferenced scalp vertex')
    index,corner=divmod(corner[loc],3)
    return pack(index,np.eye(3)[corner])


def bind(s,p,index,bary):
    """Project each spine sample, with full attachment at the measured roots.

    Sampling only the root translation can push a lock through a raised brow.
    Both sides of a card share the same displacement to preserve its frame.
    """
    direction=unit(s.center-p)
    which,t=s.collider.test(p,p+direction*22.)
    keep=which>=0
    which=np.maximum(0,which)
    a,b,c=np.moveaxis(s.v[s.tri[which]],-2,0)
    x=b-a
    y=c-a
    n=np.cross(x,y)
    denom=np.maximum(np.sum(n*n,axis=-1),1.e-14)
    v=p+direction*(22.*t[...,None])-a
    w1=(np.cross(v,y)*n).sum(-1)/denom
    w2=(np.cross(x,v)*n).sum(-1)/denom
    weights=np.stack((1.-w1-w2,w1,w2),-1)
    distance=np.linalg.norm(p-p[:,:1],axis=2)
    # A curl can return to the temple far from its own follicle. Let the
    # skin carry those close passes too, while the free jaw-length ends
    # are kept out of the expression envelope by the collision pass.
    touching=ramp(7.5,2.,22.*t)*ramp(-6.,12.,p[...,1])
    weights*=(ramp(22.,4.,22.*t)*keep*np.maximum(ramp(52.,14.,distance),touching))[...,None]
    which[:,0]=index
    weights[:,0]=bary
    return pack(which,weights)


def unpack(file,mesh):
    with Path(file).open('rb') as f:
        size=struct.unpack_from('<I',f.read(20),12)[0]
        doc=json.loads(f.read(size))
        part=next(m for m in doc['meshes'] if m['name']==mesh)['primitives'][0]
        acc=doc['accessors'][part['attributes']['_SCALP']]
        view=doc['bufferViews'][acc['bufferView']]
        if (acc['type']!='VEC4' or acc['componentType']!=5123 or acc.get('normalized') or
            view.get('byteStride',8)!=8):
            raise ValueError('Unexpected scalp binding format')
        f.seek(28+size+view.get('byteOffset',0)+acc.get('byteOffset',0))
        return np.frombuffer(f.read(acc['count']*8),'<u2').reshape(-1,4)


def coefficients(links):
    w=links[...,1:].astype(float)
    # Root quantization must not translate a point relative to the origin.
    # Normalize when roundoff is the only difference from a full attachment.
    size=w.sum(-1,keepdims=True)
    w/=np.where(size>=65534,size,65535)
    return w


def follow(tri,values,links):
    return np.sum(values[tri[links[...,0]]]*coefficients(links)[...,None],axis=-2)


def clips(path):
    raw=Path(path).read_bytes()
    size=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:20+size])
    def values(index):
        a=doc['accessors'][index]
        view=doc['bufferViews'][a['bufferView']]
        if a['componentType']!=5126 or a['type']!='SCALAR' or 'byteStride' in view:
            raise ValueError('Unexpected facial animation format')
        start=28+size+view.get('byteOffset',0)+a.get('byteOffset',0)
        return np.frombuffer(raw,'<f4',a['count'],start)
    for clip in doc['animations']:
        for channel in clip['channels']:
            target=channel['target']
            if target['path']=='weights' and doc['nodes'][target['node']]['name']=='Face':
                sampler=clip['samplers'][channel['sampler']]
                if sampler.get('interpolation','LINEAR')!='LINEAR':raise ValueError('Unsupported animation interpolation')
                t=values(sampler['input'])
                yield clip['name'],t,values(sampler['output']).reshape(len(t),-1)
                break
        else:raise ValueError('No face animation on '+clip['name'])


def cases(body,shapes,tri,pins,count,isolated):
    # Score each stored key by RMS and peak displacement at the actual pins.
    # Matrix products avoid reconstructing thousands of complete head meshes.
    modes=np.stack([follow(tri,d,pins) for d in shapes.values()])
    basis=modes.reshape(len(modes),-1).astype('f')
    for key,time,weights in clips(body):
        if weights.shape[1]!=len(basis):raise ValueError('Wrong number of animated shapes')
        samples=(weights@basis).reshape(len(time),-1,3)
        motion=np.linalg.norm(samples,axis=-1).max(1)
        # One peak per time slice includes brief action as well as a hold.
        for region in np.array_split(np.arange(len(time)),min(count,len(time))):
            i=int(region[np.argmax(motion[region])])
            yield key+'@'+str(i),weights[i],float(motion[i]),len(region)
    if isolated:
        for i,k in enumerate(shapes):
            if k.startswith('__') or np.max(abs(modes[i]))<1.e-6:continue
            yield k,np.eye(len(modes))[i],float(np.linalg.norm(modes[i],axis=-1).max()),0


def verify(file,body,parts,stride):
    """Reconstruct neutral pins from the shipped, quantized GLB data."""
    from exported import joint_origins,parse
    from hair_anatomy import Ears
    v,tri,_=dict(parse(body,('Face',),neutral=True))['Face']
    v=(v-joint_origins(body,('Head',))['Head'])*1000
    skin=Ears(body,v,tri)
    for label in ('Locks','Undercoat'):
        pos=parts[label][0]*1000
        links=unpack(file,label)
        if (len(links)!=len(pos) or links[:,0].max()>=len(tri) or
                links[:,1:].sum(1).max()>65536):
            raise ValueError('Invalid scalp links on '+label)
        if label=='Undercoat':
            if not np.allclose(np.linalg.norm(pos-follow(tri,v,links),axis=1),.16,atol=.001):
                raise ValueError('Undercoat drifted from the scalp')
            continue
        if not np.array_equal(links[::2],links[1::2]):
            raise ValueError('Mismatched paired motion on a ribbon')
        pins=links[::stride]
        indices=pins[:,0]
        if (pins[:,1:].sum(1).min()<65534 or skin.pinna[indices].any() or
                skin.distance_at(tri,indices,coefficients(pins)).min()<2.749):
            raise ValueError('Invalid card pin or ear clearance')
        drift=pos[::stride]-follow(tri,v,pins)
        if not np.array_equal(pos[::stride],pos[1::stride]) or np.linalg.norm(drift,axis=1).max()>.001:
            raise ValueError('Card roots no longer correspond to the fitted face')
