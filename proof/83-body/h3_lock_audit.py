"""Verify chronological GLB geometry, surface orientation and stable shading."""
import json
import struct
import numpy as np
from h3_closure import (HOME, Camera, key, read_build, read_mesh, on_grid, surface)
from h3_transverse import detect
from h3_verify import audit
from h3_bends import bends
from depth.rays import face_geometry


def saved_normals(path,count):
    """Read the actual float32 normals, independent of regenerated vertex axes."""
    data=path.read_bytes()
    size=struct.unpack_from('<I',data,12)[0]
    doc=json.loads(data[20:20+size])
    number=doc['meshes'][0]['primitives'][0]['attributes']['NORMAL']
    acc=doc['accessors'][number]
    view=doc['bufferViews'][acc['bufferView']]
    if (acc['type']!='VEC3' or acc['componentType']!=5126 or acc['count']!=count or
            view.get('byteStride',12)!=12):
        raise ValueError('Check saved normal data')
    offset=28+size+view.get('byteOffset',0)+acc.get('byteOffset',0)
    return np.frombuffer(data,'<f4',count*3,offset).reshape(count,3).copy()


def preserve(model,normals,previous,prior_axes,anchors):
    if (len(normals)!=len(model.xyz) or len(prior_axes)!=len(previous.xyz) or
            not np.array_equal(model.xyz[:len(previous.xyz)],previous.xyz) or
            not np.array_equal(model.faces[:len(previous.faces)],previous.faces)):
        raise ValueError('An exported coordinate or triangle changed')
    if not np.array_equal(normals[:len(anchors)][anchors],prior_axes[anchors]):
        raise ValueError('A vertex normal of a protected first hit changed')


def measured(model,frame):
    """Include every vertex of a face supplying any newly locked ray."""
    seen=np.zeros(len(model.faces),bool)
    for k in (1,2):
        hit,_=on_grid(Camera(**frame['camera']),model,frame['shape'],k)
        seen[np.unique(hit[hit>=0])]=True
    points=np.zeros(len(model.xyz),bool)
    points[model.faces[seen].ravel()]=1
    return points


def verify(builds,home=HOME):
    proof=audit(builds,home)
    record=[]
    previous=axes=None
    anchors=np.empty(0,bool)
    amount=0.
    for i,token in enumerate(builds):
        row=read_build(home,token)
        model=read_mesh(home,row)
        new_axes=saved_normals(home/'review'/row['glb'],len(model.xyz))
        if previous is not None:
            preserve(model,new_axes,previous,axes,anchors)
        used=measured(model,row['frames'][i])
        used[:len(anchors)]|=anchors
        topology=model.topology()
        if (topology!=row['stats']['topology'] or topology['components']!=1 or
                topology['nonmanifoldEdges'] or detect(model.xyz,model.faces)[0]):
            raise ValueError('Unexpected topology or transverse contact at step '+str(i+1))
        if not i and not topology['boundaryEdges']:
            raise ValueError('Expected an open front')
        if i+1==len(builds):
            closed=surface.topology(model.xyz,model.faces)
            if not closed['closed'] or closed['euler']!=2:
                raise ValueError('Require a single oriented genus-zero surface at the end')
        _,area=face_geometry(model.xyz,model.faces)
        total=float(area.sum())
        stats=bends(model)
        if stats!=row['stats']['bends']:
            raise ValueError('Changed sharp edge statistics')
        record.append(dict(build=token,area=total,added=total-amount,
                           measured=int(used.sum()),before=int(anchors.sum()),
                           stable=int(anchors.sum()),sharp=stats['metres']))
        anchors,amount,previous,axes=used,total,model,new_axes
    return dict(cameras=proof['cameras'],rays=proof['rays'],images=proof['files'],
                receipt=key(proof['retained']),steps=record,closed=closed)
