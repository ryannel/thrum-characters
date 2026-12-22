"""Vary only the evidence for the lower legs on a fixed upper body.

Report the full list of cameras used for shape. The extra observations
enter the local volume before any lock in this control.
"""
import numpy as np
from h3_closure import (HOME,HERE,read_build,read_mesh,read,build as coarse,encode,
                        atomic,digest,Camera,on_grid)
from h3_patch import publish
from h3_foot_fit import operation,sensor_grid,support
from h3_forefoot import build as toes
from h3_optics import Portrait
from depth.rays import face_geometry


def assemble(series,upper,n,*,amount=.75,blur=.004,local=True):
    guide=read_build(HOME,upper)
    count=guide['closure']['index']
    if not count<=n<=len(series['order']):
        raise ValueError('Missing inputs to the leg or body calibration')
    # This scaffold gives each alternative an independent camera record
    # and a common topology requirement. Its coordinates are not reused.
    study=coarse(series,[n],dict(step=.006,blur=1.30,steps=0,passes=0))
    token=study['stages'][str(n)]['build']
    cfg=dict(upper=upper,count=n,amount=amount,blur=blur,local=local,
        code={p:digest(HERE/('h3_'+p+'.py')) for p in
          ('foot_fit','ground','optics','leg_cameras','patch','local_relief','refine','wrist')})
    def select(_,record):
        if (record['frames'][:count]!=guide['frames'][:count] or
                [f['job'] for f in record['frames'][:n]]!=series['order'][:n]):
            raise ValueError('Different first cameras')
        m,r=operation(series,read_mesh(HOME,guide),record,amount,1,local,.0035,blur,True)
        r['bodyInputs']=series['order'][:count]
        r['footInputs']=series['order'][:n]
        return m,r
    shin=publish(token,'shin','Leg angles',
        f'The first {count} observations control the body. {n} local cameras estimate the legs.',
        cfg,select)
    _,c,_,_=sensor_grid(series,n,amount)
    complete=toes(shin,c[0])
    return dict(upper=upper,shin=shin,feet=complete)


def creases(m,lo=-.795,hi=-.55,threshold=42.):
    """Interior folds between ankle and shin, excluding toes and the floor."""
    v=m.xyz
    t=m.faces[v[m.faces,1].max(1)<hi+.05]
    a,b=t.ravel(),np.roll(t,-1,axis=1).ravel()
    code=np.minimum(a,b).astype('int64')*len(v)+np.maximum(a,b)
    order=np.argsort(code)
    k=code[order]
    pairs=np.flatnonzero(k[1:]==k[:-1])
    i,j=order[pairs],order[pairs+1]
    normal,_=face_geometry(v,t)
    dot=np.einsum('ij,ij->i',normal[i//3],normal[j//3])
    ids=i[dot<np.cos(np.radians(threshold))]
    x,y,z=((v[a[ids]]+v[b[ids]])*.5).T
    ids=ids[(y>=lo)&(y<hi)]
    return np.c_[a[ids],b[ids]]


def review(token):
    row=read_build(HOME,token)
    m=read_mesh(HOME,row)
    v=m.xyz
    edges=creases(m)
    centres=v[edges].mean(1)
    lengths=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)
    def pair(values):
        return [float(np.sum(values[sign*centres[:,0]>0])) for sign in (-1,1)]
    visible={}
    for f in row['frames']:
        cam=(Portrait if 'center' in f['camera'] else Camera)(**f['camera'])
        hit,_=on_grid(cam,m,f['shape'])
        seen=np.zeros(len(v),bool)
        seen[m.faces[np.unique(hit[hit>=0])].ravel()]=1
        visible[f['name']]=pair(lengths*seen[edges].all(axis=1))
    return dict(metres=pair(lengths),visible=visible,feet=support(v))
