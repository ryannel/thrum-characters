"""Apply a common surface regularity control to the short camera sets.

Calibrate the volume before any permanent lock. Effective conditioning
includes the two relief levels, fitted wrist patches, hand and face fields.
"""
from dataclasses import replace
import numpy as np
from h3_closure import (HOME, HERE, Cache, Surface, read, read_build, one, digest, key,
                        normal_fit, outline)
from h3_growth import input_data,code
from h3_clearance import clear
from h3_motion import adjusted,OPTIONS,joints
from h3_refine import split,weight,detail
from h3_transverse import detect
from h3_wrist import isolate, supplied
from h3_patch import publish
import h3_face_fit
import h3_palm


def refine(m,fields,span,hands,pitch,levels):
    log={}
    v,t=m.xyz.astype('f'),m.faces
    candidate=outline.fit_outline(v,t,fields,.38,pitch,passes=4)
    v=clear(v,t,candidate,tag='outline',log=log)
    candidate=normal_fit.refine(v.copy(),t,fields,.38,pitch,steps=2)
    v=clear(v,t,candidate,tag='normal',log=log)
    # Back off against the identical subtriangles at each scale. Swapping
    # to the next grid before this check can permanently hide a fold.
    for j in range(levels):
        start=Surface(v.astype(float),t,np.zeros(len(v),'f'))
        child,stage=detail(start,fields,span,pitch,1)
        initial,tri=split(v,t,weight(v,span)>.001)
        if not np.array_equal(tri,child.faces):
            raise ValueError('Refinement changed the edge split')
        t=tri
        v=clear(initial.astype('f'),t,child.xyz,tag='level'+str(j+1),log=log)
        pitch*=.5
    volume=Surface(v.astype(float),t,np.zeros(len(v),'f'))
    model,wrist=isolate(volume,hands,pitch=.001)
    if detect(model.xyz,model.faces)[0]:
        raise ValueError('Crossing after wrist isolation')
    estimated=hands.inferred(model)|supplied(model.xyz,hands)
    return replace(model,prior=estimated.astype('f')),dict(steps=log,wrist=wrist)


def build(series,*,n=None,blur=1.30,levels=2,pitch=.006):
    count=len(series['order']) if n is None else n
    views,images,row,hands=input_data(series)
    files=read(HERE/'h3-turns.json')['files']
    world,radius,targets=joints(series,images[:count],files)
    fields,_=adjusted(images[:count],world,radius,targets,OPTIONS['elbows'])
    source=read_build(HOME,series['builds'][fields[-1].name])
    settings=dict(step=pitch,blur=blur,passes=0,steps=0)
    version=dict(code=key([code(),digest(HERE/'h3_regular.py')]),levels=levels,
                 policy=OPTIONS['elbows'])
    initial=one(Cache(HOME,False),series,source,views,fields,count,settings,version)
    print('Grid',count,'Euler',initial['audit']['euler'],flush=True)
    if initial['audit']['euler']!=2:
        raise ValueError('Unexpected handles on the initial surface')
    def operation(m,record):
        return refine(m,fields,row['span'],hands,pitch,levels)
    guarded=publish(initial['build'],'wrist','Common volume',
        'The body uses one common smoothing length on the initial distance field.',
        version,operation)
    hand=h3_palm.build(guarded,protect='surface')
    head=h3_face_fit.build(hand,fair=4)
    return dict(initial=initial['build'],guarded=guarded,hand=hand,head=head)
